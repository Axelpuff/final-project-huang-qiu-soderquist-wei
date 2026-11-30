"""Step 1: sample completions from each model arm.

Backends
  openai  any OpenAI-compatible endpoint: a vLLM server for OLMo 2, or OpenRouter.
          Chat arms use /chat/completions; base arms use /completions (raw text).
  hf      in-process transformers (smoke test / single small GPU).

OpenRouter spend is metered per arm from returned token usage and the arm's
`usd_per_mtok`; generation stops when `max_usd` is reached.
"""
from __future__ import annotations

import os
import threading

from tqdm import tqdm

from .common import JsonlAppender, chunks, pmap, read_jsonl, sid


class BudgetExceeded(RuntimeError):
    pass


class OpenAIBackend:
    def __init__(self, arm: dict):
        from openai import OpenAI
        self.arm = arm
        key = os.environ.get(arm.get("api_key_env", ""), "EMPTY")
        self.client = OpenAI(base_url=arm["base_url"], api_key=key, max_retries=5, timeout=180)
        self.price_in, self.price_out = arm.get("usd_per_mtok", [0.0, 0.0])
        self.max_usd = arm.get("max_usd")
        self.usd = 0.0
        self.lock = threading.Lock()

    def _one(self, text: str, chat: bool, max_tokens: int, temperature: float, top_p: float) -> dict:
        if self.max_usd is not None and self.usd >= self.max_usd:
            raise BudgetExceeded(f"{self.arm['model']}: spent ${self.usd:.2f} >= cap ${self.max_usd}")
        kw = dict(model=self.arm["model"], max_tokens=max_tokens, temperature=temperature,
                  top_p=top_p, extra_body=self.arm.get("extra_body") or None)
        if chat:
            msgs = ([{"role": "system", "content": self.arm["system"]}] if self.arm.get("system") else [])
            r = self.client.chat.completions.create(messages=msgs + [{"role": "user", "content": text}], **kw)
            out = r.choices[0].message.content or ""
        else:
            r = self.client.completions.create(prompt=text, **kw)
            out = r.choices[0].text or ""
        u = r.usage
        tin, tout = (u.prompt_tokens, u.completion_tokens) if u else (0, 0)
        with self.lock:
            self.usd += (tin * self.price_in + tout * self.price_out) / 1e6
        return {"completion": out, "finish_reason": r.choices[0].finish_reason,
                "in_tokens": tin, "out_tokens": tout}

    def generate(self, reqs: list[dict], max_tokens: int, temperature: float, top_p: float = 1.0):
        yield from pmap(lambda q: self._one(q["text"], q["chat"], max_tokens, temperature, top_p),
                        reqs, self.arm.get("concurrency", 8))


class HFBackend:
    usd = 0.0

    def __init__(self, arm: dict):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.arm = torch, arm
        self.tok = AutoTokenizer.from_pretrained(arm["model"], padding_side="left")
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        cuda = torch.cuda.is_available() and arm.get("device", "auto") != "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(
            arm["model"], dtype=torch.bfloat16 if cuda else torch.float32,
            device_map="cuda" if cuda else "cpu")
        self.model.eval()

    def _render(self, q: dict) -> str:
        if not q["chat"]:
            return q["text"]
        msgs = ([{"role": "system", "content": self.arm["system"]}] if self.arm.get("system") else [])
        return self.tok.apply_chat_template(msgs + [{"role": "user", "content": q["text"]}],
                                            tokenize=False, add_generation_prompt=True)

    def generate(self, reqs: list[dict], max_tokens: int, temperature: float, top_p: float = 1.0):
        torch = self.torch
        for batch in chunks(reqs, self.arm.get("batch_size", 4)):
            texts = [self._render(q) for q in batch]
            # chat templates already carry BOS; raw text needs it added
            enc = self.tok(texts, return_tensors="pt", padding=True,
                           add_special_tokens=not batch[0]["chat"]).to(self.model.device)
            enc.pop("token_type_ids", None)
            sample = dict(do_sample=True, temperature=temperature, top_p=top_p) if temperature > 0 \
                else dict(do_sample=False)
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_tokens,
                                          pad_token_id=self.tok.pad_token_id, **sample)
            n_in = enc["input_ids"].shape[1]
            for row in out:
                new = row[n_in:]
                keep = new[new != self.tok.pad_token_id]
                done = self.tok.eos_token_id in new.tolist()
                yield {"completion": self.tok.decode(keep, skip_special_tokens=True),
                       "finish_reason": "stop" if done else "length",
                       "in_tokens": n_in, "out_tokens": int(keep.numel())}


def make_backend(arm: dict):
    return HFBackend(arm) if arm["backend"] == "hf" else OpenAIBackend(arm)


def render(arm: dict, prompt: str) -> tuple[str, bool]:
    """Chat arms get the user prompt; base arms get a matched document-style frame."""
    if arm["mode"] == "chat":
        return prompt, True
    return arm["base_template"].format(prompt=prompt), False


def run_generation(cfg: dict, arm_name: str, prompts: list[dict], path) -> dict:
    arm, s = cfg["models"][arm_name], cfg["sampling"]
    allowed, types = arm.get("prompt_sources"), arm.get("prompt_types")
    done = {r["gen_id"] for r in read_jsonl(path)}
    todo = []
    for p in prompts:
        if (allowed and p["source"] not in allowed) or (types and p["type"] not in types):
            continue
        for i in range(p["k"]):
            gid = sid(arm_name, p["prompt_id"], i)
            if gid not in done:
                text, chat = render(arm, p["prompt"])
                todo.append({"gen_id": gid, "arm": arm_name, "model": arm["model"], "role": arm["role"],
                             "prompt_id": p["prompt_id"], "sample_idx": i, "source": p["source"],
                             "text_type": p["text_type"], "type": p["type"], "prompt": p["prompt"],
                             "text": text, "chat": chat})
    limit = arm.get("max_generations")
    if limit is not None:
        todo = todo[: max(0, limit - len(done))]
    if not todo:
        return {"arm": arm_name, "new": 0, "usd": 0.0}
    backend, w, n = make_backend(arm), JsonlAppender(path), 0
    try:
        gen = backend.generate(todo, s["max_tokens"], s["temperature"], s.get("top_p", 1.0))
        for meta, res in tqdm(zip(todo, gen), total=len(todo), desc=f"generate[{arm_name}]"):
            w.write({**{k: v for k, v in meta.items() if k not in ("text", "chat")},
                     "rendered": None if meta["chat"] else meta["text"], **res})
            n += 1
    except BudgetExceeded as e:
        print(f"STOPPED: {e}")
    finally:
        w.close()
    return {"arm": arm_name, "new": n, "usd": round(backend.usd, 4)}
