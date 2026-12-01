"""Residual-stream activations for teacher-forced text, and steering hooks.

Conventions (everything in Phases 2-4 relies on these):

  layer l   the l-th transformer block, 0-indexed. Its activation is the residual
            stream after that block, read with a forward hook on the block. For
            every block but the last this equals `hidden_states[l + 1]`
            (`hidden_states[0]` is the embedding output); recent transformers
            versions return the last entry after the final norm, and collect
            hidden states before a steering hook is applied, so `hidden_states` is
            not used here.
  index t   the t-th token of the completion. Every per-token array is aligned so
            that entry t describes token t:
              acts[:, t]   residual at the position whose input is token t
              logprob[t]   log p(token t | everything before it)
              entropy[t]   entropy of the distribution token t was drawn from
            logprob and entropy therefore come from the logits one position earlier
            than acts[:, t].
  offsets   character offsets into the completion string. The completion is
            tokenized on its own and appended to the prefix ids, which is what the
            model did when it generated the text after the prefix.
"""
from __future__ import annotations

import contextlib

import re

import numpy as np
import torch


def load_model(name: str, device: str | None = None):
    """Model (eval mode; bf16 on GPU, float32 on CPU) and tokenizer."""
    from transformers import AutoModelForCausalLM
    cuda = torch.cuda.is_available() if device is None else device != "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16 if cuda else torch.float32, device_map="cuda" if cuda else "cpu")
    return model.eval(), load_tokenizer(name)


def load_tokenizer(name: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def blocks(model):
    return model.model.layers


def pick_layers(model, fracs: list[float]) -> list[int]:
    """Layers at the given fractions of depth (64 blocks, 0.5 -> layer 32)."""
    n = len(blocks(model))
    return sorted({min(n - 1, round(f * n)) for f in fracs})


def gen_prompt(gen: dict) -> tuple[str, bool]:
    """(prompt, chat) for a Phase 1 generation row: base arms carry the exact text
    the model continued in `rendered`; chat arms got `prompt` as the user turn."""
    return (gen["rendered"], False) if gen.get("rendered") else (gen["prompt"], True)


def prefix_ids(tok, prompt: str, chat: bool = True, system: str | None = None) -> list[int]:
    """Token ids the model saw before its first generated token.

    chat: the chat template with the generation prompt, tokenized without adding
          special tokens, as a chat endpoint does. (The 32B-Instruct template has
          no BOS; the 1B one used in the tests starts with one.)
    raw:  the text as the tokenizer encodes it, which is what Phase 1's completion
          endpoint did (the OLMo 2 tokenizer adds no BOS). An empty prefix becomes a
          lone BOS so that the first completion token still has a predecessor."""
    if not chat:
        return tok(prompt).input_ids or [tok.bos_token_id]
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False).input_ids


def encode_completion(tok, text: str, split_newlines: bool):
    """-> (ids, offsets). With `split_newlines` every newline is its own token.
    Measured on OLMo 2 32B Instruct: the model emits "\n\n" as two "\n" tokens, while
    the tokenizer merges them, so plain re-tokenization reproduced the sampled ids in
    0 of 48 generations (about 10 tokens short of 300) and this in 35 of 48. The rest
    differ at an occasional non-canonical word split, which the text cannot recover."""
    ids, offs, pos = [], [], 0
    for piece in (re.split(r"(\n)", text) if split_newlines else [text]):
        if piece:
            enc = tok(piece, add_special_tokens=False, return_offsets_mapping=True)
            ids += enc.input_ids
            offs += [(a + pos, b + pos) for a, b in enc.offset_mapping]
            pos += len(piece)
    return ids, np.array(offs, dtype=np.int32).reshape(-1, 2)


def build_context(tok, prompt: str, completion: str, chat: bool = True, system: str | None = None,
                  split_newlines: bool | None = None):
    """-> (ids, start, offsets): ids[start:] are the completion's tokens and
    offsets[t] = (char_start, char_end) of completion token t within `completion`.
    `split_newlines` defaults to `chat`: M_base's completions already re-tokenize to
    their original length in 108 of 120 cases without it."""
    pre = prefix_ids(tok, prompt, chat, system)
    ids, offsets = encode_completion(tok, completion, chat if split_newlines is None else split_newlines)
    return pre + ids, len(pre), offsets


def span_mask(offsets: np.ndarray, char_start: int, char_end: int) -> np.ndarray:
    """Completion tokens whose characters overlap [char_start, char_end)."""
    return (offsets[:, 0] < char_end) & (offsets[:, 1] > char_start)


@torch.no_grad()
def forward(model, ids: list[int], start: int, layers: list[int]) -> dict:
    """One forward pass over `ids`; arrays for the completion tokens ids[start:]
    (T of them), aligned as described in the module docstring:
        ids (T,) int32 · acts (len(layers), T, d) float16 · logprob, entropy (T,) float32
    Inside `steer` / `cap`, acts at the edited layer are the edited ones.
    """
    assert 1 <= start <= len(ids), "the first completion token needs a predecessor"
    x = torch.tensor([ids], device=model.device)
    got = {}

    def keep(l):
        def hook(module, args, output):
            got[l] = (output[0] if isinstance(output, tuple) else output)[0, start:]
        return hook
    # registered now, hence after any steering hook already on the block: hooks run in order
    hooks = [blocks(model)[l].register_forward_hook(keep(l)) for l in layers]
    try:
        logits = model(input_ids=x).logits
    finally:
        for h in hooks:
            h.remove()
    logp = torch.log_softmax(logits[0, start - 1:-1].float(), -1)         # row t predicts completion token t
    acts = torch.stack([got[l] for l in layers]).to(torch.float16).cpu().numpy()
    assert np.isfinite(acts).all(), "activation overflowed float16"
    return {"ids": np.array(ids[start:], dtype=np.int32), "layers": np.array(layers),
            "acts": acts,
            "logprob": logp.gather(1, x[0, start:, None])[:, 0].cpu().numpy(),
            "entropy": -(logp.exp() * logp).sum(-1).cpu().numpy()}


def projection(acts: np.ndarray, directions) -> np.ndarray:
    """acts (L, T, d) onto directions (L, d), one per layer -> (L, T) float32.
    Directions are used as given: pass unit vectors to get p_t."""
    return np.einsum("ltd,ld->lt", acts.astype(np.float32), np.asarray(directions, dtype=np.float32))


def project(model, tok, prompt: str, completion: str, layers: list[int], chat: bool = True,
            system: str | None = None, directions: dict | None = None, split_newlines: bool | None = None) -> dict:
    """Teacher-force `completion` after `prompt` and return per-token signals: the
    arrays of `forward`, `offsets` (T, 2), and `proj_<name>` (L, T) for every entry
    of `directions` (name -> (L, d) array, rows in the order of `layers`).

    chat=True puts `prompt` in a user turn (M_post); chat=False continues `prompt`
    as raw text (M_base, or a document with prompt=""). split_newlines: as in
    `build_context`; set it to score M_post's text as raw text with M_post's tokens."""
    ids, start, offsets = build_context(tok, prompt, completion, chat, system, split_newlines)
    sig = forward(model, ids, start, layers)
    sig["offsets"] = offsets
    for name, d in (directions or {}).items():
        sig[f"proj_{name}"] = projection(sig["acts"], d)
    return sig


@torch.no_grad()
def generate(model, tok, prefixes: list[list[int]], max_new_tokens: int,
             temperature: float = 0.7, top_p: float = 1.0) -> list[str]:
    """Sample one continuation per prefix (a batch; left-padded). Hooks from
    `steer` / `cap` apply if this is called inside them."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    n = max(map(len, prefixes))
    ids = torch.tensor([[pad] * (n - len(p)) + p for p in prefixes], device=model.device)
    mask = torch.tensor([[0] * (n - len(p)) + [1] * len(p) for p in prefixes], device=model.device)
    # top_k=0: transformers otherwise falls back to top-50 sampling, which Phase 1 (vLLM) did not use
    sample = (dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=0) if temperature > 0
              else dict(do_sample=False))
    out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                         pad_token_id=pad, **sample)
    texts = []
    for row in out[:, n:].tolist():
        if tok.eos_token_id in row:
            row = row[:row.index(tok.eos_token_id)]
        texts.append(tok.decode(row, skip_special_tokens=True))
    return texts


@contextlib.contextmanager
def _edit(model, layer: int, fn):
    """Replace the output h of block `layer` (every position) by fn(h) while active."""
    def hook(module, args, output):
        if isinstance(output, tuple):
            return (fn(output[0]), *output[1:])
        return fn(output)
    handle = blocks(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def steer(model, layer: int, vector):
    """Context manager: add `vector` (d,) to the residual stream after block `layer`
    at every position, in forward passes and in `generate`."""
    v = torch.as_tensor(vector)
    return _edit(model, layer, lambda h: h + v.to(h))


def cap(model, layer: int, direction, lo: float | None = None, hi: float | None = None):
    """Context manager: clamp the projection of the residual after block `layer`
    onto `direction` (normalised here) into [lo, hi], leaving the orthogonal part
    untouched. Activation capping in Lu et al. (2026) is a floor on the Assistant
    axis: cap(model, layer, axis, lo=tau)."""
    assert lo is not None or hi is not None
    v = torch.as_tensor(direction, dtype=torch.float32)
    v = v / v.norm()

    def fn(h):                                   # float32: a bf16 dot product over d is too coarse to clamp on
        u = v.to(h.device)
        p = h.float() @ u
        return h + ((p.clamp(lo, hi) - p)[..., None] * u).to(h.dtype)
    return _edit(model, layer, fn)
