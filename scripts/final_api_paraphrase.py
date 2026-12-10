"""Item 8 (docs/final-runs-todo.md): Phase 4a paraphrase stage for the API models only: spans, not negatives
(the negatives stay OLMo's). Optional argv[1]: limit events (test).
Run from the repo root with OPENROUTER_API_KEY set: .venv/bin/python scripts/final_api_paraphrase.py"""
import sys
from phase1.common import ROOT, load_config, out_dir, read_jsonl
from phase4 import interp
from phase4.common import select_events
cfg = load_config("data/finalruns/para/api.yaml")
out, p1 = out_dir(cfg), ROOT / cfg["phase1_dir"]
arm = cfg["arm"]
gens = {g["gen_id"]: g for g in read_jsonl(p1 / f"gens_{arm}.jsonl")}
events = select_events(read_jsonl(p1 / "events.jsonl"), gens, arm, cfg["max_events"])
if len(sys.argv) > 1: events = events[:int(sys.argv[1])]
print(out, len(events), cfg["interp"]["models"])
n = interp.run_paraphrase(events, gens, out / "paraphrases.jsonl", cfg["interp"])
text = {e["event_id"]: e["text"] for e in events}
from collections import Counter
ok, tot = Counter(), Counter()
for p in interp.load_paraphrases(out / "paraphrases.jsonl", None):
    if p["event_id"] in text:
        tot[p["source"]] += 1
        ok[p["source"]] += interp.segments(text[p["event_id"]], p["text"], cfg["interp"]) is not None
print(n, "new;", {s: f"{ok[s]}/{tot[s]}" for s in tot})
