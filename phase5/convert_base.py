"""Make a bf16 copy of OLMo 2 32B (base), whose Hub checkpoint is fp32 (129 GB), one shard at a
time so the pod's 150 GB volume never holds more than the Instruct model + one copy of the base.
Shards already in the HF cache are converted and their fp32 blob deleted; the rest are downloaded
to the container disk (/root/tmp), converted, and deleted."""
import json, os
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

REPO, OUT, TMP = "allenai/OLMo-2-0325-32B", Path("/workspace/olmo2-32b-base-bf16"), Path("/root/tmp")
OUT.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
small = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "model.safetensors.index.json"]
for f in small:
    try:
        p = hf_hub_download(REPO, f)
    except Exception as e:
        print("skip", f, e); continue
    s = Path(p).read_text()
    if f == "config.json":
        c = json.loads(s); c["torch_dtype"] = "bfloat16"; s = json.dumps(c, indent=2)
    if f == "model.safetensors.index.json":
        c = json.loads(s); c["metadata"]["total_size"] = c["metadata"]["total_size"] // 2; s = json.dumps(c, indent=2)
    (OUT / f).write_text(s)
idx = json.loads((OUT / "model.safetensors.index.json").read_text())
shards = sorted(set(idx["weight_map"].values()))
for sh in shards:
    if (OUT / sh).exists():
        continue
    try:
        src = Path(hf_hub_download(REPO, sh, local_files_only=True)); cached = True
    except Exception:
        src = Path(hf_hub_download(REPO, sh, local_dir=TMP)); cached = False
    t = {k: v.to(torch.bfloat16) for k, v in load_file(str(src)).items()}
    save_file(t, str(OUT / (sh + ".part")), metadata={"format": "pt"})
    os.rename(OUT / (sh + ".part"), OUT / sh)
    real = src.resolve()
    real.unlink()
    if cached:
        src.unlink(missing_ok=True)
    print("converted", sh, "cached" if cached else "downloaded", flush=True)
print("ALL DONE", len(shards), flush=True)
