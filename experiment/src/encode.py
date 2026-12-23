"""Векторы фраз без меток, межфразового контекста и настройки Qwen."""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, AutoModel


@torch.inference_mode()
def encode(texts, tokenizer, model):
    batch = tokenizer([t or " " for t in texts], padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
    hidden = model(**batch, use_cache=False).last_hidden_state
    mask = batch.attention_mask.unsqueeze(-1)
    mean = (hidden.float() * mask).sum(1) / mask.sum(1)
    mean[[not t for t in texts]] = 0
    assert hidden.dtype == torch.float16 and torch.isfinite(mean).all()
    return mean.cpu().numpy(), int(mask.sum(1).max())


def load():
    path = os.environ["MODEL"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="right")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.float16,
                                      attn_implementation="eager").to("cuda").eval().requires_grad_(False)
    return tok, model


def main():
    tok, model = load()
    path = os.environ["MODEL"]
    rows = [json.loads(line) for line in Path("data/texts.jsonl").read_text().splitlines()]
    start = time.perf_counter()
    chunks, longest = [], 0
    for i in range(0, len(rows), 64):
        x, length = encode(rows[i:i+64], tok, model)
        longest = max(longest, length)
        chunks.append(x)
        if not i:
            print("First 64", x.shape, time.perf_counter()-start, flush=True)
    x = np.vstack(chunks)
    meta = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                transformers=transformers.__version__, numpy=np.__version__, checkpoint=Path(path).name,
                shape=x.shape, max_tokens=longest, seconds=time.perf_counter()-start,
                peak_bytes=torch.cuda.max_memory_allocated(), job=os.getenv("SLURM_JOB_ID"))
    print(meta)
    np.save("data/x.npy", x)
    Path("results/encoding.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    main()
