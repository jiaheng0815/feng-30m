"""Blend the tied embedding/lm_head of two checkpoints into a base model.

W = (1-w) * s1 + w * s2 for embed_tokens (and lm_head when untied).
Only writes a new directory; never touches source models.
"""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--s1", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--w", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    m1 = AutoModelForCausalLM.from_pretrained(a.s1, dtype=torch.float32)
    m2 = AutoModelForCausalLM.from_pretrained(a.s2, dtype=torch.float32)
    e1 = m1.model.embed_tokens.weight
    e2 = m2.model.embed_tokens.weight
    if e1.shape != e2.shape:
        raise SystemExit("embedding shape mismatch")
    with torch.no_grad():
        merged = e1 * (1.0 - a.w) + e2 * a.w
        base.model.embed_tokens.weight.copy_(merged)
        if not base.config.tie_word_embeddings:
            base.lm_head.weight.copy_(merged)
    base.save_pretrained(a.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
    print(f"wrote {a.out} w={a.w} tied={base.config.tie_word_embeddings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
