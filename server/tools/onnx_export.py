"""Export the search model to ONNX, once, on your own machine: the serving path that needs no torch (ROADMAP 9.4).

    python -m tools.onnx_export            # from server/, into data/models/embedder
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

from ingestion.onnx_embedder import OnnxEmbedder
from utils import config

OUT = config.DATA_DIR / "models" / "embedder"
INPUTS = ("input_ids", "attention_mask", "token_type_ids")


def export(out: Path) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.EMBED_MODEL)
    model = AutoModel.from_pretrained(config.EMBED_MODEL, dtype=torch.float32).eval()
    sample = tokenizer(["a sample sentence", "and another"], padding=True, return_tensors="pt")
    names = [n for n in INPUTS if n in sample]

    class Wrapped(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, *args):
            return self.inner(**dict(zip(names, args))).last_hidden_state

    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            Wrapped(model), tuple(sample[n] for n in names), str(out / "model.onnx"),
            input_names=names, output_names=["last_hidden_state"],
            dynamic_axes={n: {0: "batch", 1: "sequence"} for n in (*names, "last_hidden_state")},
            opset_version=17, dynamo=False,
        )
    tokenizer.backend_tokenizer.save(str(out / "tokenizer.json"))
    (out / "meta.json").write_text(json.dumps({"repo": config.EMBED_MODEL, "max_length": config.EMBED_MAX_TOKENS},
                                              indent=2), encoding="utf-8")


def error(out: Path) -> float:
    """The largest disagreement between the exported vectors and the ones Neon was filled with."""
    from ingestion import embedder

    texts = ["Revenue increased 6% year over year.", "The company faces currency risk.", "Who is the CEO?"]
    return float(np.abs(embedder.embed(texts) - OnnxEmbedder(out).embed(texts)).max())


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    export(OUT)
    worst = error(OUT)
    if worst > 1e-3:
        shutil.rmtree(OUT)
        raise SystemExit(f"ONNX disagrees with PyTorch by {worst:.2e}; not kept")
    print(f"{OUT}: {(OUT / 'model.onnx').stat().st_size / 1e6:.0f} MB, max |onnx - torch| = {worst:.1e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
