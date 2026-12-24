"""The exported search model on onnxruntime + tokenizers alone: no torch (`tools.onnx_export`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class OnnxEmbedder:
    def __init__(self, directory: Path, threads: int = 2):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        directory = Path(directory)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(json.loads((directory / "meta.json").read_text(encoding="utf-8"))["max_length"])
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(directory / "model.onnx"), options, providers=["CPUExecutionProvider"])

    def embed(self, texts: list[str]) -> np.ndarray:
        """CLS-pooled unit vectors, as `ingestion.embedder` makes them."""
        encodings = self.tokenizer.encode_batch(texts)
        feed = {"input_ids": [e.ids for e in encodings], "attention_mask": [e.attention_mask for e in encodings],
                "token_type_ids": [e.type_ids for e in encodings]}
        hidden = self.session.run(None, {i.name: np.array(feed[i.name], dtype=np.int64)
                                         for i in self.session.get_inputs()})[0][:, 0]
        return hidden / np.clip(np.linalg.norm(hidden, axis=1, keepdims=True), 1e-12, None)
