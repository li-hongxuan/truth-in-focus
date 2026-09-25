"""Frozen Sentence-BERT encoder.

Questions, node descriptions, and relation descriptions use
sentence-transformers/all-mpnet-base-v2 at a fixed revision. The encoder is
loaded once, and its parameters stay frozen.
"""

from __future__ import annotations

import os

import torch

MODEL_ID = "sentence-transformers/all-mpnet-base-v2"
MODEL_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"

_model = None


def _load():
    global _model
    if _model is not None:
        return _model
    from sentence_transformers import SentenceTransformer

    device = "cpu"
    if torch.cuda.is_available():
        device = f"cuda:{torch.cuda.current_device()}"
    local_only = os.environ.get("SG_EMB_LOCAL_ONLY", "0") == "1"
    kwargs = {"device": device, "trust_remote_code": False}
    if local_only:
        kwargs["local_files_only"] = True
    else:
        kwargs["revision"] = MODEL_REVISION
    _model = SentenceTransformer(MODEL_ID, **kwargs)
    _model.eval()
    for parameter in _model.parameters():
        parameter.requires_grad_(False)
    return _model


@torch.no_grad()
def encode_texts(texts: list[str]) -> torch.Tensor:
    if not texts:
        return torch.zeros((0, embedding_dim()))
    model = _load()
    vectors = model.encode(
        texts,
        convert_to_tensor=True,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return vectors.detach().cpu().float()


def embedding_dim() -> int:
    return int(_load().get_sentence_embedding_dimension())
