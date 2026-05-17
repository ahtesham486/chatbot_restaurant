"""
CPU-only embeddings using ONNX Runtime + HuggingFace tokenizers.
No PyTorch. No Rust. No compilation. Works on Python 3.14.

Model: BAAI/bge-small-en-v1.5
  - 384-dim dense embeddings
  - Excellent semantic search quality
  - ~24MB ONNX model, downloaded once and cached
"""
import logging
import os
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

MODEL_REPO = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
CACHE_DIR = Path("model_cache")

_session = None      # onnxruntime InferenceSession
_tokenizer = None    # HuggingFace tokenizer


def _ensure_model_downloaded() -> Path:
    """Download the ONNX model + tokenizer from HuggingFace if not cached."""
    CACHE_DIR.mkdir(exist_ok=True)
    model_dir = CACHE_DIR / "bge-small-en-v1.5"
    onnx_path = model_dir / "onnx" / "model.onnx"

    if onnx_path.exists():
        return model_dir

    logger.info(f"Downloading embedding model from HuggingFace: {MODEL_REPO}")
    logger.info("(First run only — ~25MB download, cached afterwards)")

    from huggingface_hub import hf_hub_download

    # Download only what we need from Xenova's public ONNX conversion
    hf_hub_download(
        repo_id="Xenova/bge-small-en-v1.5",
        filename="onnx/model.onnx",
        local_dir=str(model_dir),
    )
    hf_hub_download(
        repo_id="Xenova/bge-small-en-v1.5",
        filename="tokenizer.json",
        local_dir=str(model_dir),
    )

    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found after download at {model_dir}")

    logger.info(f"Model downloaded to: {model_dir}")
    return model_dir


def _get_session():
    """Lazy-load the ONNX inference session (singleton)."""
    global _session
    if _session is not None:
        return _session

    import onnxruntime as ort

    model_dir = _ensure_model_downloaded()

    onnx_file = None
    for candidate in [
        model_dir / "onnx" / "model.onnx",
        model_dir / "model.onnx",
    ]:
        if candidate.exists():
            onnx_file = candidate
            break

    if onnx_file is None:
        raise FileNotFoundError(f"model.onnx not found in {model_dir}")

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = max(1, os.cpu_count() // 2)
    opts.intra_op_num_threads = max(1, os.cpu_count() // 2)
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    _session = ort.InferenceSession(
        str(onnx_file),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    logger.info(f"ONNX session loaded: {onnx_file.name}")
    return _session


def _get_tokenizer():
    """Lazy-load the HuggingFace tokenizer (singleton)."""
    global _tokenizer
    if _tokenizer is not None:
        return _tokenizer

    from tokenizers import Tokenizer

    model_dir = _ensure_model_downloaded()
    # tokenizer.json is in the root of the model directory
    tokenizer_file = model_dir / "tokenizer.json"

    if not tokenizer_file.exists():
        raise FileNotFoundError(f"tokenizer.json not found in {model_dir}")

    _tokenizer = Tokenizer.from_file(str(tokenizer_file))
    _tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=128)
    _tokenizer.enable_truncation(max_length=128)
    logger.info("Tokenizer loaded.")
    return _tokenizer


def _mean_pool(token_embeddings: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """Mean pooling over token embeddings, weighted by attention mask."""
    mask_expanded = attention_mask[:, :, np.newaxis].astype(np.float32)
    sum_embeddings = np.sum(token_embeddings * mask_expanded, axis=1)
    sum_mask = np.clip(mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
    return sum_embeddings / sum_mask


def _normalize(embeddings: np.ndarray) -> np.ndarray:
    """L2-normalize embeddings so cosine similarity = dot product."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.clip(norms, a_min=1e-9, a_max=None)


def _run_inference(texts: List[str]) -> np.ndarray:
    """Run texts through the ONNX model and return normalized embeddings."""
    session = _get_session()
    tokenizer = _get_tokenizer()

    encoded = tokenizer.encode_batch(texts)
    input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
    attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
    token_type_ids = np.zeros_like(input_ids)

    inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
    }
    # Check which inputs the model actually expects
    expected_inputs = {inp.name for inp in session.get_inputs()}
    inputs = {k: v for k, v in inputs.items() if k in expected_inputs}

    outputs = session.run(None, inputs)
    last_hidden_state = outputs[0]  # shape: (batch, seq_len, hidden_size)
    pooled = _mean_pool(last_hidden_state, attention_mask)
    return _normalize(pooled)


def embed_text(text: str) -> List[float]:
    """Embed a single text string into a normalized vector."""
    embeddings = _run_inference([text])
    return embeddings[0].tolist()


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a batch of texts. Much faster than calling embed_text in a loop."""
    if not texts:
        return []
    # Process in batches of 32 to manage memory
    all_embeddings = []
    for i in range(0, len(texts), 32):
        batch = texts[i:i + 32]
        batch_embeddings = _run_inference(batch)
        all_embeddings.extend(batch_embeddings.tolist())
    return all_embeddings


def get_embedding_dimension() -> int:
    """Return vector dimension (384 for bge-small-en-v1.5)."""
    return EMBEDDING_DIM


def build_menu_item_text(item: dict) -> str:
    """
    Build a rich text string for a menu item to maximise embedding quality.
    The more descriptive text we provide, the better semantic search works.
    """
    parts = [
        item.get("name", ""),
        item.get("category", ""),
        item.get("description", ""),
    ]
    tags = item.get("tags", [])
    if tags:
        parts.append("Keywords: " + ", ".join(tags))
    dietary = item.get("dietary", [])
    if dietary:
        parts.append("Dietary: " + ", ".join(dietary))
    price = item.get("price")
    if price is not None:
        parts.append(f"Price: {price}")
    return " | ".join(p for p in parts if p)
