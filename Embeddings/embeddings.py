from __future__ import annotations
from functools import lru_cache
import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor


TEXT_EMBED_MODEL = "BAAI/bge-base-en-v1.5"
TEXT_EMBED_DIM = 768
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CLIP_EMBED_DIM = 512

def _resolve_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


_DEVICE = _resolve_device()


@lru_cache(maxsize=1)
def _get_text_model() -> SentenceTransformer:
    return SentenceTransformer(TEXT_EMBED_MODEL, device=_DEVICE)


def embed_text(chunks: list[str], batch_size: int = 32) -> np.ndarray:

    if not chunks:
        return np.empty((0, TEXT_EMBED_DIM), dtype="float32")

    model = _get_text_model()
    vectors = model.encode(chunks, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,)
    return vectors.astype("float32")


def embed_text_query(query: str) -> np.ndarray:
    """
    Embed a single SEARCH QUERY using BGE's recommended instruction
    prefix. BGE retrieval quality depends on this prefix being present
    on queries (and absent on the passages they're matched against).

    Returns a (768,) float32 vector.
    """
    model = _get_text_model()
    vector = model.encode(
        BGE_QUERY_PREFIX + query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vector.astype("float32")

@lru_cache(maxsize=1)
def _get_clip():
    """Lazily load CLIP model + processor once per process."""
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(_DEVICE)
    model.eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    return model, processor


def embed_images(images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
    """
    Embed a list of PIL images using CLIP's vision encoder.
    Returns an (N, 512) float32 array, L2-normalized (so cosine similarity
    in Qdrant behaves correctly).
    """
    if not images:
        return np.empty((0, CLIP_EMBED_DIM), dtype="float32")

    model, processor = _get_clip()
    vectors: list[np.ndarray] = []

    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size]
        inputs = processor(images=batch, return_tensors="pt").to(_DEVICE)
        with torch.inference_mode():
            features = model.get_image_features(**inputs)
        features = features / features.norm(p=2, dim=-1, keepdim=True)
        vectors.extend(features.cpu().numpy())

    return np.array(vectors, dtype="float32")


def embed_text_for_image_search(queries: list[str]) -> np.ndarray:
    """
    Embed text using CLIP's text encoder, projected into the SAME 512-dim
    space as embed_images(). Use this when a user's text query should be
    matched against the "image" vector space (cross-modal retrieval).

    Do NOT use this for the "text" vector space -- that uses BGE
    embeddings (embed_text), which is a different, non-comparable space.
    """
    if not queries:
        return np.empty((0, CLIP_EMBED_DIM), dtype="float32")

    model, processor = _get_clip()
    inputs = processor(text=queries, return_tensors="pt", padding=True).to(_DEVICE)
    with torch.inference_mode():
        features = model.get_text_features(**inputs)
    features = features / features.norm(p=2, dim=-1, keepdim=True)
    return features.cpu().numpy().astype("float32")