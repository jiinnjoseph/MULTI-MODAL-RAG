from __future__ import annotations
import streamlit as st
import uuid
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from PIL import Image
from Retrieval.qdrant_service import get_client
from Embeddings.embeddings import CLIP_EMBED_DIM, TEXT_EMBED_DIM, embed_text, embed_images
from Retrieval.retrieval import DEFAULT_IMAGE_COLLECTION, DEFAULT_TEXT_COLLECTION


client = get_client()


def ensure_collections(client: QdrantClient) -> None:
    existing = {collection.name for collection in client.get_collections().collections}

    if DEFAULT_TEXT_COLLECTION not in existing:
        client.create_collection(
            collection_name=DEFAULT_TEXT_COLLECTION,
            vectors_config=qmodels.VectorParams(
                size=TEXT_EMBED_DIM,
                distance=qmodels.Distance.COSINE,
            ),
        )

    if DEFAULT_IMAGE_COLLECTION not in existing:
        client.create_collection(
            collection_name=DEFAULT_IMAGE_COLLECTION,
            vectors_config=qmodels.VectorParams(
                size=CLIP_EMBED_DIM,
                distance=qmodels.Distance.COSINE,
            ),
        )

    for collection in [DEFAULT_TEXT_COLLECTION, DEFAULT_IMAGE_COLLECTION]:
        for field in ["modality", "document_id"]:
            try:
                client.create_payload_index(
                    collection_name=collection,
                    field_name=field,
                    field_schema=qmodels.PayloadSchemaType.KEYWORD,
                )
            except Exception:
                pass


def _point_id(source: str, modality: str, chunk_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{modality}:{chunk_index}"))

def index_text_chunks(
    client: QdrantClient,
    chunks: list[str],
    modality: str,
    source: str,
    document_id: str | None = None,
) -> int:
    """Embed and upsert text chunks into the shared text collection.

    Used for: document text, audio transcripts, video transcripts/frame
    descriptions, and image vision-LLM descriptions (the text side of an
    image upload — see index_image_vectors() for the CLIP visual side).
    """
    cleaned: list[str] = []

    for chunk in chunks:
        if isinstance(chunk, str):
            text = chunk.strip()
        elif isinstance(chunk, dict):
            text = chunk.get("text", "").strip()
        else:
            continue
        if text:
            cleaned.append(text)

    if not cleaned:
        return 0

    ensure_collections(client)
    vectors = embed_text(cleaned)

    points = [
        qmodels.PointStruct(
            id=_point_id(source, modality, index),
            vector=vector.tolist(),
            payload={
                "text": chunk,
                "document_id": document_id,
                "modality": modality,
                "source": source,
                "filename": source,
                "chunk_index": index,
            },
        )
        for index, (chunk, vector) in enumerate(zip(cleaned, vectors))
    ]
    client.upsert(collection_name=DEFAULT_TEXT_COLLECTION, points=points)
    return len(points)


def index_image_vectors(
    client: QdrantClient,
    images: list[Image.Image],
    *,
    modality: str,
    source: str,
    document_id: str | None = None,
    descriptions: list[str] | None = None,
) -> int:
    """Embed and upsert CLIP visual vectors into the image collection.

    This is the visual counterpart to index_text_chunks(): it populates
    DEFAULT_IMAGE_COLLECTION with CLIP image vectors so retrieve_visual()
    (cross-modal text->image search) has something to actually search.
    Without this, the image collection stays empty and retrieve_visual()
    will always return zero results regardless of what's uploaded.

    `images` should be the raw PIL images (one per video frame, or a
    single-item list for a standalone image upload) — not text chunks.
    `descriptions`, if provided, is stored alongside each vector purely
    as payload context (e.g. for display), not used for embedding.
    """
    if not images:
        return 0

    ensure_collections(client)
    vectors = embed_images(images)

    points = []
    for index, vector in enumerate(vectors):
        payload = {
            "document_id": document_id,
            "modality": modality,
            "source": source,
            "filename": source,
            "chunk_index": index,
        }
        if descriptions and index < len(descriptions):
            payload["text"] = descriptions[index]

        points.append(
            qmodels.PointStruct(
                id=_point_id(source, f"{modality}_visual", index),
                vector=vector.tolist(),
                payload=payload,
            )
        )

    client.upsert(collection_name=DEFAULT_IMAGE_COLLECTION, points=points)
    return len(points)