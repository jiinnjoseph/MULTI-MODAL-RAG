from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Literal
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from Embeddings.embeddings import embed_text_query
from Embeddings.embeddings import embed_text_for_image_search
from Retrieval.qdrant_service import get_client


Modality = Literal["document", "image", "audio", "video", "all"]
VectorSpace = Literal["text", "image"]

DEFAULT_TEXT_COLLECTION = "rag_text"
DEFAULT_IMAGE_COLLECTION = "rag_image"

TEXT_MODALITIES = {"document", "image", "audio", "video"}
VISUAL_MODALITIES = {"image", "video"}


class RetrievalResult:
    """Lightweight result container for retrieval hits."""
    __slots__ = ("id", "score", "modality", "vector_space", "text", "source", "payload")

    def __init__(self, id: str | int, score: float, modality: str, vector_space: str, text: str | None, source: str | None, payload: dict[str, Any]):
        self.id = id
        self.score = score
        self.modality = modality
        self.vector_space = vector_space
        self.text = text
        self.source = source
        self.payload = payload

    def __repr__(self) -> str:  # pragma: no cover - simple repr
        return f"RetrievalResult(id={self.id!r}, score={self.score:.4f}, modality={self.modality!r})"



def _modality_filter(modalities: set[str] | None) -> qmodels.Filter | None:
    if not modalities:
        return None
    return qmodels.Filter(
        must=[
            qmodels.FieldCondition(
                key="modality",
                match=qmodels.MatchAny(any=sorted(modalities)),
            )
        ]
    )


def _normalize_modalities(modality: Modality | list[str] | tuple[str, ...]) -> set[str]:
    if modality == "all":
        return set(TEXT_MODALITIES)
    if isinstance(modality, str):
        return {modality}
    return set(modality)


def _point_to_result(point: Any, vector_space: VectorSpace) -> RetrievalResult:
    payload = dict(point.payload or {})
    return RetrievalResult(
        id=point.id,
        score=float(point.score),
        modality=str(payload.get("modality", "unknown")),
        vector_space=vector_space,
        text=payload.get("text"),
        source=payload.get("source") or payload.get("filename"),
        payload=payload,
    )


def _search_collection(
    client: QdrantClient,
    collection_name: str,
    query_vector: list[float],
    vector_space: VectorSpace,
    limit: int,
    score_threshold: float | None,
    query_filter: qmodels.Filter | None,
    document_id: str | None = None,
    modality:str | None = None,
    ) -> list[RetrievalResult]:
        must = []

        if query_filter:
            must.extend(query_filter.must or [])

        if document_id:
            must.append(
                qmodels.FieldCondition(
                    key="document_id",
                    match=qmodels.MatchValue(value=document_id),
                )
            )

        if modality:
             must.append(
        qmodels.FieldCondition(
            key="modality",
            match=qmodels.MatchValue(value=modality),
        )
    )
        final_filter = (
            qmodels.Filter(must=must)
            if must
            else None
        )
        response = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=final_filter,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
        )
        return [_point_to_result(point, vector_space) for point in response.points]


def retrieve_text(
    query: str,
    client: QdrantClient,
    collection_name: str = DEFAULT_TEXT_COLLECTION,
    modality: Modality | list[str] | tuple[str, ...] = "all",
    limit: int = 5,
    document_id: str | None = None,
    score_threshold: float | None = None,
) -> list[RetrievalResult]:
    """
    Retrieve text-space chunks for documents, image descriptions, audio
    transcripts, and video transcripts/descriptions.

    Expected payload fields: modality, text, source/filename, chunk_index.
    """
    modalities = _normalize_modalities(modality) & TEXT_MODALITIES
    

    query_vector = embed_text_query(query).tolist()
    return _search_collection(
        client=client,
        collection_name=collection_name,
        query_vector=query_vector,
        vector_space="text",
        limit=limit,
        score_threshold=score_threshold,
        document_id=document_id,
        query_filter=_modality_filter(modalities),
    )


def retrieve_visual(
    query: str,
    client: QdrantClient,
    collection_name: str = DEFAULT_IMAGE_COLLECTION,
    modality: Literal["image", "video", "all"] | list[str] | tuple[str, ...] = "all",
    limit: int = 5,
    score_threshold: float | None = None,
    document_id: str | None = None,
) -> list[RetrievalResult]:
    """
    Retrieve CLIP visual vectors for images and sampled video frames.

    Expected payload fields: modality, source/filename, text optional.
    Query text is embedded with CLIP using embed_text_for_image_search().
    """
    modalities = _normalize_modalities(modality) & VISUAL_MODALITIES


    query_vector = embed_text_for_image_search([query])[0].tolist()
    return _search_collection(
        client=client,
        collection_name=collection_name,
        query_vector=query_vector,
        vector_space="image",
        limit=limit,
        score_threshold=score_threshold,
        document_id=document_id,
        query_filter=_modality_filter(modalities),
    )


def retrieve_documents(
    query: str,
    client: QdrantClient,
    collection_name: str = DEFAULT_TEXT_COLLECTION,
    limit: int = 5,
    score_threshold: float | None = None,
    document_id: str | None = None,
) -> list[RetrievalResult]:
    return retrieve_text(query, client, collection_name, "document", limit, score_threshold, document_id=document_id,)


def retrieve_images(
    query: str,
    client: QdrantClient,
    text_collection: str = DEFAULT_TEXT_COLLECTION,
    image_collection: str = DEFAULT_IMAGE_COLLECTION,
    limit: int = 5,
    document_id: str | None = None,
    score_threshold: float | None = None,
    include_descriptions: bool = True,
    include_visual: bool = True,
) -> list[RetrievalResult]:
    results: list[RetrievalResult] = []
    if include_descriptions:
        results.extend(retrieve_text(query, client, text_collection, "image", limit, score_threshold,document_id=document_id))
    if include_visual:
        results.extend(retrieve_visual(query, client, image_collection, "image", limit, score_threshold,document_id=document_id))
    return _rank_results(results, limit)


def retrieve_audio(
    query: str,
    client: QdrantClient,
    collection_name: str = DEFAULT_TEXT_COLLECTION,
    limit: int = 5,
    document_id: str | None = None,
    score_threshold: float | None = None,
) -> list[RetrievalResult]:
    return retrieve_text(query, client, collection_name, "audio", limit, score_threshold,document_id=document_id)


def retrieve_videos(
    query: str, client: QdrantClient, text_collection: str = DEFAULT_TEXT_COLLECTION,
    image_collection: str = DEFAULT_IMAGE_COLLECTION,
    limit: int = 5,
    score_threshold: float | None = None,
    include_transcripts: bool = True,
    document_id: str | None = None,
    include_visual: bool = True,) -> list[RetrievalResult]:
    results: list[RetrievalResult] = []
    if include_transcripts:
        results.extend(retrieve_text(query, client, text_collection, "video", limit, score_threshold,document_id=document_id))
    if include_visual:
        results.extend(retrieve_visual(query, client, image_collection, "video", limit, score_threshold,document_id=document_id))
    return _rank_results(results, limit)


def retrieve_all(
    query: str,
    client: QdrantClient,
    text_collection: str = DEFAULT_TEXT_COLLECTION,
    image_collection: str = DEFAULT_IMAGE_COLLECTION,
    limit: int = 10,
    per_space_limit: int | None = None,
    score_threshold: float | None = None,
    document_id: str | None = None,
) -> list[RetrievalResult]:
    """
    Retrieve across all supported datatypes.

    Text-space results cover documents, image descriptions, audio transcripts,
    and video transcripts/frame descriptions. Visual-space results cover CLIP
    image/video vectors. Scores are sorted descending inside the combined list.
    """
    per_space = per_space_limit or limit
    results = []
    results.extend(
        retrieve_text(
            query=query,
            client=client,
            collection_name=text_collection,
            modality="all",
            limit=per_space,
            score_threshold=score_threshold,
            document_id=document_id
        )
    )
    results.extend(
        retrieve_visual(
            query=query,
            client=client,
            collection_name=image_collection,
            modality="all",
            limit=per_space,
            score_threshold=score_threshold,
            document_id=document_id
        )
    )
    return _rank_results(results, limit)


def retrieve(
    query: str,
    client: QdrantClient,
    datatype: Modality = "all",
    text_collection: str = DEFAULT_TEXT_COLLECTION,
    image_collection: str = DEFAULT_IMAGE_COLLECTION,
    limit: int = 10,
    document_id: str |None=None,
    score_threshold: float | None = None,
) -> list[RetrievalResult]:
    """Single entry point for retrieval by datatype."""
    if datatype == "document":
        return retrieve_documents(query, client, text_collection, limit, score_threshold,document_id)
    if datatype == "image":
        return retrieve_images(query, client, text_collection, image_collection, limit, score_threshold,document_id)
    if datatype == "audio":
        return retrieve_audio(query, client, text_collection, limit, score_threshold,document_id)
    if datatype == "video":
        return retrieve_videos(query, client, text_collection, image_collection, limit, score_threshold,document_id)
    if datatype == "all":
        return retrieve_all(query, client, text_collection, image_collection, limit,document_id=document_id, score_threshold=score_threshold,)
    raise ValueError(f"Unsupported datatype: {datatype!r}")


def _rank_results(results: list[RetrievalResult],limit: int):
    text_results = [
        r for r in results
        if r.vector_space == "text"
    ]

    image_results = [
        r for r in results
        if r.vector_space == "image"
    ]

    text_results.sort(
        key=lambda x: x.score,
        reverse=True
    )

    image_results.sort(
        key=lambda x: x.score,
        reverse=True
    )

    combined = (
        text_results[: limit // 2]
        + image_results[: limit // 2]
    )

    return combined


def results_as_context(results: list[RetrievalResult], max_chars: int = 4000 , limit = 10) -> str:
    """Convert retrieval results into compact context for your final RAG prompt."""
    parts: list[str] = []
    total = 0
    for result in results[:limit]:
        text = (result.text or "").strip()
        if not text:
            continue
        header = f"[{result.modality} | {result.vector_space} | score={result.score:.4f} | source={result.source}]"
        block = f"{header}\n{text}"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)