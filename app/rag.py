"""
Vector DB layer using Qdrant.
- Default: local file storage at ./qdrant_db (no account needed)
- Optional: Qdrant Cloud by setting QDRANT_URL + QDRANT_API_KEY in .env

Handles per-restaurant collections so multiple tenants stay isolated.
"""
import logging
import os
from typing import List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    SearchParams,
)

from app.embeddings import embed_text, embed_texts, build_menu_item_text, get_embedding_dimension

logger = logging.getLogger(__name__)

QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip()
LOCAL_QDRANT_PATH = "./qdrant_db"

_client: Optional[QdrantClient] = None


def get_qdrant_client() -> QdrantClient:
    """Get singleton Qdrant client (local file or cloud)."""
    global _client
    if _client is None:
        if QDRANT_URL:
            logger.info(f"Connecting to Qdrant Cloud: {QDRANT_URL}")
            _client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None)
        else:
            logger.info(f"Using local Qdrant storage at: {LOCAL_QDRANT_PATH}")
            _client = QdrantClient(path=LOCAL_QDRANT_PATH)
    return _client


def collection_name(restaurant_id: str) -> str:
    """Qdrant collection name for a restaurant's menu."""
    return f"menu_{restaurant_id}"


def collection_exists(restaurant_id: str) -> bool:
    """Check if the menu collection exists for a restaurant."""
    client = get_qdrant_client()
    try:
        existing = [c.name for c in client.get_collections().collections]
        return collection_name(restaurant_id) in existing
    except Exception as e:
        logger.error(f"Error checking collections: {e}")
        return False


def create_collection(restaurant_id: str) -> None:
    """Create a new Qdrant collection for a restaurant's menu."""
    client = get_qdrant_client()
    col = collection_name(restaurant_id)
    client.create_collection(
        collection_name=col,
        vectors_config=VectorParams(
            size=get_embedding_dimension(),
            distance=Distance.COSINE,
        ),
    )
    logger.info(f"Created Qdrant collection: {col}")


def delete_collection(restaurant_id: str) -> None:
    """Delete a restaurant's menu collection (used before re-ingestion)."""
    client = get_qdrant_client()
    col = collection_name(restaurant_id)
    if collection_exists(restaurant_id):
        client.delete_collection(col)
        logger.info(f"Deleted Qdrant collection: {col}")


def ingest_menu(restaurant_id: str, menu_items: List[dict], force: bool = False) -> int:
    """
    Embed all menu items and store them in Qdrant.
    Returns the number of items ingested.
    
    Args:
        restaurant_id: Tenant identifier
        menu_items: List of menu item dicts from menu.json
        force: If True, delete existing collection and re-ingest
    """
    if force:
        delete_collection(restaurant_id)

    if not collection_exists(restaurant_id):
        create_collection(restaurant_id)
    else:
        logger.info(f"Collection already exists for {restaurant_id}, skipping ingest. Use force=True to re-ingest.")
        return 0

    available_items = [item for item in menu_items if item.get("available", True)]
    if not available_items:
        logger.warning(f"No available menu items found for {restaurant_id}")
        return 0

    logger.info(f"Embedding {len(available_items)} menu items for {restaurant_id}...")

    texts = [build_menu_item_text(item) for item in available_items]
    vectors = embed_texts(texts)

    points = [
        PointStruct(
            id=idx,
            vector=vector,
            payload={
                "item_id": item.get("id", str(idx)),
                "restaurant_id": restaurant_id,
                "name": item.get("name", ""),
                "category": item.get("category", ""),
                "description": item.get("description", ""),
                "price": item.get("price", 0.0),
                "tags": item.get("tags", []),
                "dietary": item.get("dietary", []),
                "allergens": item.get("allergens", []),
                "popular": item.get("popular", False),
                "available": item.get("available", True),
            },
        )
        for idx, (item, vector) in enumerate(zip(available_items, vectors))
    ]

    client = get_qdrant_client()
    client.upsert(collection_name=collection_name(restaurant_id), points=points)
    logger.info(f"Successfully ingested {len(points)} menu items for {restaurant_id}")
    return len(points)


def search_menu(
    restaurant_id: str,
    query: str,
    top_k: int = 5,
    category_filter: Optional[str] = None,
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
) -> List[dict]:
    """
    Semantic search on the menu using the user's natural language query.
    Returns a list of matching menu items sorted by relevance.
    """
    if not collection_exists(restaurant_id):
        logger.warning(f"No menu collection for {restaurant_id}. Run ingest first.")
        return []

    query_vector = embed_text(query)
    client = get_qdrant_client()

    query_filter = None
    if category_filter:
        query_filter = Filter(
            must=[FieldCondition(key="category", match=MatchValue(value=category_filter))]
        )

    results = client.query_points(
        collection_name=collection_name(restaurant_id),
        query=query_vector,
        limit=top_k,
        query_filter=query_filter,
        search_params=SearchParams(hnsw_ef=128, exact=False),
        with_payload=True,
        score_threshold=0.25,
    ).points

    items = []
    for hit in results:
        payload = hit.payload
        item = {**payload, "score": round(hit.score, 3)}

        # Post-filter by price if requested
        price = payload.get("price", 0)
        if min_price is not None and price < min_price:
            continue
        if max_price is not None and price > max_price:
            continue

        items.append(item)

    return items


def get_items_by_category(restaurant_id: str, category: str) -> List[dict]:
    """Retrieve all items in a specific category."""
    if not collection_exists(restaurant_id):
        return []

    client = get_qdrant_client()
    results, _ = client.scroll(
        collection_name=collection_name(restaurant_id),
        scroll_filter=Filter(
            must=[FieldCondition(key="category", match=MatchValue(value=category))]
        ),
        limit=50,
        with_payload=True,
    )
    return [hit.payload for hit in results]


def get_popular_items(restaurant_id: str, limit: int = 5) -> List[dict]:
    """Retrieve the most popular items."""
    if not collection_exists(restaurant_id):
        return []

    client = get_qdrant_client()
    results, _ = client.scroll(
        collection_name=collection_name(restaurant_id),
        scroll_filter=Filter(
            must=[FieldCondition(key="popular", match=MatchValue(value=True))]
        ),
        limit=limit,
        with_payload=True,
    )
    return [hit.payload for hit in results]
