"""
Menu ingestion script — embed all menu items into Qdrant.
Run this once per restaurant, or again after updating the menu.

Usage:
    python scripts/ingest_menu.py
    python scripts/ingest_menu.py --restaurant restaurant_002 --force
"""
import argparse
import logging
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Ingest restaurant menu into Qdrant vector DB")
    parser.add_argument(
        "--restaurant",
        default=os.getenv("DEFAULT_RESTAURANT_ID", "restaurant_001"),
        help="Restaurant ID to ingest (default: restaurant_001)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-ingest even if collection exists (deletes old data)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available restaurants",
    )
    args = parser.parse_args()

    from app.config_loader import get_restaurant_config, list_available_restaurants
    from app.rag import ingest_menu, collection_exists

    if args.list:
        restaurants = list_available_restaurants()
        print(f"\nAvailable restaurants:")
        for r in restaurants:
            status = "indexed ✓" if collection_exists(r) else "not indexed"
            print(f"  {r} — {status}")
        return

    restaurant_id = args.restaurant

    print(f"\n{'='*55}")
    print(f"  Menu Ingestion for: {restaurant_id}")
    print(f"{'='*55}")

    # Load config
    try:
        cfg = get_restaurant_config(restaurant_id)
        print(f"Restaurant: {cfg.name}")
        print(f"Menu items: {len(cfg.all_menu_items)}")
    except ValueError as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)

    # Check if already exists
    if collection_exists(restaurant_id) and not args.force:
        print(f"\n⚠️  Menu already indexed for '{restaurant_id}'.")
        print("   Use --force to re-ingest and overwrite.")
        sys.exit(0)

    # Run ingestion
    print("\n⏳ Embedding menu items (first run downloads model ~90MB)...")
    try:
        count = ingest_menu(restaurant_id, cfg.all_menu_items, force=args.force)
        print(f"\n✅ Success! {count} menu items embedded and indexed.")
        print(f"   Restaurant '{cfg.name}' is ready for semantic search.")
    except Exception as e:
        print(f"\n❌ Ingestion failed: {e}")
        logger.exception("Ingestion error")
        sys.exit(1)

    print(f"\n{'='*55}")
    print("  You can now start the server: python main.py")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
