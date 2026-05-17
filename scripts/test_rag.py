"""Quick RAG test script."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from dotenv import load_dotenv; load_dotenv()

from app.config_loader import get_restaurant_config
from app.rag import ingest_menu, search_menu, get_popular_items

cfg = get_restaurant_config("restaurant_001")
print(f"Ingesting {len(cfg.all_menu_items)} menu items...")
count = ingest_menu("restaurant_001", cfg.all_menu_items, force=True)
print(f"Ingested: {count} items\n")

print("--- Search: 'spicy chicken' ---")
for r in search_menu("restaurant_001", "spicy chicken"):
    print(f"  {r['name']} ({r['category']}) £{r['price']} | score: {r['score']}")

print("\n--- Search: 'vegan options' ---")
for r in search_menu("restaurant_001", "vegan options", max_price=16):
    print(f"  {r['name']} £{r['price']}")

print("\n--- Popular items ---")
for r in get_popular_items("restaurant_001", limit=4):
    print(f"  {r['name']} £{r['price']}")

print("\nRAG test complete!")
