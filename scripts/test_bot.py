"""
Local test script — simulate a WhatsApp conversation in the terminal.
No WhatsApp account needed. Tests the full agent pipeline.

Usage:
    python scripts/test_bot.py
    python scripts/test_bot.py --restaurant restaurant_001
"""
import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.WARNING)

TEST_PHONE = "447700900000"  # Fake UK number for testing


async def chat():
    parser = argparse.ArgumentParser(description="Test the bot locally in terminal")
    parser.add_argument("--restaurant", default=os.getenv("DEFAULT_RESTAURANT_ID", "restaurant_001"))
    args = parser.parse_args()

    restaurant_id = args.restaurant

    from app.config_loader import get_restaurant_config
    from app.rag import collection_exists, ingest_menu
    from app.session import session_manager
    from app.agent import run_agent
    from app.database import init_sqlite_db

    init_sqlite_db()

    cfg = get_restaurant_config(restaurant_id)
    print(f"\n{'='*60}")
    print(f"  Testing: {cfg.name}")
    print(f"  Type 'quit' to exit, 'reset' to clear session")
    print(f"{'='*60}\n")

    if not collection_exists(restaurant_id):
        print("⏳ Indexing menu (first run)...")
        ingest_menu(restaurant_id, cfg.all_menu_items)
        print("✅ Menu indexed!\n")

    session, _ = session_manager.get_or_create(TEST_PHONE, restaurant_id)

    # Show welcome
    welcome = cfg.prompts.get("welcome_message", "").format(restaurant_name=cfg.name)
    if welcome:
        print(f"🤖 Bot: {welcome}\n")
        session.add_message("ai", welcome)

    while True:
        try:
            user_input = input("👤 You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        if user_input.lower() == "reset":
            session_manager.delete(TEST_PHONE, restaurant_id)
            session, _ = session_manager.get_or_create(TEST_PHONE, restaurant_id)
            print("🔄 Session reset!\n")
            continue

        if user_input.lower() == "cart":
            print(f"🛒 Cart: {session.get_cart_summary(cfg.currency)}\n")
            continue

        session.add_message("human", user_input)

        print("🤖 Bot: ", end="", flush=True)
        try:
            response = await run_agent(user_input, session, cfg)
            print(response)
            session.add_message("ai", response)
            session_manager.save(session)
        except Exception as e:
            print(f"[ERROR: {e}]")

        print()


if __name__ == "__main__":
    asyncio.run(chat())
