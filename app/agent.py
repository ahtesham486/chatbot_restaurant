"""
Restaurant chatbot agent — context-injection approach.

Instead of LLM tool-calling (which causes Groq 400 errors), we:
  1. Detect user intent from keywords
  2. Pre-fetch relevant data (Qdrant search / config lookup) ourselves
  3. Inject results into the prompt as plain context
  4. Call LLM once for a natural, human-like reply

This completely avoids tool-calling format issues with any LLM.
"""
import logging
import os
import re
from datetime import datetime

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from app.session import CustomerSession
from app.config_loader import RestaurantConfig

logger = logging.getLogger(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

GROQ_MODEL = "llama-3.3-70b-versatile"
GEMINI_MODEL = "gemini-2.0-flash"


# ─── LLM factories ───────────────────────────────────────────────────────────

def _get_groq_llm():
    if not GROQ_API_KEY or GROQ_API_KEY == "YOUR_GROQ_API_KEY_HERE":
        raise ValueError("GROQ_API_KEY not set")
    from langchain_groq import ChatGroq
    return ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.65,
        max_tokens=400,
    )


def _get_gemini_llm():
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY not set")
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=0.65,
            max_output_tokens=400,
        )
    except ImportError:
        raise ValueError("pip install langchain-google-genai")


# ─── Intent detection ────────────────────────────────────────────────────────

_HOURS_WORDS = {"open", "close", "hour", "time", "today", "when", "closing", "opening", "shut"}
_MENU_WORDS  = {"menu", "food", "eat", "suggest", "recommend", "dish", "meal", "hungry",
                "starter", "burger", "main", "dessert", "drink", "vegetarian", "vegan",
                "gluten", "spicy", "under", "cheap", "affordable", "price", "best", "popular"}
_CART_WORDS  = {"cart", "basket", "my order", "what i ordered", "total"}
_ORDER_WORDS = {"order", "want", "add", "i'll have", "i'd like", "give me", "can i get", "confirm", "place"}


def _detect_intent(text: str) -> set:
    words = set(re.findall(r"\b\w+\b", text.lower()))
    intents = set()
    if words & _HOURS_WORDS:
        intents.add("hours")
    if words & _MENU_WORDS:
        intents.add("menu")
    if words & _CART_WORDS:
        intents.add("cart")
    if words & _ORDER_WORDS:
        intents.add("order")
    return intents


# ─── Context fetcher ─────────────────────────────────────────────────────────

def _fetch_context(
    user_message: str,
    intents: set,
    session: CustomerSession,
    restaurant_config: RestaurantConfig,
) -> str:
    """Pre-fetch relevant data and return it as a plain-text context block."""
    parts = []

    # Hours context
    if "hours" in intents:
        today_name = datetime.now().strftime("%A").lower()
        hours_cfg  = restaurant_config.config.get("hours", {})
        today      = hours_cfg.get(today_name, {})
        if today and today.get("open"):
            note = f" ({today['note']})" if today.get("note") else ""
            parts.append(
                f"TODAY'S HOURS ({today_name.capitalize()}): "
                f"{today['open']} – {today['close']}{note}. "
                f"Restaurant IS OPEN today."
            )
        else:
            parts.append(f"TODAY'S HOURS: Closed today ({today_name.capitalize()}).")

    # Menu / food context — run Qdrant semantic search
    if "menu" in intents or "order" in intents:
        try:
            from app import rag
            results = rag.search_menu(
                restaurant_config.restaurant_id,
                user_message,
                top_k=6,
            )
            if results:
                currency = restaurant_config.currency
                lines = ["RELEVANT MENU ITEMS (from database):"]
                for item in results:
                    price = item.get("price", 0)
                    dietary = ""
                    if item.get("dietary"):
                        dietary = f" [{', '.join(item['dietary'])}]"
                    lines.append(
                        f"- {item['name']} ({item['category']}) "
                        f"— {currency}{price:.2f}{dietary}: {item.get('description','')[:80]}"
                    )
                parts.append("\n".join(lines))
        except Exception as e:
            logger.warning(f"Menu search failed: {e}")

    # Cart context
    if "cart" in intents or "order" in intents:
        cart = session.get_cart_summary(restaurant_config.currency)
        if "empty" not in cart.lower():
            parts.append(f"CUSTOMER'S CURRENT CART:\n{cart}")

    return "\n\n".join(parts) if parts else ""


# ─── Prompt builder ───────────────────────────────────────────────────────────

_CORE_SYSTEM = """You are a WhatsApp assistant for {restaurant_name}. Talk like a friendly human — short, warm messages. This is WhatsApp, not a website.

Today: {current_datetime} | Open today: {todays_hours} | Currency: {currency}

STRICT RULES:
1. HOURS question → answer YES or NO first, then today's time only. Never dump the full weekly schedule.
   Good: "Yes, we're open today until 22:00 🕙"
   Bad: listing all 7 days

2. FOOD/MENU question → use the MENU ITEMS provided in context. List matching items with prices naturally.
   Good: "Sure! Here are starters under £5: ..."
   Bad: "We serve burgers, mains, starters..." (generic, useless)

3. ORDER → guide step by step: confirm item + price → add to cart → confirm order.

4. Keep reply under 120 words. 1-2 emojis max. Be conversational, not robotic.

5. ONLY use prices/dishes from the context provided. Never invent items.

6. FIRST MESSAGE from a new customer: greet them briefly (1 line max) then directly answer their question in the SAME message. Never send a separate list of "I can help you with..." — just answer what they asked."""


def _build_messages(
    user_message: str,
    session: CustomerSession,
    restaurant_config: RestaurantConfig,
    context: str,
) -> list:
    now = datetime.now().strftime("%A %d %B %Y, %H:%M")
    today_hours = restaurant_config.get_hours_today()
    currency = restaurant_config.currency

    system_text = _CORE_SYSTEM.format(
        restaurant_name=restaurant_config.name,
        current_datetime=now,
        todays_hours=today_hours,
        currency=currency,
    )

    if context:
        system_text += f"\n\n== FETCHED CONTEXT (use this to answer) ==\n{context}"

    msgs = [SystemMessage(content=system_text)]

    for m in session.history[-6:]:
        role, content = m.get("role", ""), m.get("content", "")
        if role == "human":
            msgs.append(HumanMessage(content=content))
        elif role == "ai":
            msgs.append(AIMessage(content=content))

    msgs.append(HumanMessage(content=user_message))
    return msgs


# ─── Main entry point ────────────────────────────────────────────────────────

async def run_agent(
    user_message: str,
    session: CustomerSession,
    restaurant_config: RestaurantConfig,
) -> str:
    """Process one conversation turn and return a human-like reply."""

    # 1. Detect what the user is asking about
    intents = _detect_intent(user_message)
    logger.debug(f"Intents detected: {intents}")

    # 2. Pre-fetch relevant context (no LLM tool calls needed)
    context = _fetch_context(user_message, intents, session, restaurant_config)
    logger.debug(f"Context fetched ({len(context)} chars)")

    # 3. Build messages with context already injected
    messages = _build_messages(user_message, session, restaurant_config, context)

    # 4. Call Groq (no tools — just text generation)
    try:
        llm = _get_groq_llm()
        response = await llm.ainvoke(messages)
        result = response.content.strip() if isinstance(response.content, str) else str(response.content)
        if result:
            return result
    except Exception as e:
        logger.warning(f"Groq failed: {e}")

    # 5. Gemini fallback
    try:
        llm = _get_gemini_llm()
        response = await llm.ainvoke(messages)
        result = response.content.strip() if isinstance(response.content, str) else str(response.content)
        if result:
            return result
    except Exception as e:
        logger.error(f"Gemini also failed: {e}")

    # 6. Absolute last resort
    return _rule_based_fallback(user_message, session, restaurant_config)


# ─── Emergency fallback ───────────────────────────────────────────────────────

def _rule_based_fallback(
    user_message: str,
    session: CustomerSession,
    restaurant_config: RestaurantConfig,
) -> str:
    msg = user_message.lower()
    cfg = restaurant_config

    if any(w in msg for w in ["open", "hour", "time", "today", "close"]):
        today_name = datetime.now().strftime("%A")
        hours = cfg.get_hours_today()
        return f"Yes, we're open today ({today_name}): {hours} 🕐"

    if any(w in msg for w in ["hi", "hello", "hey"]):
        return f"Hey! Welcome to {cfg.name} 👋 Ask me about our menu or to place an order!"

    if "cart" in msg:
        return session.get_cart_summary(cfg.currency)

    return "I'm here to help! Ask about our menu, hours, or place an order 😊"
