"""
FastAPI webhook routes for WAHA (WhatsApp HTTP API).

WAHA POSTs events to /webhook whenever a message arrives.
No GET verification needed (unlike Meta Cloud API).

Flow:
    WAHA Docker → POST /webhook → 200 returned immediately
                               → message processed in background
                               → reply sent via WAHA REST API
"""
import asyncio
import logging
import os

from fastapi import APIRouter, Request, Response, BackgroundTasks, HTTPException
from fastapi.responses import JSONResponse

from app import whatsapp, agent
from app.config_loader import get_restaurant_config, reload_restaurant_config
from app.session import session_manager

logger = logging.getLogger(__name__)
router = APIRouter()

DEFAULT_RESTAURANT_ID = os.getenv("DEFAULT_RESTAURANT_ID", "restaurant_001")

# Words that trigger the order confirmation flow
_CONFIRM_TRIGGERS = {
    "confirm", "yes", "yeah", "yep", "ok", "okay", "sure",
    "place order", "place my order", "order now", "checkout",
    "done", "proceed", "finalize", "finalise", "i'm ready", "ready",
}

# Dedup cache — prevents double-processing if WAHA retries
_processed_messages: set[str] = set()
_MAX_PROCESSED_CACHE = 1000


def _is_duplicate(message_id: str) -> bool:
    if message_id in _processed_messages:
        return True
    _processed_messages.add(message_id)
    if len(_processed_messages) > _MAX_PROCESSED_CACHE:
        _processed_messages.discard(next(iter(_processed_messages)))
    return False


# ─── Webhook endpoint (POST) ──────────────────────────────────────────────────

@router.post("/webhook")
async def receive_message(request: Request, background_tasks: BackgroundTasks):
    """
    Receive incoming events from WAHA Docker container.
    Returns 200 immediately — processing happens in background.
    """
    try:
        payload = await request.json()
    except Exception as e:
        logger.error(f"[WEBHOOK] Failed to parse JSON: {e}")
        return Response(status_code=200)

    event = payload.get("event", "")
    logger.debug(f"[WEBHOOK] Event received: {event}")

    msg = whatsapp.parse_incoming_message(payload)
    if not msg:
        # Status updates, ack events, outgoing messages — ignore silently
        return Response(status_code=200)

    logger.info(f"[WEBHOOK] Message from {msg['from']}: {msg['text'][:80]}")

    if _is_duplicate(msg["message_id"]):
        logger.warning(f"[WEBHOOK] Duplicate message ignored: {msg['message_id']}")
        return Response(status_code=200)

    background_tasks.add_task(process_message, msg)
    return Response(status_code=200)


# ─── Simple webhook info endpoint (GET) ───────────────────────────────────────

@router.get("/webhook")
async def webhook_info():
    """
    Informational endpoint — confirms the webhook is reachable.
    Configure WAHA to POST events to: http://YOUR_SERVER:8000/webhook
    """
    return {
        "status": "ok",
        "info": "WAHA webhook active. Configure WAHA to POST events here.",
        "waha_url": os.getenv("WAHA_URL", "http://localhost:3000"),
        "session": os.getenv("WAHA_SESSION", "default"),
    }


# ─── Message processor (background task) ──────────────────────────────────────

async def process_message(msg: dict) -> None:
    """
    Background task: mark as read → start typing → run agent → send reply.
    Everything async so no blocking.
    """
    phone = msg["from"]
    chat_id = msg.get("chat_id", phone)
    text = msg["text"]
    message_id = msg["message_id"]

    logger.info(f"[BOT] Processing from {phone}: {text[:60]}...")

    try:
        # Mark as read + start typing in parallel (feels instant to user)
        await asyncio.gather(
            whatsapp.mark_as_read(message_id, chat_id),
            whatsapp.send_typing_indicator(chat_id),
            return_exceptions=True,
        )

        restaurant_id = _get_restaurant_for_phone(phone)
        restaurant_config = get_restaurant_config(restaurant_id)
        session, is_new = session_manager.get_or_create(phone, restaurant_id)

        session.add_message("human", text)

        # ── Order confirmation flow (multi-step) ──────────────────────────
        # If already mid-flow, handle it
        if session.order_flow_step:
            response = await _handle_order_flow(text, session, restaurant_config)
            session.add_message("ai", response)
            session_manager.save(session)
            await whatsapp.stop_typing_indicator(chat_id)
            await whatsapp.send_text_message(chat_id, response)
            logger.info(f"[ORDER FLOW] {session.order_flow_step} → sent to {phone}")
            return

        # If cart has items and user says confirm/yes → start the flow
        text_lower = text.lower().strip()
        if session.cart and any(t in text_lower for t in _CONFIRM_TRIGGERS):
            session.order_flow_step = "ask_name"
            session_manager.save(session)
            response = f"Great! Let me confirm your order 😊\n\nFirst, what's your name?"
            session.add_message("ai", response)
            session_manager.save(session)
            await whatsapp.stop_typing_indicator(chat_id)
            await whatsapp.send_text_message(chat_id, response)
            logger.info(f"[ORDER FLOW] Started for {phone}")
            return

        # ── Normal AI agent ───────────────────────────────────────────────
        response = await agent.run_agent(text, session, restaurant_config)

        session.add_message("ai", response)
        session_manager.save(session)

        # Stop typing then send reply
        await whatsapp.stop_typing_indicator(chat_id)
        await whatsapp.send_text_message(chat_id, response)

        logger.info(f"[BOT] Reply sent to {phone} ({len(response)} chars)")

    except Exception as e:
        logger.error(f"[BOT] Error for {phone}: {e}", exc_info=True)
        try:
            await whatsapp.stop_typing_indicator(chat_id)
            await whatsapp.send_text_message(
                chat_id,
                "Sorry, something went wrong on our end. Please try again in a moment! 🙏"
            )
        except Exception:
            pass


async def _handle_order_flow(text: str, session, restaurant_config) -> str:
    """
    Multi-step order confirmation flow.
    Steps: ask_name → ask_type → ask_address (if needed) → confirm → place
    """
    step = session.order_flow_step
    t = text.strip()
    t_lower = t.lower()
    cfg = restaurant_config
    currency = cfg.currency
    ordering = cfg.config.get("ordering", {})

    # ── Step 1: Get customer name ──────────────────────────────────────────
    if step == "ask_name":
        session.customer_name = t
        session.order_flow_step = "ask_type"
        session_manager.save(session)
        return (
            f"Nice to meet you, *{t}*! 👋\n\n"
            f"How would you like your order?\n\n"
            f"🪑  *Dine-in* — eat here\n"
            f"📦  *Takeaway* — collect yourself\n"
            f"🚚  *Delivery* — to your address"
        )

    # ── Step 2: Get order type ─────────────────────────────────────────────
    if step == "ask_type":
        if any(w in t_lower for w in ["1", "dine", "sit", "table", "in", "here"]):
            session.order_type_selected = "dine_in"
            session.order_flow_step = "confirm"
        elif any(w in t_lower for w in ["2", "take", "pickup", "pick up", "collect"]):
            session.order_type_selected = "takeaway"
            session.order_flow_step = "ask_address"
        elif any(w in t_lower for w in ["3", "deliver", "delivery", "home", "address"]):
            if ordering.get("delivery", False):
                session.order_type_selected = "delivery"
                session.order_flow_step = "ask_address"
            else:
                delivery_note = ordering.get("delivery_note", "Sorry, we don't offer direct delivery.")
                return f"😔 {delivery_note}\n\nPlease choose:\n1️⃣ Dine-in\n2️⃣ Takeaway"
        else:
            return "Please reply with *Dine-in*, *Takeaway* or *Delivery*."

        session_manager.save(session)

        if session.order_flow_step == "ask_address":
            order_type_label = "takeaway" if session.order_type_selected == "takeaway" else "delivery"
            return f"Please share your *address* or contact number for {order_type_label} 📍"

        # Dine-in → skip address, go straight to confirm
        return _order_summary_message(session, currency)

    # ── Step 3: Get address (takeaway / delivery) ──────────────────────────
    if step == "ask_address":
        session.customer_address = t
        session.order_flow_step = "confirm"
        session_manager.save(session)
        return _order_summary_message(session, currency)

    # ── Step 4: Final confirmation ─────────────────────────────────────────
    if step == "confirm":
        if any(w in t_lower for w in ["yes", "yeah", "yep", "confirm", "ok", "okay", "sure", "go", "place"]):
            return await _place_final_order(session, restaurant_config)
        elif any(w in t_lower for w in ["no", "cancel", "stop", "nope"]):
            session.order_flow_step = ""
            session_manager.save(session)
            return "No problem! Order cancelled 👍 Your cart is still saved. Type *cart* to view it."
        else:
            return _order_summary_message(session, currency) + "\n\nReply *yes* to confirm or *no* to cancel."

    return "Something went wrong. Type *cart* to view your order."


def _order_summary_message(session, currency: str) -> str:
    """Build the order summary message for final confirmation."""
    type_emoji = {"dine_in": "🪑", "takeaway": "📦", "delivery": "🚚"}
    type_label = {"dine_in": "Dine-in", "takeaway": "Takeaway", "delivery": "Delivery"}

    ot = session.order_type_selected
    address_line = f"\n📍 Address: {session.customer_address}" if session.customer_address else ""

    return (
        f"*Order Summary for {session.customer_name}* {type_emoji.get(ot, '')}\n"
        f"Type: {type_label.get(ot, ot)}{address_line}\n\n"
        f"{session.get_cart_summary(currency)}\n\n"
        f"Reply *yes* to place your order or *no* to cancel."
    )


async def _place_final_order(session, restaurant_config) -> str:
    """Place the order in the database and return confirmation message."""
    from app import database

    order_type = session.order_type_selected or "dine_in"
    notes_parts = []
    if session.customer_name:
        notes_parts.append(f"Customer: {session.customer_name}")
    if session.customer_address:
        notes_parts.append(f"Address: {session.customer_address}")

    try:
        order = database.create_order(
            restaurant_id=restaurant_config.restaurant_id,
            phone_number=session.phone_number,
            items=session.cart,
            total=session.cart_total,
            order_type=order_type,
            notes=" | ".join(notes_parts),
        )
        order_id = order["order_id"]
    except Exception as e:
        logger.error(f"Failed to place order: {e}")
        return "❌ Sorry, there was an issue placing your order. Please try again or call us directly."

    ordering = restaurant_config.config.get("ordering", {})
    wait_times = {
        "dine_in":  ordering.get("estimated_wait_dine_in",  "15-20 mins"),
        "takeaway": ordering.get("estimated_wait_takeaway", "20-30 mins"),
        "delivery": "35-50 mins",
    }
    wait = wait_times.get(order_type, "20-30 mins")

    type_emoji = {"dine_in": "🪑", "takeaway": "📦", "delivery": "🚚"}
    type_label = {"dine_in": "Dine-in", "takeaway": "Takeaway", "delivery": "Delivery"}

    cart_summary = session.get_cart_summary(restaurant_config.currency)

    # Reset session
    session.order_id = order_id
    session.order_state = "ordered"
    session.order_flow_step = ""
    session.customer_name = ""
    session.customer_address = ""
    session.order_type_selected = ""
    session.clear_cart()
    session_manager.save(session)

    return (
        f"✅ *Order Confirmed!*\n\n"
        f"📋 Order ID: *#{order_id}*\n"
        f"{type_emoji.get(order_type, '')} {type_label.get(order_type, order_type)}\n\n"
        f"{cart_summary}\n\n"
        f"⏱️ Your order will be *{wait}*\n\n"
        f"Thank you for choosing *{restaurant_config.name}*! 🍴\n"
        f"We'll see you soon 😊"
    )


def _get_restaurant_for_phone(phone: str) -> str:
    """
    Map customer phone to restaurant_id.
    Single restaurant: always returns DEFAULT_RESTAURANT_ID.
    Multi-tenant: extend with a DB lookup here.
    """
    return DEFAULT_RESTAURANT_ID


# ─── Admin endpoints ──────────────────────────────────────────────────────────

@router.post("/admin/reload-config/{restaurant_id}")
async def reload_config(restaurant_id: str, request: Request):
    """Hot-reload restaurant config without restarting the server."""
    admin_token = request.headers.get("X-Admin-Token", "")
    if admin_token != os.getenv("ADMIN_TOKEN", "changeme"):
        raise HTTPException(status_code=401, detail="Invalid admin token")
    try:
        cfg = reload_restaurant_config(restaurant_id)
        return {"status": "ok", "restaurant": cfg.name, "menu_items": len(cfg.all_menu_items)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/admin/reingest-menu/{restaurant_id}")
async def reingest_menu(restaurant_id: str, request: Request, background_tasks: BackgroundTasks):
    """Re-embed and re-ingest menu into Qdrant after updating menu.json."""
    admin_token = request.headers.get("X-Admin-Token", "")
    if admin_token != os.getenv("ADMIN_TOKEN", "changeme"):
        raise HTTPException(status_code=401, detail="Invalid admin token")
    background_tasks.add_task(_run_ingest, restaurant_id)
    return {"status": "ingestion_started", "restaurant_id": restaurant_id}


async def _run_ingest(restaurant_id: str):
    from app import rag as rag_module
    cfg = reload_restaurant_config(restaurant_id)
    count = rag_module.ingest_menu(restaurant_id, cfg.all_menu_items, force=True)
    logger.info(f"Menu re-ingested for {restaurant_id}: {count} items")


@router.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "waha_url": os.getenv("WAHA_URL", "http://localhost:3000"),
        "waha_session": os.getenv("WAHA_SESSION", "default"),
        "default_restaurant": DEFAULT_RESTAURANT_ID,
    }
