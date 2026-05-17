"""
WAHA (WhatsApp HTTP API) client — Docker-based, 100% FREE.

Run WAHA with Docker (one command):
    docker run -it -p 3000:3000 devlikeapro/waha

Then open http://localhost:3000/dashboard → scan QR → bot is live.
WAHA docs: https://waha.devlike.pro/docs/

Performance notes:
- Persistent httpx.AsyncClient reuses TCP connections (no per-request overhead)
- Typing indicator sent before LLM call for human-like feel
- All network calls are async/non-blocking
"""
import logging
import os
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

WAHA_URL = os.getenv("WAHA_URL", "http://localhost:3000").rstrip("/")
WAHA_SESSION = os.getenv("WAHA_SESSION", "default")
WAHA_API_KEY = os.getenv("WAHA_API_KEY", "")  # Optional — set only if WAHA auth is enabled

_HEADERS: dict = {"Content-Type": "application/json"}
if WAHA_API_KEY:
    _HEADERS["X-Api-Key"] = WAHA_API_KEY

# Singleton persistent client — reuses TCP connections for speed
_http_client: Optional[httpx.AsyncClient] = None


def _get_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            base_url=WAHA_URL,
            headers=_HEADERS,
            timeout=httpx.Timeout(connect=3.0, read=8.0, write=5.0, pool=3.0),
        )
    return _http_client


# ─── Send messages ────────────────────────────────────────────────────────────

async def send_text_message(to: str, text: str) -> dict:
    """Send a plain text message to a WhatsApp number."""
    payload = {
        "chatId": _to_chat_id(to),
        "text": text,
        "session": WAHA_SESSION,
    }
    return await _post("/api/sendText", payload)


async def send_typing_indicator(to: str) -> None:
    """Start 'typing...' indicator so the bot feels human."""
    try:
        client = _get_client()
        await client.post("/api/startTyping", json={
            "chatId": _to_chat_id(to),
            "session": WAHA_SESSION,
        })
    except Exception:
        pass  # Non-critical — don't break the flow


async def stop_typing_indicator(to: str) -> None:
    """Stop the typing indicator before sending the reply."""
    try:
        client = _get_client()
        await client.post("/api/stopTyping", json={
            "chatId": _to_chat_id(to),
            "session": WAHA_SESSION,
        })
    except Exception:
        pass


async def mark_as_read(message_id: str, chat_id: str = "") -> None:
    """Mark a message as read (shows double blue tick)."""
    try:
        client = _get_client()
        await client.post("/api/sendSeen", json={
            "session": WAHA_SESSION,
            "chatId": chat_id or message_id,
            "messageId": message_id,
            "participant": None,
        })
    except Exception as e:
        logger.debug(f"mark_as_read failed (non-critical): {e}")


async def send_interactive_buttons(to: str, body: str, buttons: list[dict]) -> dict:
    """
    Send a message with quick-reply buttons (WEBJS engine).
    buttons: [{"body": "Button Label"}, ...]  — max 3 buttons
    """
    payload = {
        "chatId": _to_chat_id(to),
        "session": WAHA_SESSION,
        "body": body,
        "buttons": [{"body": b.get("title", b.get("body", ""))} for b in buttons[:3]],
        "footer": "",
    }
    return await _post("/api/sendButtons", payload)


# ─── Parse incoming webhook ───────────────────────────────────────────────────

def parse_incoming_message(payload: dict) -> Optional[dict]:
    """
    Parse a WAHA webhook POST body and extract the message.

    WAHA sends events like:
        {
            "event": "message",
            "session": "default",
            "payload": {
                "id": "...",
                "from": "923001234567@c.us",
                "fromMe": false,
                "body": "Hello!",
                "timestamp": 1234567890
            }
        }

    Returns dict with: from, chat_id, message_id, text, type, timestamp
    Returns None for non-message events or outgoing messages.
    """
    try:
        event = payload.get("event", "")

        if event != "message":
            return None

        msg = payload.get("payload", {})

        if msg.get("fromMe", True):
            return None

        from_jid = msg.get("from", "")          # e.g. "923001234567@c.us"
        message_id = msg.get("id", "")
        body = msg.get("body", "").strip()

        if not body or not from_jid:
            return None

        # chatId from WAHA payload is the most reliable field for sending replies.
        # Falls back to 'from' if not present.
        chat_id = msg.get("chatId") or from_jid

        # Strip domain suffix for session key / display / logging
        phone = from_jid.split("@")[0]

        logger.debug(f"Incoming msg — from={from_jid} chatId={chat_id} body={body[:40]}")

        return {
            "from": phone,            # clean number for session key & logs
            "chat_id": chat_id,       # exact JID to reply to (may be @c.us or @lid)
            "message_id": message_id,
            "text": body,
            "type": msg.get("type", "chat"),
            "timestamp": msg.get("timestamp", ""),
        }

    except (KeyError, IndexError, TypeError) as e:
        logger.error(f"Failed to parse WAHA payload: {e}")
        return None


def verify_webhook(mode: str, token: str, challenge: str) -> Optional[str]:
    """WAHA does not need Meta-style handshake — always returns challenge."""
    return challenge


def is_configured() -> bool:
    """Check if WAHA URL is set (Docker container is expected to be running)."""
    return bool(WAHA_URL)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _to_chat_id(phone: str) -> str:
    """Normalise a phone number to WAHA chat ID format (e.g. '923001234567@c.us')."""
    phone = phone.strip().lstrip("+").replace("-", "").replace(" ", "")
    if "@" not in phone:
        phone = f"{phone}@c.us"
    return phone


async def _post(endpoint: str, payload: dict) -> dict:
    """POST to WAHA API with error handling."""
    try:
        client = _get_client()
        response = await client.post(endpoint, json=payload)
        response.raise_for_status()
        return response.json() if response.content else {}
    except httpx.HTTPStatusError as e:
        logger.error(f"WAHA API error {e.response.status_code}: {e.response.text}")
        raise
    except httpx.RequestError as e:
        logger.error(f"WAHA API request error: {e}")
        raise
