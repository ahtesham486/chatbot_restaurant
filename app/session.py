"""
Session manager for per-customer conversation state.
Stores conversation history, cart, and order flow state.

Priority:
  1. Redis/Upstash (if REDIS_URL is set) — persistent, survives restarts
  2. In-memory dict — development fallback, resets on restart
"""
import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Any

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "").strip()
REDIS_TOKEN = os.getenv("REDIS_TOKEN", "").strip()
SESSION_TTL_SECONDS = 60 * 60 * 2  # 2 hours of inactivity

# ─── Data models ────────────────────────────────────────────────────────────

@dataclass
class CartItem:
    item_id: str
    name: str
    price: float
    quantity: int = 1

    @property
    def subtotal(self) -> float:
        return round(self.price * self.quantity, 2)


@dataclass
class CustomerSession:
    phone_number: str
    restaurant_id: str
    history: List[dict] = field(default_factory=list)   # {"role": "human"/"ai", "content": "..."}
    cart: List[dict] = field(default_factory=list)       # list of CartItem dicts
    order_state: str = "browsing"                        # browsing | ordering | confirming | ordered
    order_id: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)
    message_count: int = 0
    # Order confirmation flow
    order_flow_step: str = ""       # "" | ask_name | ask_type | ask_address | confirm
    customer_name: str = ""
    customer_address: str = ""
    order_type_selected: str = ""   # dine_in | takeaway | delivery

    @property
    def cart_items(self) -> List[CartItem]:
        return [CartItem(**item) for item in self.cart]

    @property
    def cart_total(self) -> float:
        return round(sum(CartItem(**item).subtotal for item in self.cart), 2)

    @property
    def cart_item_count(self) -> int:
        return sum(item.get("quantity", 1) for item in self.cart)

    def add_to_cart(self, item_id: str, name: str, price: float, quantity: int = 1) -> None:
        for existing in self.cart:
            if existing["item_id"] == item_id:
                existing["quantity"] += quantity
                return
        self.cart.append({"item_id": item_id, "name": name, "price": price, "quantity": quantity})

    def remove_from_cart(self, item_id: str) -> bool:
        original_len = len(self.cart)
        self.cart = [item for item in self.cart if item["item_id"] != item_id]
        return len(self.cart) < original_len

    def clear_cart(self) -> None:
        self.cart = []
        self.order_state = "browsing"
        self.order_id = None

    def get_cart_summary(self, currency: str = "£") -> str:
        if not self.cart:
            return "Your cart is empty 🛒"
        lines = []
        for item in self.cart:
            ci = CartItem(**item)
            lines.append(f"• {ci.name} x{ci.quantity} — {currency}{ci.subtotal:.2f}")
        lines.append(f"\n💰 *Total: {currency}{self.cart_total:.2f}*")
        return "\n".join(lines)

    def add_message(self, role: str, content: str) -> None:
        """Add a message to history. Keep last 20 messages to avoid context overflow."""
        self.history.append({"role": role, "content": content})
        if len(self.history) > 20:
            self.history = self.history[-20:]
        self.last_active = time.time()
        self.message_count += 1

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CustomerSession":
        return cls(**data)


# ─── Storage backends ────────────────────────────────────────────────────────

class InMemorySessionStore:
    """Simple in-memory store. Fast, but sessions lost on restart."""

    def __init__(self):
        self._store: dict[str, dict] = {}
        logger.info("Using in-memory session store (sessions reset on restart)")

    def _key(self, phone: str, restaurant_id: str) -> str:
        return f"{restaurant_id}:{phone}"

    def get(self, phone: str, restaurant_id: str) -> Optional[CustomerSession]:
        data = self._store.get(self._key(phone, restaurant_id))
        if data is None:
            return None
        # Evict stale sessions
        if time.time() - data.get("last_active", 0) > SESSION_TTL_SECONDS:
            del self._store[self._key(phone, restaurant_id)]
            return None
        return CustomerSession.from_dict(data)

    def save(self, session: CustomerSession) -> None:
        self._store[self._key(session.phone_number, session.restaurant_id)] = session.to_dict()

    def delete(self, phone: str, restaurant_id: str) -> None:
        self._store.pop(self._key(phone, restaurant_id), None)


class RedisSessionStore:
    """Redis/Upstash session store. Persistent across restarts."""

    def __init__(self):
        self._client = None
        self._init_client()

    def _init_client(self):
        try:
            if REDIS_TOKEN:
                from upstash_redis import Redis
                self._client = Redis(url=REDIS_URL, token=REDIS_TOKEN)
                logger.info("Using Upstash Redis session store")
            else:
                import redis
                self._client = redis.from_url(REDIS_URL, decode_responses=True)
                logger.info(f"Using Redis session store: {REDIS_URL}")
        except Exception as e:
            logger.error(f"Failed to connect to Redis: {e}. Falling back to in-memory.")
            self._client = None

    def _key(self, phone: str, restaurant_id: str) -> str:
        return f"session:{restaurant_id}:{phone}"

    def get(self, phone: str, restaurant_id: str) -> Optional[CustomerSession]:
        if not self._client:
            return None
        try:
            raw = self._client.get(self._key(phone, restaurant_id))
            if raw is None:
                return None
            data = json.loads(raw) if isinstance(raw, str) else raw
            return CustomerSession.from_dict(data)
        except Exception as e:
            logger.error(f"Redis get error: {e}")
            return None

    def save(self, session: CustomerSession) -> None:
        if not self._client:
            return
        try:
            self._client.setex(
                self._key(session.phone_number, session.restaurant_id),
                SESSION_TTL_SECONDS,
                json.dumps(session.to_dict()),
            )
        except Exception as e:
            logger.error(f"Redis save error: {e}")

    def delete(self, phone: str, restaurant_id: str) -> None:
        if not self._client:
            return
        try:
            self._client.delete(self._key(phone, restaurant_id))
        except Exception as e:
            logger.error(f"Redis delete error: {e}")


# ─── Session Manager (public interface) ──────────────────────────────────────

class SessionManager:
    def __init__(self):
        if REDIS_URL:
            self._store = RedisSessionStore()
            # Fallback to memory if Redis connection failed
            if not self._store._client:
                self._store = InMemorySessionStore()
        else:
            self._store = InMemorySessionStore()

    def get_or_create(self, phone: str, restaurant_id: str) -> tuple[CustomerSession, bool]:
        """
        Get existing session or create new one.
        Returns (session, is_new).
        """
        session = self._store.get(phone, restaurant_id)
        if session is None:
            session = CustomerSession(phone_number=phone, restaurant_id=restaurant_id)
            self._store.save(session)
            return session, True
        return session, False

    def save(self, session: CustomerSession) -> None:
        self._store.save(session)

    def delete(self, phone: str, restaurant_id: str) -> None:
        self._store.delete(phone, restaurant_id)


# Global singleton
session_manager = SessionManager()
