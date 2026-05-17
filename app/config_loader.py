"""
Restaurant config loader — reads per-tenant JSON config files.
Supports hot-reload so updating config.json takes effect without restart.
"""
import json
import logging
from pathlib import Path
from typing import Optional
from functools import lru_cache

logger = logging.getLogger(__name__)

CONFIG_DIR = Path("config")


class RestaurantConfig:
    """Holds all config for a single restaurant tenant."""

    def __init__(self, restaurant_id: str):
        self.restaurant_id = restaurant_id
        self._base_path = CONFIG_DIR / restaurant_id
        self.config: dict = {}
        self.menu: dict = {}
        self.prompts: dict = {}
        self.load()

    def load(self) -> None:
        """Load all config files from disk."""
        try:
            self.config = json.loads((self._base_path / "config.json").read_text(encoding="utf-8"))
            self.menu = json.loads((self._base_path / "menu.json").read_text(encoding="utf-8"))
            self.prompts = json.loads((self._base_path / "prompts.json").read_text(encoding="utf-8"))
            logger.info(f"Loaded config for restaurant: {self.config.get('name', self.restaurant_id)}")
        except FileNotFoundError as e:
            raise ValueError(f"Config files missing for restaurant '{self.restaurant_id}': {e}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in config for '{self.restaurant_id}': {e}")

    def reload(self) -> None:
        """Hot-reload config from disk."""
        self.load()

    @property
    def name(self) -> str:
        return self.config.get("name", "The Restaurant")

    @property
    def currency(self) -> str:
        return self.config.get("currency", "£")

    @property
    def address_str(self) -> str:
        addr = self.config.get("address", {})
        return f"{addr.get('street', '')}, {addr.get('city', '')}, {addr.get('postcode', '')}"

    @property
    def all_menu_items(self) -> list:
        return self.menu.get("items", [])

    @property
    def menu_categories(self) -> list:
        return self.menu.get("categories", [])

    def get_system_prompt(self, extra_context: dict = None) -> str:
        template = self.prompts.get("system_prompt", "You are a helpful restaurant assistant.")
        ctx = {
            "restaurant_name": self.name,
            "restaurant_tagline": self.config.get("tagline", ""),
            "restaurant_address": self.address_str,
            "currency": self.currency,
            "cart_summary": "Empty",
            "order_state": "browsing",
            "current_datetime": "",
            "todays_hours": "",
        }
        if extra_context:
            ctx.update(extra_context)
        try:
            return template.format(**ctx)
        except KeyError:
            return template

    def get_hours_today(self) -> Optional[str]:
        import datetime
        day_name = datetime.datetime.now().strftime("%A").lower()
        hours = self.config.get("hours", {}).get(day_name)
        if not hours:
            return "Closed today"
        note = f" ({hours['note']})" if hours.get("note") else ""
        return f"{hours['open']} – {hours['close']}{note}"

    def get_all_hours_str(self) -> str:
        hours_dict = self.config.get("hours", {})
        lines = []
        days_order = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
        for day in days_order:
            h = hours_dict.get(day, {})
            if h:
                note = f" ({h['note']})" if h.get("note") else ""
                lines.append(f"{day.capitalize()}: {h['open']} – {h['close']}{note}")
        return "\n".join(lines)


# Registry of loaded restaurant configs (one per tenant)
_registry: dict[str, RestaurantConfig] = {}


def get_restaurant_config(restaurant_id: str) -> RestaurantConfig:
    """Get a cached restaurant config, loading it on first access."""
    if restaurant_id not in _registry:
        _registry[restaurant_id] = RestaurantConfig(restaurant_id)
    return _registry[restaurant_id]


def reload_restaurant_config(restaurant_id: str) -> RestaurantConfig:
    """Force-reload config from disk (use after menu updates)."""
    cfg = RestaurantConfig(restaurant_id)
    _registry[restaurant_id] = cfg
    return cfg


def list_available_restaurants() -> list[str]:
    """Return all restaurant IDs that have config directories."""
    if not CONFIG_DIR.exists():
        return []
    return [d.name for d in CONFIG_DIR.iterdir() if d.is_dir()]
