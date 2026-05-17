"""
LangChain tools available to the restaurant chatbot agent.
Each tool is a function the LLM can call to take actions or retrieve real data.

Tools:
  - search_menu          : Semantic search on menu items
  - get_menu_categories  : List all menu categories
  - get_popular_items    : Get the restaurant's popular dishes
  - get_restaurant_info  : Opening hours, address, seating info
  - view_cart            : Show current cart contents
  - add_to_cart          : Add a menu item to the cart
  - remove_from_cart     : Remove an item from the cart
  - clear_cart           : Empty the cart
  - place_order          : Finalise and confirm the order
  - get_order_status     : Check status of a past order
"""
import logging
from typing import Optional
from langchain_core.tools import tool

from app import rag, database
from app.session import CustomerSession

logger = logging.getLogger(__name__)


def build_tools(session: CustomerSession, restaurant_config):
    """
    Build a list of LangChain tools bound to the current session and restaurant.
    Tools are closures — they capture session and config at call time.
    """
    restaurant_id = restaurant_config.restaurant_id
    currency = restaurant_config.currency

    # ─── Menu tools ─────────────────────────────────────────────────────────

    @tool
    def search_menu(query: str) -> str:
        """
        Search the restaurant menu using natural language.
        Use this when a customer asks about food, wants recommendations,
        or describes what they're in the mood for.
        Always call this before recommending or discussing menu items.
        Examples: "spicy burger", "vegan options under £15", "something sweet for dessert"
        """
        results = rag.search_menu(restaurant_id, query, top_k=5)
        if not results:
            return "No menu items found matching that query."

        lines = [f"Found {len(results)} menu items:\n"]
        for item in results:
            dietary_str = f" [{', '.join(item.get('dietary', []))}]" if item.get("dietary") else ""
            lines.append(
                f"• *{item['name']}* ({item['category']}) — {currency}{item['price']:.2f}{dietary_str}\n"
                f"  {item['description'][:120]}..."
            )
        return "\n".join(lines)

    @tool
    def get_menu_categories() -> str:
        """
        Get all available menu categories.
        Use this when a customer asks what types of food are available,
        or when they want to browse the menu by section.
        """
        categories = restaurant_config.menu_categories
        if not categories:
            return "Menu categories not available."
        return "Menu categories: " + ", ".join(categories)

    @tool
    def get_popular_items() -> str:
        """
        Get the restaurant's most popular dishes.
        Use this when a customer asks for recommendations or the best dishes.
        """
        items = rag.get_popular_items(restaurant_id, limit=6)
        if not items:
            return "Popular items list not available."

        lines = ["Our most popular dishes:\n"]
        for item in items:
            lines.append(f"• *{item['name']}* — {currency}{item['price']:.2f}\n  {item['description'][:80]}...")
        return "\n".join(lines)

    @tool
    def get_items_by_category(category: str) -> str:
        """
        Get all menu items in a specific category.
        Use when a customer wants to see all starters, burgers, desserts, drinks etc.
        category must be one of the restaurant's categories exactly.
        """
        items = rag.get_items_by_category(restaurant_id, category)
        if not items:
            return f"No items found in category '{category}'."

        lines = [f"*{category}:*\n"]
        for item in items:
            dietary_str = f" [{', '.join(item.get('dietary', []))}]" if item.get("dietary") else ""
            lines.append(f"• *{item['name']}* — {currency}{item['price']:.2f}{dietary_str}")
        return "\n".join(lines)

    # ─── Restaurant info tools ────────────────────────────────────────────────

    @tool
    def get_restaurant_info(topic: str) -> str:
        """
        Get information about the restaurant.
        topic can be: 'hours', 'address', 'seating', 'parking', 'contact',
        'payment', 'dietary', 'delivery', 'booking', 'general'
        Use this for any question about the restaurant itself (not the menu).
        """
        topic = topic.lower()
        cfg = restaurant_config.config

        if "hour" in topic or "open" in topic or "close" in topic or "time" in topic:
            today_hours = restaurant_config.get_hours_today()
            all_hours = restaurant_config.get_all_hours_str()
            return f"Today's hours: {today_hours}\n\nFull week:\n{all_hours}"

        elif "address" in topic or "location" in topic or "where" in topic or "find" in topic:
            addr = cfg.get("address", {})
            maps = addr.get("maps_link", "")
            return (
                f"📍 *{restaurant_config.name}*\n"
                f"{addr.get('street', '')}\n"
                f"{addr.get('city', '')}, {addr.get('postcode', '')}\n"
                f"{addr.get('country', '')}\n"
                + (f"\nGoogle Maps: {maps}" if maps else "")
            )

        elif "seat" in topic or "table" in topic or "capacity" in topic:
            s = cfg.get("seating", {})
            return (
                f"🪑 Seating at {restaurant_config.name}:\n"
                f"• Total capacity: {s.get('total_capacity', '?')} guests\n"
                f"• Indoor tables: {s.get('indoor_tables', '?')}\n"
                f"• Outdoor tables: {s.get('outdoor_tables', '?')}\n"
                f"• Private dining: {'Yes' if s.get('private_dining_room') else 'No'} (up to {s.get('private_dining_capacity', '?')} guests)\n"
                f"• Walk-ins: {'Welcome!' if s.get('walk_ins_welcome') else 'Reservation required'}\n"
                f"• Booking required for groups of {s.get('booking_required_for', 6)}+"
            )

        elif "book" in topic or "reservation" in topic or "reserve" in topic:
            s = cfg.get("seating", {})
            phone = cfg.get("phone", "")
            return (
                f"To make a reservation, please call us on {phone} or message us here.\n"
                f"Walk-ins are welcome for groups under {s.get('booking_required_for', 6)}.\n"
                f"For groups of {s.get('booking_required_for', 6)}+, we recommend booking in advance."
            )

        elif "payment" in topic or "pay" in topic or "cash" in topic or "card" in topic:
            p = cfg.get("payment", {})
            methods = []
            if p.get("cash"):
                methods.append("Cash")
            if p.get("card"):
                methods.append("Card")
            if p.get("contactless"):
                methods.append("Contactless")
            sc = p.get("service_charge", 0)
            return (
                f"💳 We accept: {', '.join(methods)}\n"
                + (f"A {sc}% discretionary service charge is added to all bills." if sc else "")
            )

        elif "diet" in topic or "vegan" in topic or "vegetarian" in topic or "allerg" in topic or "gluten" in topic:
            d = cfg.get("dietary", {})
            options = []
            if d.get("vegetarian_options"):
                options.append("Vegetarian ✅")
            if d.get("vegan_options"):
                options.append("Vegan ✅")
            if d.get("gluten_free_options"):
                options.append("Gluten-free ✅")
            if d.get("halal"):
                options.append("Halal ✅")
            return (
                f"Dietary options available:\n" + "\n".join(f"• {o}" for o in options) +
                f"\n\n{d.get('allergen_note', 'Please inform your server of any allergies.')}"
            )

        elif "deliver" in topic:
            o = cfg.get("ordering", {})
            if o.get("delivery"):
                return "Yes, we offer delivery! " + o.get("delivery_note", "")
            else:
                return "We don't offer direct delivery, but " + o.get("delivery_note", "you can find us on Deliveroo and Uber Eats.")

        elif "contact" in topic or "phone" in topic or "email" in topic:
            return (
                f"📞 Phone: {cfg.get('phone', 'N/A')}\n"
                f"📧 Email: {cfg.get('email', 'N/A')}\n"
                f"🌐 Website: {cfg.get('website', 'N/A')}"
            )

        else:
            # General info
            o = cfg.get("ordering", {})
            return (
                f"🍴 *{restaurant_config.name}*\n"
                f"{cfg.get('tagline', '')}\n\n"
                f"📍 {restaurant_config.address_str}\n"
                f"📞 {cfg.get('phone', '')}\n\n"
                f"Today: {restaurant_config.get_hours_today()}\n\n"
                f"Dine-in: {'✅' if o.get('dine_in') else '❌'}  "
                f"Takeaway: {'✅' if o.get('takeaway') else '❌'}  "
                f"Delivery: {'✅' if o.get('delivery') else '❌'}"
            )

    # ─── Cart tools ───────────────────────────────────────────────────────────

    @tool
    def view_cart() -> str:
        """
        Show the customer's current cart.
        Use this when the customer asks what's in their order,
        or before confirming/placing an order.
        """
        return session.get_cart_summary(currency)

    @tool
    def add_to_cart(item_name: str, item_id: str, price: float, quantity: int = 1) -> str:
        """
        Add a menu item to the customer's cart.
        ALWAYS search the menu first to get the correct item_id and price.
        Do not guess prices — use only values returned by search_menu.

        Args:
            item_name: Exact name from menu search results
            item_id: Item ID from menu search results (e.g. "B001")
            price: Price from menu search results
            quantity: How many to add (default 1)
        """
        if quantity < 1:
            return "Quantity must be at least 1."
        if price <= 0:
            return "Invalid price. Please search the menu first to get the correct price."

        session.add_to_cart(item_id, item_name, price, quantity)
        session.order_state = "ordering"
        return (
            f"✅ Added {quantity}x *{item_name}* ({currency}{price:.2f}) to your cart.\n"
            f"Cart total: {currency}{session.cart_total:.2f}\n\n"
            "Type *more* to keep browsing, or *confirm* when ready to place your order."
        )

    @tool
    def remove_from_cart(item_id: str) -> str:
        """
        Remove an item from the cart by its item_id.
        Use this when a customer wants to remove something from their order.
        """
        removed = session.remove_from_cart(item_id)
        if removed:
            return f"✅ Item removed from cart.\n\n{session.get_cart_summary(currency)}"
        return f"Item '{item_id}' not found in cart."

    @tool
    def clear_cart() -> str:
        """
        Empty the cart completely and reset the order state.
        Use when customer wants to start their order fresh.
        """
        session.clear_cart()
        return "🗑️ Cart cleared! Feel free to start your order again."

    # ─── Order tools ──────────────────────────────────────────────────────────

    @tool
    def place_order(order_type: str = "dine_in", notes: str = "") -> str:
        """
        Finalise and confirm the customer's order.
        Call this ONLY after showing the cart summary and the customer says
        'yes', 'confirm', 'place order', 'that's all', etc.

        Args:
            order_type: 'dine_in' or 'takeaway'
            notes: Any special requests or dietary notes
        """
        if not session.cart:
            return "Your cart is empty! Please add some items first."

        try:
            order = database.create_order(
                restaurant_id=restaurant_id,
                phone_number=session.phone_number,
                items=session.cart,
                total=session.cart_total,
                order_type=order_type,
                notes=notes,
            )
            order_id = order["order_id"]
            session.order_id = order_id
            session.order_state = "ordered"

            cfg = restaurant_config.config
            ordering = cfg.get("ordering", {})
            wait_time = (
                ordering.get("estimated_wait_dine_in", "15-20 mins")
                if order_type == "dine_in"
                else ordering.get("estimated_wait_takeaway", "20-30 mins")
            )

            cart_summary = session.get_cart_summary(currency)
            session.clear_cart()

            return (
                f"✅ *Order Confirmed!*\n\n"
                f"📋 Order ID: *#{order_id}*\n\n"
                f"{cart_summary}\n\n"
                f"⏱️ Estimated time: *{wait_time}*\n\n"
                f"Thank you for choosing {restaurant_config.name}! 🍴\n"
                f"We'll have your food ready soon."
            )
        except Exception as e:
            logger.error(f"Failed to place order: {e}")
            return "Sorry, there was an issue placing your order. Please try again or speak to a staff member."

    @tool
    def get_order_status(order_id: str) -> str:
        """
        Check the status of an existing order by order ID.
        Use when a customer asks about their order.
        """
        order = database.get_order(order_id, restaurant_id)
        if not order:
            return f"No order found with ID #{order_id}. Please check the ID and try again."

        status_emoji = {
            "pending": "⏳",
            "confirmed": "✅",
            "preparing": "👨‍🍳",
            "ready": "🔔",
            "completed": "🎉",
            "cancelled": "❌",
        }.get(order["status"], "📋")

        items_str = "\n".join(
            f"• {item['name']} x{item['quantity']}"
            for item in order["items"]
        )
        return (
            f"{status_emoji} *Order #{order_id}*\n"
            f"Status: *{order['status'].upper()}*\n\n"
            f"{items_str}\n\n"
            f"Total: {currency}{order['total']:.2f}\n"
            f"Placed at: {order['created_at'][:16].replace('T', ' ')} UTC"
        )

    return [
        search_menu,
        get_menu_categories,
        get_popular_items,
        get_items_by_category,
        get_restaurant_info,
        view_cart,
        add_to_cart,
        remove_from_cart,
        clear_cart,
        place_order,
        get_order_status,
    ]
