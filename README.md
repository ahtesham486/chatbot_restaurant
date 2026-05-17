# Restaurant WhatsApp Chatbot

AI-powered WhatsApp ordering bot for restaurants. Built with FastAPI, LangChain, Groq (LLaMA 3.3), and Qdrant.

---

## Stack & Monthly Cost

```
Service               | Cost
----------------------|-------
Meta WhatsApp API     | $0 (free tier: 1000 conv/month, unlimited in 24hr window)
Groq API (LLaMA 3.3)  | $0 (free: 14,400 req/day)
Qdrant (local file)   | $0 (local storage, no account needed)
SQLite (orders)       | $0 (built-in)
Server (Railway.app)  | $5/month
----------------------|-------
TOTAL                 | $5/month (for unlimited restaurants)
```

---

## Project Structure

```
Restaurant/
├── main.py                          Entry point
├── requirements.txt
├── .env                             Your API keys (fill this in)
├── .env.example                     Template
├── config/
│   └── restaurant_001/
│       ├── config.json              Restaurant details (hours, address, seating)
│       ├── menu.json                Full menu with prices
│       └── prompts.json             Bot personality and messages
├── app/
│   ├── config_loader.py             Load per-restaurant configs
│   ├── embeddings.py                sentence-transformers (CPU, no GPU)
│   ├── rag.py                       Qdrant vector search
│   ├── session.py                   Conversation memory (Redis or in-memory)
│   ├── database.py                  Orders (SQLite or Supabase)
│   ├── whatsapp.py                  Meta WhatsApp Cloud API client
│   ├── tools.py                     LangChain tools (menu, cart, orders)
│   ├── agent.py                     LangChain agent with Groq LLM
│   └── webhook.py                   FastAPI routes
├── scripts/
│   ├── ingest_menu.py               Embed menu into Qdrant
│   └── test_bot.py                  Test bot in terminal (no WhatsApp needed)
└── qdrant_db/                       Local vector storage (auto-created)
```

---

## Quick Start

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2 — Fill in your API keys

Edit `.env`:

```
GROQ_API_KEY=get_free_key_at_console.groq.com
WHATSAPP_TOKEN=from_meta_developers
WHATSAPP_PHONE_NUMBER_ID=from_meta_developers
WHATSAPP_VERIFY_TOKEN=any_secret_string_you_choose
```

### Step 3 — Test the bot locally (no WhatsApp needed)

```bash
python scripts/test_bot.py
```

This runs a full terminal chat with the AI, menu search, and cart. Great for testing before connecting WhatsApp.

### Step 4 — Start the server

```bash
python main.py
```

On first run, it auto-downloads the embedding model (~90MB) and indexes the menu. This takes 1-2 minutes. Subsequent starts are instant.

### Step 5 — Expose your server (for WhatsApp)

Use ngrok for local development:

```bash
ngrok http 8000
```

Copy the HTTPS URL (e.g. `https://abc123.ngrok.io`).

### Step 6 — Connect WhatsApp

1. Go to `developers.facebook.com`
2. Create App → Business type → Add WhatsApp product
3. In WhatsApp → Configuration → Webhook:
   - URL: `https://your-ngrok-url/webhook`
   - Verify token: same as `WHATSAPP_VERIFY_TOKEN` in your `.env`
4. Subscribe to `messages` field
5. Send a WhatsApp message to your test number

---

## Adding a New Restaurant

1. Create a config directory:

```
config/
  restaurant_002/
    config.json     ← copy from restaurant_001 and edit
    menu.json       ← your menu items
    prompts.json    ← copy from restaurant_001 and edit
```

2. Ingest the menu:

```bash
python scripts/ingest_menu.py --restaurant restaurant_002
```

3. Update `.env`:

```
DEFAULT_RESTAURANT_ID=restaurant_002
```

4. Restart the server.

---

## Updating the Menu (Hot Reload)

After editing `menu.json`, re-ingest without restarting:

```bash
# Via script
python scripts/ingest_menu.py --restaurant restaurant_001 --force

# Or via API (while server is running)
curl -X POST http://localhost:8000/admin/reingest-menu/restaurant_001 \
  -H "X-Admin-Token: changeme"
```

---

## WhatsApp Free Tier Strategy

Meta gives a 24-hour free messaging window every time a customer messages you first.

```
Customer sends first message → FREE 24-hour window opens
You can send unlimited replies inside this window at ZERO cost
For restaurants: customers ALWAYS message first (they want food)
= Effectively free for all normal restaurant usage
```

Free quota: 1,000 conversations/month per phone number. Most small restaurants never exceed this.

---

## Deploying to Production (Railway.app — $5/month)

```bash
# Install Railway CLI
npm i -g @railway/cli

# Login and deploy
railway login
railway init
railway up

# Set environment variables
railway variables set GROQ_API_KEY=your_key
railway variables set WHATSAPP_TOKEN=your_token
# ... etc
```

Your webhook URL will be: `https://your-app.railway.app/webhook`

---

## API Endpoints

```
GET  /               Health info
GET  /health         Detailed health check
GET  /webhook        WhatsApp webhook verification
POST /webhook        Incoming WhatsApp messages
POST /admin/reload-config/{id}    Hot-reload config (Header: X-Admin-Token)
POST /admin/reingest-menu/{id}    Re-embed menu (Header: X-Admin-Token)
GET  /docs           Interactive API docs (Swagger UI)
```
