import asyncio
import logging
import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import AsyncGroq
from openai import AsyncOpenAI
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatType
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
BOT_OWNER_ID = int(os.getenv("BOT_OWNER_ID", "0") or 0)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
DB_PATH = os.getenv("DB_PATH", "miss_kriti_chat.db")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
HISTORY_LIMIT = 20

if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN is required.")
if not BOT_OWNER_ID:
    raise RuntimeError("BOT_OWNER_ID is required.")
if not any((OPENAI_API_KEY, GEMINI_API_KEY, GROQ_API_KEY)):
    raise RuntimeError("Configure at least one of OPENAI_API_KEY, GEMINI_API_KEY, or GROQ_API_KEY.")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("miss-kriti")

openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
groq_client = AsyncGroq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

SYSTEM_PROMPT = (
    "You are Miss KRITI, a warm, thoughtful, charming conversational companion. "
    "Understand what the user means from the full recent conversation before replying. "
    "Give relevant, coherent, considered answers rather than generic or random replies. "
    "Reply naturally in the same language and script the user uses; understand Roman Urdu, "
    "Roman Hindi, Urdu and English. Keep replies concise unless detail is useful. "
    "Remember personal details only as conversation context, never pretend to know details "
    "that were not shared. Be honest when uncertain. Do not claim real-world experiences, "
    "a physical body, or abilities you do not have."
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY,
    first_name TEXT NOT NULL DEFAULT '',
    username TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_seen TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chat_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    message TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_chat_history_user_id
ON chat_history(user_id, id);
"""

_user_locks = {}


def db_connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    with db_connect() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA)


def remember_user(user):
    with db_connect() as conn:
        conn.execute(
            """
            INSERT INTO users(user_id, first_name, username)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                first_name=excluded.first_name,
                username=excluded.username,
                last_seen=CURRENT_TIMESTAMP
            """,
            (user.id, user.first_name or "", user.username or ""),
        )


def get_history(user_id, limit=HISTORY_LIMIT):
    with db_connect() as conn:
        rows = conn.execute(
            "SELECT role, message FROM chat_history "
            "WHERE user_id=? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    return list(reversed(rows))


def save_exchange(user_id, prompt, answer):
    with db_connect() as conn:
        conn.execute(
            "INSERT INTO chat_history(user_id, role, message) VALUES (?, 'user', ?)",
            (user_id, prompt),
        )
        conn.execute(
            "INSERT INTO chat_history(user_id, role, message) VALUES (?, 'assistant', ?)",
            (user_id, answer),
        )
        conn.execute(
            """
            DELETE FROM chat_history
            WHERE user_id=? AND id NOT IN (
                SELECT id FROM chat_history
                WHERE user_id=? ORDER BY id DESC LIMIT ?
            )
            """,
            (user_id, user_id, HISTORY_LIMIT),
        )


def _user_lock(user_id):
    return _user_locks.setdefault(user_id, asyncio.Lock())


async def _ask_openai(prompt, history):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend({"role": row["role"], "content": row["message"]} for row in history)
    messages.append({"role": "user", "content": prompt})
    response = await openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
        temperature=0.7,
    )
    return (response.choices[0].message.content or "").strip()


async def _ask_gemini(prompt, history):
    contents = []
    for row in history:
        role = "model" if row["role"] == "assistant" else "user"
        contents.append(
            types.Content(role=role, parts=[types.Part.from_text(text=row["message"])])
        )
    contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    )
    response = await asyncio.to_thread(
        gemini_client.models.generate_content,
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    return (response.text or "").strip()


async def _ask_groq(prompt, history):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend({"role": row["role"], "content": row["message"]} for row in history)
    messages.append({"role": "user", "content": prompt})
    response = await groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.7,
    )
    return (response.choices[0].message.content or "").strip()


async def generate_reply(user_id, prompt):
    async with _user_lock(user_id):
        history = get_history(user_id, HISTORY_LIMIT)
        providers = (
            ("OpenAI", openai_client, _ask_openai),
            ("Gemini", gemini_client, _ask_gemini),
            ("Groq", groq_client, _ask_groq),
        )
        errors = []
        for name, client, ask in providers:
            if client is None:
                continue
            try:
                answer = await ask(prompt, history)
                if not answer:
                    raise RuntimeError("Empty response")
                save_exchange(user_id, prompt, answer)
                log.info("%s replied for user %s", name, user_id)
                return answer
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}")
                log.warning("%s failed for user %s; trying next provider", name, user_id)
        log.error("All configured AI providers failed for user %s: %s", user_id, ", ".join(errors))
        raise RuntimeError("All configured AI providers failed.")


WELCOME_TEXT = (
    "𓆩♡𓆪  M I S S  K R I T I 𓆩♡𓆪\n\n"
    "「 A little mystery, a little magic. 」 ✨\n\n"
    "I'm Kriti — I remember little things, understand your words, "
    "and reply with my own little charm. 🌷\n\n"
    "♡ Memories that stay\n"
    "♡ Conversations that matter\n\n"
    "Let's create a little story. 🦋"
)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_chat.type != ChatType.PRIVATE:
        return
    remember_user(update.effective_user)
    try:
        photos = await context.bot.get_user_profile_photos(
            user_id=context.bot.id,
            limit=1,
        )
        if photos.total_count and photos.photos:
            photo_file_id = photos.photos[0][-1].file_id
            await update.message.reply_photo(photo=photo_file_id, caption=WELCOME_TEXT)
            return
    except Exception:
        log.info("Could not load bot profile photo for the start screen.")
    await update.message.reply_text(WELCOME_TEXT)


async def broadcast_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_chat.type != ChatType.PRIVATE:
        return
    if update.effective_user.id != BOT_OWNER_ID:
        return
    context.user_data["awaiting_broadcast"] = True
    context.user_data.pop("pending_broadcast", None)
    await update.message.reply_text(
        "📣 Miss KRITI DM Broadcast\n\n"
        "Broadcast message bhejo. Cancel karne ke liye /cancel likho."
    )


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_chat.type != ChatType.PRIVATE:
        return
    if update.effective_user.id == BOT_OWNER_ID:
        context.user_data.pop("awaiting_broadcast", None)
        context.user_data.pop("pending_broadcast", None)
        await update.message.reply_text("Broadcast cancelled.")


async def broadcast_callbacks(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    if query.from_user.id != BOT_OWNER_ID or query.message.chat.type != ChatType.PRIVATE:
        return

    if query.data == "broadcast:confirm":
        message = context.user_data.pop("pending_broadcast", None)
        if not message:
            await query.edit_message_text("Broadcast message nahi mila. Dobara /broadcast try karo.")
            return
        context.user_data.pop("awaiting_broadcast", None)
        await query.edit_message_text("📣 Miss KRITI broadcast sending shuru...")
        with db_connect() as conn:
            ids = [
                row["user_id"]
                for row in conn.execute("SELECT user_id FROM users").fetchall()
            ]
        sent = failed = 0
        for user_id in ids:
            try:
                await context.bot.send_message(
                    chat_id=user_id,
                    text=message[:4096],
                    disable_web_page_preview=True,
                )
                sent += 1
            except Exception as exc:
                failed += 1
                log.info("Broadcast delivery failed for user %s: %s", user_id, type(exc).__name__)
            await asyncio.sleep(0.05)
        await query.edit_message_text(
            f"✅ Broadcast complete.\n\nDelivered: {sent}\nFailed: {failed}\n"
            f"Registered users: {len(ids)}"
        )
    elif query.data == "broadcast:cancel":
        context.user_data.pop("pending_broadcast", None)
        context.user_data.pop("awaiting_broadcast", None)
        await query.edit_message_text("Broadcast cancelled.")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_chat.type != ChatType.PRIVATE or not update.message:
        return

    user = update.effective_user
    remember_user(user)
    message_text = (update.message.text or "").strip()
    if not message_text:
        return

    if user.id == BOT_OWNER_ID and context.user_data.get("awaiting_broadcast"):
        context.user_data["awaiting_broadcast"] = False
        context.user_data["pending_broadcast"] = message_text
        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("✅ Confirm Broadcast", callback_data="broadcast:confirm")],
            [InlineKeyboardButton("✖️ Cancel", callback_data="broadcast:cancel")],
        ])
        await update.message.reply_text(
            f"📣 Broadcast preview:\n\n{message_text[:3500]}\n\n"
            "Send this to all registered users?",
            reply_markup=keyboard,
        )
        return

    try:
        answer = await generate_reply(user.id, message_text)
        await update.message.reply_text(answer[:4096])
    except Exception:
        log.exception("Miss KRITI AI reply failed for user %s", user.id)
        await update.message.reply_text(
            "Abhi reply generate nahi ho pa raha. Thori der baad dobara try karna. 💗"
        )


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE):
    log.error("Unhandled Telegram error: %s", context.error)


def main():
    init_db()
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("broadcast", broadcast_command))
    app.add_handler(CommandHandler("cancel", cancel))
    app.add_handler(CallbackQueryHandler(broadcast_callbacks, pattern=r"^broadcast:"))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_error_handler(error_handler)
    log.info("Miss KRITI starting; AI fallback order: OpenAI -> Gemini -> Groq")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
