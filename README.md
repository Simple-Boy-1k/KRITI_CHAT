# Miss KRITI

A standalone Telegram bot with a deliberately small scope:

- Private one-to-one AI chat only.
- Deep, context-aware replies using the user's recent conversation.
- Separate per-user memory containing the latest 20 chat messages.
- AI fallback chain: OpenAI -> Gemini -> Groq.
- Owner-only `/broadcast` command for confirmed DM broadcasts.
- A premium-style `/start` welcome with Miss KRITI's Telegram profile photo when available.

No `/owner` command, group features, moderation, games, coins, or unrelated features.

## Deployment

1. Deploy this repository as a worker process (the included `Procfile` runs `python bot.py`).
2. Add the Config Vars from `.env.example`.
3. Set `BOT_TOKEN` to the token of the separate Miss KRITI bot, 
4. Set `BOT_OWNER_ID` to the owner's numeric Telegram user ID.
5. Add the OpenAI, Gemini, and Groq API keys. Providers are tried in that order; a failed or rate-limited provider falls through to the next configured provider.
6. Scale one worker.

The bot uses polling. Keep its database persistent if you want user registrations and the last 20 messages per user to survive restarts. Do not connect this project to AlexaXBot's token, database, 

## Commands

- `/start` — show the Miss KRITI welcome screen and register the user for broadcasts.
- `/broadcast` — owner-only DM broadcast composer with a confirmation step.
- `/cancel` — cancel a pending broadcast.

Telegram bots can only DM users who have started the bot and have not blocked it. Delivery failures are counted.
