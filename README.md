# Burmese Subtitle Engine (GitHub Actions)
Free-standing engine: send a video link to the Telegram bot and get back a Burmese-subtitled 9:16 video.
Flow: watcher.py (watch.yml, self-chaining) polls the bot, replies "လက်ခံပြီး ✓", and dispatches process.yml per link.
engine.py downloads the source (VOE extractor / HLS / direct), transcribes with Groq whisper-large-v3, translates with Gemini, retimes from the source's own burned-in EN subs via RapidOCR when present, and renders FastMM-style (720×1280, white bold Myanmar on a blur band, never truncated).
Progress is edited into the Telegram message as %; the finished video + .srt are uploaded to a GitHub Release (tag job-<JOB_ID>) and the download links are sent to the chat.
Settings (blur box, font, glossary) are read from SETTINGS_URL (Telegraph page with a JSON block); repo secrets needed: GROQ_API_KEY, GEMINI_API_KEY, BOT_TOKEN.
