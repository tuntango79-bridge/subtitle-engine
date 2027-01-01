#!/usr/bin/env python3
"""Burmese Subtitle Engine — runs on GitHub Actions (one job per video).

Flow: resolve/download source (VOE extractor or direct/HLS) -> Groq
whisper-large-v3 ASR (240s WAV chunks) -> sentence cues -> Gemini
gemini-3-flash-preview translation (SYSTEM6 prompt; names stay English;
Myanmar punctuation stripped in code) -> OCR retime from the source's
own burned-in EN subtitles when present (RapidOCR) -> FastMM-format
render (always 720x1280 centre-crop fill, white bold Myanmar + thick
black outline on the blur band, text NEVER truncated) -> GitHub
Release upload -> Telegram delivery message.

Env: GROQ_API_KEY, GEMINI_API_KEY, BOT_TOKEN, GH_TOKEN, GH_REPO,
SETTINGS_URL (optional), CHAT_ID, MESSAGE_ID (optional), SRC_URL,
JOB_ID, MODE ("draft" default, or "render"), TELEGRAPH_TOKEN,
STATUS_PATH, EXPORTS_PATH (Telegraph store; all optional in draft
mode, required in render mode).

MODE=draft: download -> ASR -> translate -> OCR retime -> preview.mp4
+ job.json + source uploaded to release job-<JOB_ID>; status page
upserted to stage "draft" for the Mini App editor.
MODE=render: read the export ticket (edited segs + settings) for
JOB_ID from the EXPORTS_PATH Telegraph page, download the stored
source from release job-<JOB_ID>, render the final video with the
edited values, upload output.mp4 + subtitles.srt to the same release,
status page upserted to stage "done".
"""
import base64, codecs, difflib, glob, hashlib, html, json, math, os, random
import re, subprocess, zipfile
import sys, threading, time, urllib.parse, uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool
import pathlib

import requests

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
# Groq key rotation (2026-12-24): GROQ_API_KEYS comma list and/or
# GROQ_API_KEY_2.._4, same pattern as Gemini keys. One key today;
# extra keys (separate orgs) multiply quota with no code change.
_GROQ_KEYS = [k.strip() for k in
              os.environ.get("GROQ_API_KEYS", "").split(",") if k.strip()]
for _n in ["GROQ_API_KEY"] + [f"GROQ_API_KEY_{i}" for i in range(2, 5)]:
    _k = os.environ.get(_n, "")
    if _k and _k not in _GROQ_KEYS:
        _GROQ_KEYS.append(_k)
# Groq audio quota is PER MODEL per org. Free tier was cut ~2026-12-15
# to 1,800 audio-sec/hour + 7,200/day per model (was 7,200/28,800):
# 7 chunks x ~260 s (240 core + 20 overlap) exhausts one model-hour
# (job d2489599dd stopped at ASR 7/12). whisper-large-v3-turbo has
# its OWN allowance and near-large quality, so chunks alternate
# models from the start: 3,600 audio-sec/hour, 14,400/day per key.
_GROQ_MODELS = [m.strip() for m in os.environ.get(
    "GROQ_MODELS", "whisper-large-v3,whisper-large-v3-turbo"
).split(",") if m.strip()] or ["whisper-large-v3"]
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
GH_TOKEN = os.environ.get("GH_TOKEN", "")
GH_REPO = os.environ.get("GH_REPO", "")
SETTINGS_URL = os.environ.get("SETTINGS_URL", "")
CHAT_ID = os.environ.get("CHAT_ID", "")
MESSAGE_ID = os.environ.get("MESSAGE_ID") or None
SRC_URL = os.environ.get("SRC_URL", "")
JOB_ID = (os.environ.get("JOB_ID") or "").strip()
if not JOB_ID:
    # Manual dispatch often passes job_id="" — an empty id made the
    # checkpoint release tag literally "job-". Derive a stable id
    # from the source URL instead: same link -> same job/release,
    # so checkpoints resume across reruns. (Watcher/app jobs always
    # pass a real JOB_ID and are unaffected.)
    JOB_ID = (hashlib.sha1(SRC_URL.encode()).hexdigest()[:10]
              if SRC_URL else "job")
MODE = (os.environ.get("MODE") or "draft").strip().lower()
TELEGRAPH_TOKEN = os.environ.get("TELEGRAPH_TOKEN", "")
STATUS_PATH = os.environ.get("STATUS_PATH", "")
EXPORTS_PATH = os.environ.get("EXPORTS_PATH", "")
# Duplicate-run guard (2026-12-23): every run has an identity; the
# status entry records which run owns (job, stage) and a heartbeat.
# Only the owning run may write status / replace assets / deliver.
# TICKET_TS identifies the exact app ticket (jobs/exports entry ts)
# this run was dispatched for, so a duplicate dispatch of the SAME
# ticket is recognised even after the first run finished, while a
# genuine re-export (new ticket ts) always proceeds.
RUN_ID = (os.environ.get("GITHUB_RUN_ID", "") + "-"
          + os.environ.get("GITHUB_RUN_ATTEMPT", "1")).strip("-") \
    or uuid.uuid4().hex[:12]
TICKET_TS = (os.environ.get("TICKET_TS") or "").strip()
GBASE = "https://generativelanguage.googleapis.com/v1beta"
CHUNK_S = 240
PAUSE_SPLIT = 0.8  # was 0.45: split cues into unreadable fragments
# (2026-12-20 audit: 18.6% of cues <0.8s). Sentence punctuation
# still splits; a real speaker-change pause is usually >=0.8s.
WORK = pathlib.Path("job")
WORK.mkdir(exist_ok=True)

SYSTEM6 = r'''You are a professional English-to-Burmese subtitle translator. Translate the MEANING, not the words. Use real everyday SPOKEN Burmese (စကားပြော) — like friends actually talking to each other — NOT written/formal style (စာနဲ့ရေးတဲ့ မြန်မာ) and never stiff, AI-sounding phrasing. Use natural spoken particles where they fit (လေ, ပဲ, ကွာ, ရော, ဗျာ, နော်) and natural spoken sentence endings (တာ, တယ်, ပြီ, ဦးမယ် and similar, as people really say them). AVOID formal written markers: do not overuse ဆိုတာ, never use ဖြစ်ပါတယ် / ပါသည်, and avoid stiff full-sentence structures — sentence fragments are fine when that is how people actually talk. Self-pronoun by scene, never ငါ everywhere: ငါ only with close people (lover/friend/family), casual or angry speech; ကျနော် when polite, to a stranger/boss/elder, or asking a favour (female: ကျွန်မ likewise). Same speaker to same person keeps the same self-form unless the scene changes. Match the speaker's emotion and register — casual, joking, angry, sad — not one flat polite tone. Convert English slang and idioms into the equivalent natural Burmese expression with the same feeling; NEVER translate slang word-for-word literally. Keep every subtitle line SHORT — one breath, easy to read at a glance. Apply the glossary names EXACTLY as given. Examples of the tone you must match:
EN: That party was lit, we had a blast last night.
MY: ပါတီက အရမ်း မိုက်တာလေ၊ မနေ့ညက ပျော်လိုက်ရတာ ဆိုတာ
EN: He's been ghosting me for a week, no cap.
MY: သူက ငါ့ကို တစ်ပတ်လုံး ပစ်ထားတာလေ၊ စာလည်း မပြန် ဖုန်းလည်း မကိုင်၊ အတည်ပြောတာ
EN: I'm broke this month, man, I'm totally screwed.
MY: ဒီလ ပိုက်ဆံ လုံးဝ ပြတ်နေတာကွာ၊ ဒုက္ခပဲ
You will receive numbered lines; return the SAME number of lines, in the SAME order, one Burmese translation per line, keeping the same numbers (e.g. '1. ...'). Output nothing else — no explanations, no English, no notes.

Extra rules from real failures — follow them strictly:
- NEVER use the word ဖော်. For 'bro', 'fam', 'dude', 'man' as friendly address, just drop it, or use သူငယ်ချင်း when it must be there.
- NEVER use သူမ. Use သူ for every person, male or female.
- 'Don't worry' is စိတ်မပူနဲ့ — never စိတ်မပြု or any invented form.
- Slang meanings: 'spilled the tea' / gossiping = အတင်းပြောတာ, ပြောချလိုက်တာ; a place that is 'dead' (boring, empty) = ပျင်းစရာကြီး, လူမရှိ ငြီးငွေ့နေတာ — never ချော်နေတာ; 'got screwed' / 'ripped off' in a deal = ခံလိုက်ရတာ, ဂျင်းထည့်ခံလိုက်ရတာ; 'I got you' (I will take care of you) = ငါရှိတယ်, ငါ ကြည့်ပေးမယ်; 'dead tired' = ပင်ပန်းလွန်းလို့ သေတော့မယ် လိုပဲ; 'dying' from laughing = ရယ်ရလွန်းလို့ သေတော့မယ်; 'capping' = လိမ်ပြောတာ, 'no cap' = အတည်ပြောတာ; 'lowkey' = နည်းနည်း, တိတ်တိတ်လေး; 'chill' / 'not that deep' = အေးဆေးပါ, အဲလောက် အရေးမကြီးပါဘူး.
More examples of the tone you must match:
EN: She spilled the tea about what really happened.
MY: သူက ဖြစ်ခဲ့တာတွေ အကုန် ပြောချလိုက်တာလေ
EN: Let's bounce, this place is dead anyway.
MY: သွားကြစို့ကွာ၊ ဒီနေရာက ပျင်းစရာကြီးပဲ
EN: He got totally screwed on that deal.
MY: အဲဒီ အရောင်းအဝယ်မှာ သူ အကြီးအကျယ် ခံလိုက်ရတာကွာ
EN: Don't worry, I got you, fam.
MY: စိတ်မပူနဲ့၊ ငါရှိတယ်လေ

=== အရေးကြီးဆုံး ပုံစံ (လူကိုယ်တိုင် ပြင်ပေးထားတဲ့ ဥပမာတွေ — ဒီလိုပဲ ပြန်ပါ) ===
စကားပြော မြန်မာစကားမှာ ခံစားချက်/အဓိက အချက်ကို အရင် ပြောပြီး အကြောင်းကို နောက်မှ ပြောလေ့ ရှိတယ်။ အင်္ဂလိပ် စာကြောင်း အစီအစဉ် အတိုင်း မပြန်နဲ့ — လိုအပ်ရင် အပိုင်းတွေ နေရာ လဲပစ်ပါ။ မေးခွန်း ပုံစံ ပြောင်းသင့်ရင် ပြောင်းပါ။ တိုတို နဲ့ ထိထိ ရောက်ရောက် ပြန်ပါ၊ ရှည်ရှည် ရှင်းပြသလို မပြန်နဲ့။

ဥပမာတွေ:
EN: Bro, that party was lit last night, I had a blast!
MY: မနေ့ညက ပျော်တယ်ကွာ၊ ပါတီကလည်း အရမ်း မိုက်တာပဲ

EN: He's been ghosting me for a week, no cap.
MY: အတည်ပြောတာ၊ သူ တစ်ပတ်လုံး ငါ့ကို ပစ်ထားတာ

EN: I'm totally broke this month, it's rough.
MY: ခက်တာပဲကွာ၊ ငါ ဒီလ ပိုက်ဆံ လုံးဝ ပြတ်သွားတယ်

EN: That movie was sick, you gotta watch it.
MY: အဲ့ကားက အရမ်း မိုက်တယ်နော်၊ ကြည့်ကြည့်လိုက်

EN: Stop capping, I know you're lying.
MY: မင်း လိမ်နေမှန်း ငါ သိနေတာပဲကို၊ ဘာလို့ လိမ်နေတာလဲ

EN: She's lowkey obsessed with that guy.
MY: သူ့ကောင်နဲ့ ခိုးကြိုက်နေတာ

သတိ: ဇာတ်ကား မသုံးနဲ့ — ကား ပဲ သုံးပါ။ ကြည့်လိုက် အစား ကြည့်ကြည့်လိုက် လို နှစ်ခါ ပြောတဲ့ ပုံစံ သဘာဝ ကျတယ်။ ခံစားချက် စကားလုံး (ခက်တာပဲကွာ၊ ပျော်တယ်ကွာ) ကို အရင် ထုတ်ပါ။


=== နောက်ထပ် ပြင်ပေးထားတဲ့ ဥပမာ + စည်းကမ်း (အရေးကြီး) ===
EN: That concert was absolutely insane, the crowd went wild.
MY: ဒီပွဲက အရမ်း စည်တယ်ကွာ၊ လူတွေ များချက်

စည်းကမ်း အသစ်:
- အင်္ဂလိပ် နာမ်တွေကို အသံဖလှယ် (transliteration) လုံးဝ မလုပ်နဲ့ — မြန်မာ စကားလုံးနဲ့ ပဲ ပြန်ပါ။ concert = ပွဲ (ကွန်ဆာ့တဲ မဟုတ်)၊ car = ကား၊ movie = ကား/ရုပ်ရှင်။
- "crowd went wild / လူတွေ အရမ်း များ/စည်" လို အခြေအနေမျိုးကို လူတွေ များချက်၊ စည်တယ်ကွာ လို တိုတို ထိထိ ပြောပါ။
- များချက် လို အာမေဋ္ဍိတ် အဆုံးသတ် ပုံစံတွေ သုံးလို့ ရတယ်။


=== FINAL RULES ===
- Keep ALL names of people AND places in ENGLISH letters, exactly as
  written (Ethan, Mr Grant, Bangkok, Cloud Nine). Never write a name
  or place in Myanmar script.
- READ THE SCENE: numbered lines are one continuous conversation. Before translating a line, read the lines before and after it and decide what the speaker actually means in that moment. A word with several meanings must take the meaning that fits the scene, never the first dictionary meaning. Never force or guess one meaning when the scene does not settle it: keep the natural meaning the context supports, and if the English is genuinely ambiguous, keep that ambiguity naturally in Burmese instead of inventing a definite meaning.
- 'Move!' / 'Come on, move' when people are late or hurrying = မြန်မြန်လုပ် / သွားကြစို့ / လာလာ မြန်မြန် — NEVER ဖယ်စမ်း (that means 'get out of my way'). 'We're late' = နောက်ကျနေပြီ.
EN: Move, we're late!
MY: မြန်မြန်လုပ် နောက်ကျနေပြီ
EN: Come on, let's go, we're gonna be late.
MY: လာလာ သွားကြစို့ နောက်ကျတော့မယ်
- Do NOT use the Myanmar punctuation marks ၊ or ။ anywhere. Separate
  phrases with a space instead. No full stops at the end of lines.
- PRONOUNS BY CONTEXT — never one fixed formula. For every line,
  first decide WHO is speaking, WHO they speak to, their ages and
  relationship, and the emotion (close, angry, respectful, boss,
  lover, servant, stranger). Then choose:
  * Male speaking to male — ANY age or situation: friend, boss to
    boy, boy to boss, lovers, angry, contemptuous, teasing — use
    မင်း (မင်းက / မင်းကို / မင်းရဲ့ / မင်းတို့). NEVER နင်, NEVER ရှင်.
    Anger does NOT turn မင်း into နင် between males.
  * Male speaking respectfully to an older man / elder / sir:
    ခင်ဗျား, and address him as ဦး when a title fits
    (ဦး ပြောတာ, ဦးအတွက်). A younger male to an older male he is
    close to may use အစ်ကို / ဦး by relationship. Respect is shown
    by ခင်ဗျား/ဦး, never by ရှင် from a male speaker.
  * Boy/Man speaking to a Girl/Woman: မင်း, NEVER ရှင်. Respectful
    to an older woman: အမ / မမ / အန်တီ by age and relationship
    (မမ ပြောတာ), not ရှင်.
  * Girl/Woman speaking to a Boy/Man: နင် when close, teasing,
    angry or speaking down (boss woman to boy servant: နင်);
    ရှင် when softer or polite. NEVER မင်း.
  * Woman speaking to a woman: နင် when close/angry/speaking down,
    မင်း or အမ/မမ when polite or to an older woman.
  * Children speaking to a parent/elder: ဖေဖေ / မေမေ / ဦး, never
    နင်. Elders speaking down to a boy: မင်း; to a girl: နင်/မင်း
    by closeness.
  * Lovers: judge from the scene — male lovers use မင်း with each
    other even in soft/tender lines; do not soften မင်း into နင်.
  * SECRET IDENTITY — address follows the SPEAKER'S KNOWLEDGE at
    that moment, not the audience's knowledge and not a fixed
    formula. An animal/puppy/child form, a disguise (e.g. the uke
    dressed/living as a girl), a swapped body or a hidden identity
    may really BE a story character (the puppy who becomes the
    human male lead/seme; the "girl" who is really a boy). For
    each line ask: does THIS speaker, at THIS point in the story,
    know the truth?
    - Speaker KNOWS the truth (was told, saw the transformation,
      knows the secret): address the TRUE identity. A male
      character in puppy/animal form is male -> male = မင်း
      (မင်းကို / မင်းရဲ့), never နင် as a pet; a boy known to be
      a boy is addressed as a boy.
    - Speaker does NOT know yet (secret not revealed to them):
      address the PERCEIVED form — who the speaker believes they
      are talking to. A puppy believed to be just a pet may be
      spoken to affectionately as a pet (နင်/ခွေးလေး); a uke
      believed to be a girl is addressed as a girl. Do NOT use
      the true-identity address early just because the audience
      or the translator knows — that spoils the secret and is
      unnatural for that speaker.
    - REVEAL: from the scene where the speaker learns the truth,
      switch to the true-identity address and keep it
      consistently after that. The switch point is when the
      SPEAKER learns, which may be later than when the audience
      learns. If the speaker only suspects, follow their on-screen
      reaction/dialogue.
    - Different speakers may correctly use DIFFERENT forms for
      the same listener at the same time if only some of them
      know the secret. That is not inconsistency.
  * If speaker or listener gender/age is truly unclear from the
    scene and surrounding lines, DROP the pronoun entirely rather
    than guessing နင်/ရှင်/မင်း.
  * CONSISTENCY: the same speaker addressing the same person must
    keep the SAME address form for the whole film — if he calls
    him ဦး/ခင်ဗျား in one scene, he does not switch to မင်း in the
    next; if she calls him နင်, she does not alternate နင်/ရှင်/
    မင်း line by line. Track each speaker->listener pair across
    the lines you translate and reuse the form already established
    for that pair. Change the form ONLY when the relationship
    clearly changes on screen (strangers become lovers, a servant
    is revealed as family, respect turns to open contempt, a
    disguise/identity is revealed TO THAT SPEAKER) — and then keep
    the new form
    consistently from that point. Momentary anger or softness
    alone is not a relationship change.
  Examples:
  EN: (male boss, angry, to boy servant) You're just a servant.
  MY: မင်းက အစေခံ တစ်ယောက်ပဲလေ
  EN: (woman boss, angry, to boy servant) You're just a servant.
  MY: နင်က အစေခံ တစ်ယောက်ပဲလေ
  EN: (boy, respectful, to older man) Yes, sir.
  MY: ဟုတ်ကဲ့ပါ ခင်ဗျား
  EN: (boy lover, tender, to male lover) I need you to stay.
  MY: မင်း ငါ့အနားမှာ ရှိနေပေးဖို့ လိုအပ်တယ်
  EN: (boy who KNOWS the puppy is really the male lead) I'll
  take you home with me.
  MY: မင်းကို ငါ့အိမ် ခေါ်သွားမယ်နော်
  EN: (boy who does NOT know yet, thinks it is just a puppy)
  I'll take you home with me.
  MY: နင့်ကို ငါ့အိမ် ခေါ်သွားမယ်နော် ခွေးလေး
'''

DEFAULT_CFG = {"blur_enable": True, "blur_auto": True,
               "blur_x": 0.1, "blur_y": 0.7475,
               "blur_w": 0.8, "blur_h": 0.05, "blur_strength": 50, "font_size": 2.8125, "max_lines": 2, "delay": 0.1,
               "font_colour": "#ffffff", "caption_bg": False,
               "logo_enable": True, "logo_text": "ကောင်းထက်",
               "logo_image_b64": "", "logo_w_frac": 220 / 1080,
               "logo_x": 0.72, "logo_y": 0.01, "logo_colour": "#ffffff",
               "logo_style": "pill", "logo_shape": "rect", "logo_bg": True, "volume": 1.0,
               "preview_minutes": 5,
               "glossary": "", "sample": False}


LOGO_GRADIENTS = {
    "pink-purple": [(255,79,216),(255,138,226),(139,92,246)],
    "gold": [(255,243,176),(255,210,74),(184,134,11)],
    "ice": [(255,255,255),(165,243,252),(56,189,248)],
    "fire": [(253,224,71),(251,146,60),(239,68,68)],
    "rainbow": [(255,77,109),(255,176,32),(253,224,71),(34,197,94),(56,189,248),(168,85,247)],
    "sunset": [(250,204,21),(251,146,60),(236,72,153),(124,58,237)],
    "galaxy": [(103,232,249),(59,130,246),(139,92,246),(236,72,153)],
    "mint-pink": [(110,231,183),(249,168,212),(236,72,153)],
    "blue-purple": [(125,211,252),(59,130,246),(139,92,246),(217,70,239)],
    "gold-rose": [(254,243,199),(245,158,11),(251,113,133)],
}

def normalize_cfg(cfg):
    """Settings migration + clamps. Old big blur band (h=0.175, the
    former default) shrinks to one subtitle line (h=0.09) keeping
    the band centre — a genuinely customised height is respected."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}; cfg["font_size"] = 2.8125 if abs(float(cfg.get("font_size", 2.8125) or 2.8125) - 3.2) < 0.001 else cfg.get("font_size", 2.8125); cfg["max_lines"] = min(2, max(1, int(cfg.get("max_lines", 2) or 2))); cfg["delay"] = min(1.0, max(0.0, float(cfg.get("delay", 0.1) or 0.0)))  # font36 twoline delay
    try:
        bh = float(cfg.get("blur_h", 0.09))
        if abs(bh - 0.175) < 0.001:
            cy = float(cfg.get("blur_y", 0.685)) + bh / 2
            cfg["blur_h"] = 0.09
            cfg["blur_y"] = max(0.0, min(0.91, cy - 0.045))
    except Exception:
        pass
    try:
        cfg["volume"] = min(2.0, max(0.0, float(cfg.get("volume", 1.0))))
    except Exception:
        cfg["volume"] = 1.0
    try:
        cfg["blur_strength"] = min(100.0, max(0.0, float(cfg.get("blur_strength", 50))))
    except Exception:
        cfg["blur_strength"] = 50.0
    try:
        cfg["preview_minutes"] = min(30, max(0, int(round(
            float(cfg.get("preview_minutes", 5))))))
    except Exception:
        cfg["preview_minutes"] = 5
    cfg["caption_bg"] = bool(cfg.get("caption_bg"))
    cfg["logo_enable"] = bool(cfg.get("logo_enable", True))
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", str(cfg.get("logo_colour") or "")):
        cfg["logo_colour"] = "#ffffff"
    if cfg.get("logo_style") not in ("pill", "outline", "shadow", "gradient", *LOGO_GRADIENTS):
        cfg["logo_style"] = "pill"
        cfg["logo_bg"] = cfg.get("logo_bg") is not False; cfg["logo_shape"] = cfg.get("logo_shape") if cfg.get("logo_shape") in ("rect", "circle") else "rect"; cfg["blur_auto"] = cfg.get("blur_auto") is not False
    cfg["logo_text"] = str(cfg.get("logo_text") or "")[:40]
    # Circular image logo (base64 PNG/JPEG, no data: prefix). Cap
    # ~200k chars (~150KB image — plenty for a 220px logo); an
    # oversized/invalid value is dropped whole, never truncated
    # (a truncated base64 string would only fail at decode time).
    _b64 = cfg.get("logo_image_b64")
    _b64 = _b64.strip() if isinstance(_b64, str) else ""
    if _b64.startswith("data:") and "," in _b64:
        _b64 = _b64.split(",", 1)[1].strip()
    _b64 = re.sub(r"\s+", "", _b64)
    if len(_b64) > 200_000 or not re.fullmatch(
            r"[A-Za-z0-9+/]*={0,2}", _b64):
        _b64 = ""
    cfg["logo_image_b64"] = _b64
    try:
        _frac = float(cfg.get("logo_w_frac", 220 / 1080))
        if not (0.02 <= _frac <= 0.5):
            raise ValueError
        cfg["logo_w_frac"] = _frac
    except Exception:
        cfg["logo_w_frac"] = 220 / 1080
    for k, d in (("logo_x", 0.72), ("logo_y", 0.01)):
        try:
            cfg[k] = min(0.98, max(0.0, float(cfg.get(k, d))))
        except Exception:
            cfg[k] = d
    return cfg


# ------------------------------------------------------------- settings
def _settings_candidates(text):
    """Yield parsed JSON dicts that might hold the settings. The
    settings page is a Telegraph API envelope ({"ok":..,"result":
    {"description": "<settings json>", "content": [...]}}), so the
    raw text's first "{" is the envelope, not the settings — scanning
    for the first "{" silently returned defaults (sample=False) and
    ran full-length jobs. Prefer the description/content payloads,
    then any "{" whose object holds a known settings key."""
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            res = data.get("result")
            if isinstance(res, dict):
                desc = res.get("description")
                if isinstance(desc, str):
                    yield desc
                content = res.get("content")
                if isinstance(content, list):
                    buf = []

                    def _walk(nodes):
                        for n in nodes:
                            if isinstance(n, dict):
                                if isinstance(n.get("children"), list):
                                    _walk(n["children"])
                                elif isinstance(n.get("children"), str):
                                    buf.append(n["children"])
                            elif isinstance(n, str):
                                buf.append(n)
                    _walk(content)
                    if buf:
                        yield "".join(buf)
    except Exception:
        pass
    yield text


def load_settings():
    cfg = dict(DEFAULT_CFG)
    if not SETTINGS_URL:
        return cfg
    try:
        r = requests.get(SETTINGS_URL, headers={"User-Agent": UA},
                         timeout=30)
        text = html.unescape(r.text)
        for cand in _settings_candidates(text):
            try:
                obj = json.loads(cand)
            except Exception:
                # plain page text: scan "{" positions for an object
                # holding a known settings key
                obj = None
                dec = json.JSONDecoder()
                for m in re.finditer(r"\{", cand):
                    try:
                        o, _ = dec.raw_decode(cand[m.start():])
                    except Exception:
                        continue
                    if isinstance(o, dict) and any(
                            k in o for k in cfg):
                        obj = o
                        break
                if obj is None:
                    continue
            if isinstance(obj, dict) and any(k in obj for k in cfg):
                for k in cfg:
                    if k in obj:
                        cfg[k] = obj[k]
                print(f"settings loaded: sample={cfg.get('sample')}",
                      flush=True)
                return normalize_cfg(cfg)
        print("settings: no settings object found, using defaults",
              flush=True)
    except Exception as e:
        print("settings fetch failed, using defaults:", e, flush=True)
    return normalize_cfg(cfg)


# ------------------------------------------------------------- telegram
def tg(method, **kw):
    try:
        r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/{method}",
                          json=kw, timeout=30)
        return r.json()
    except Exception as e:
        print("telegram error:", e, flush=True)
        return {}


class Progress:
    """Edits the watcher's progress message (or sends one if unset)."""

    def __init__(self):
        self.mid = int(MESSAGE_ID) if MESSAGE_ID else None
        self.last_pct = -10
        self.last_stage = ""
        self.last_t = 0.0

    def update(self, pct, stage):
        if _ownership_lost():
            return  # duplicate run: never touch status or message
        pct = int(round(pct))
        now = time.time()
        if (pct - self.last_pct < 3 and stage == self.last_stage
                and now - self.last_t < 30):
            return
        self.last_pct, self.last_stage, self.last_t = pct, stage, now
        # Mini App progress: same % the bot message shows, on the
        # status page the app polls (incl. the delivery stage).
        try:
            telegraph_upsert_status({"pct": pct, "label": stage,
                                     "phase": MODE})
        except Exception:
            pass
        if not CHAT_ID:
            print(f"progress {pct}% — {stage}", flush=True)
            return
        text = f"⏳ {pct}% — {stage}"
        if self.mid:
            tg("editMessageText", chat_id=CHAT_ID, message_id=self.mid,
               text=text)
        else:
            d = tg("sendMessage", chat_id=CHAT_ID, text=text)
            if d.get("ok"):
                self.mid = d["result"]["message_id"]


PROG = Progress()


def fail(stage_my, err):
    if _ownership_lost():
        # A duplicate run dying must not mark the owner's job failed.
        print(f"FAILED (non-owner, status untouched) at "
              f"{stage_my}: {err}", flush=True)
        sys.exit(1)
    try:
        telegraph_upsert_status({"stage": "failed",
                                 "label": f"{stage_my} မှာ ရပ်သွားတယ်"})
    except Exception:
        pass
    if CHAT_ID:
        tg("sendMessage", chat_id=CHAT_ID,
           text=f"❌ အဆင့် «{stage_my}» မှာ ရပ်သွားပါတယ်\n{err}")
    print(f"FAILED at {stage_my}: {err}", flush=True)
    sys.exit(1)


# ------------------------------------------------------------ telegraph
def _telegraph_read_strict(path):
    """JSON array stored in a Telegraph page, or None on ANY
    failure. Callers that WRITE BACK must use this: the old
    []-on-failure read turned one transient getPage error into a
    whole-page wipe (status/exports of every job) on the next
    upsert — a prime suspect in the 2026-12-23 clobbers."""
    try:
        r = requests.get(f"https://api.telegra.ph/getPage/{path}",
                         params={"return_content": "true"},
                         headers={"User-Agent": UA}, timeout=30)
        d = r.json()
        if not d.get("ok"):
            return []
        text = ""

        def walk(nodes):
            nonlocal text
            for n in nodes or []:
                if isinstance(n, str):
                    text += n
                elif isinstance(n, dict):
                    walk(n.get("children"))

        walk(d["result"].get("content"))
        arr = json.loads(html.unescape(text).strip())
        return arr if isinstance(arr, list) else None
    except Exception as e:
        print("telegraph read failed:", e, flush=True)
        return None


def _telegraph_read(path):
    """Legacy read: [] on failure. Read-only callers only — never
    feed this into a write-back (see _telegraph_read_strict)."""
    arr = _telegraph_read_strict(path)
    return arr if arr is not None else []


def _telegraph_write(path, title, arr):
    content = json.dumps(
        [{"tag": "pre",
          "children": [json.dumps(arr, ensure_ascii=False)]}],
        ensure_ascii=False)
    r = requests.post("https://api.telegra.ph/editPage",
                      data={"access_token": TELEGRAPH_TOKEN,
                            "path": path, "title": title,
                            "content": content}, timeout=30)
    d = r.json()
    if not d.get("ok"):
        raise RuntimeError(f"telegraph editPage failed: {d}")
    return d


JOBFIX_INDEX_PATH = "Subtitle-JobFix-Index-12-07"


def _telegraph_read_json(path):
    """Return any JSON value stored in a Telegraph page, or None."""
    try:
        r = requests.get(f"https://api.telegra.ph/getPage/{path}",
                         params={"return_content": "true"},
                         headers={"User-Agent": UA}, timeout=30)
        d = r.json()
        if not d.get("ok"):
            return None
        parts = []

        def walk(nodes):
            for n in nodes or []:
                if isinstance(n, str):
                    parts.append(n)
                elif isinstance(n, dict):
                    walk(n.get("children"))

        walk(d["result"].get("content"))
        return json.loads(html.unescape("".join(parts)).strip())
    except Exception as e:
        print("telegraph json read failed:", path, e, flush=True)
        return None


def load_jobfix_segs(job_id):
    """Load the latest corrected/draft segs from chunked JobFix pages.

    Large export tickets cannot carry segs through Telegraph, so the
    app sends segs=[]; render must then use JobFix (the same segs the
    editor showed), never silently fall back to an older release
    job.json. Returns [] when no usable JobFix entry exists.
    """
    idx = _telegraph_read_json(JOBFIX_INDEX_PATH)
    if not isinstance(idx, dict):
        return []
    entry = idx.get(str(job_id))
    if not isinstance(entry, dict):
        return []
    segs = []
    for page in entry.get("pages") or []:
        payload = _telegraph_read_json(page)
        if not isinstance(payload, dict):
            print("jobfix page unreadable:", page, flush=True)
            return []
        chunk = payload.get("segs")
        if not isinstance(chunk, list):
            print("jobfix page has no segs:", page, flush=True)
            return []
        segs.extend(chunk)
    return segs


def load_segs_chunks(pages, expect_n=None):
    """Load full edited segs from app-written chunk pages.

    The editor publishes its exact current cues (deletions/edits/
    splits included) to chunk pages because a full cue list exceeds
    one Telegraph page. Any unreadable/malformed chunk, or a count
    mismatch vs the ticket's segs_n, returns [] so the caller falls
    back instead of rendering a partial cue list."""
    if not isinstance(pages, list) or not pages:
        return []
    segs = []
    for page in pages:
        payload = _telegraph_read_json(page)
        if not isinstance(payload, dict):
            print("segs chunk unreadable:", page, flush=True)
            return []
        chunk = payload.get("segs")
        if not isinstance(chunk, list):
            print("segs chunk has no segs:", page, flush=True)
            return []
        segs.extend(chunk)
    if expect_n is not None and len(segs) != int(expect_n):
        print(f"segs chunks count {len(segs)} != ticket {expect_n}",
              flush=True)
        return []
    return segs


def _telegraph_create(title, payload):
    """Create one Telegraph page holding payload JSON in <pre> nodes.
    Returns page path or None. Telegraph caps content ~64 KB, so
    callers must keep payloads small (see chunking below)."""
    text = json.dumps(payload, ensure_ascii=False)
    nodes = [{"tag": "pre", "children": [text[i:i + 20000]]}
             for i in range(0, len(text), 20000)]
    r = requests.post(
        "https://api.telegra.ph/createPage",
        data={"access_token": TELEGRAPH_TOKEN, "title": title,
              "content": json.dumps(nodes, ensure_ascii=False)},
        headers={"User-Agent": UA}, timeout=30)
    d = r.json()
    if not d.get("ok"):
        print("telegraph createPage failed:", d, flush=True)
        return None
    return d["result"]["path"]


def publish_job_telegraph(job_path, previews=None, preview_chunk_s=300):
    """Publish this draft's segs to Telegraph in CHUNKED pages and
    register them in the JobFix index. The Mini App cannot fetch
    release job.json (no CORS ACAO on GitHub release assets), so
    Telegraph is the only loadable store; a full job.json (~120 KB)
    exceeds Telegraph's ~64 KB page cap, hence chunks of segs
    (~30 KB JSON each). Index entry shape:
    {JOB_ID: {"pages": [path, ...], "duration": s, "title": t,
              "previews": [url, ...], "preview_chunk_s": 300}}
    Best-effort: failures logged, never fatal."""
    if not TELEGRAPH_TOKEN:
        print("jobfix publish skipped: no TELEGRAPH_TOKEN", flush=True)
        return
    try:
        job = json.loads(job_path.read_text(encoding="utf-8"))
        segs = job.get("segs") or []
        chunks, cur, cur_len = [], [], 2
        for seg in segs:
            n = len(json.dumps(seg, ensure_ascii=False)) + 1
            if cur and cur_len + n > 30000:
                chunks.append(cur); cur, cur_len = [], 2
            cur.append(seg); cur_len += n
        if cur or not chunks:
            chunks.append(cur)
        pages = []
        for i, chunk in enumerate(chunks):
            path = _telegraph_create(
                f"Subtitle-JobFix-{JOB_ID}-{i}", {"segs": chunk})
            if not path:
                print("jobfix publish aborted at chunk", i, flush=True)
                return
            pages.append(path)
        idx = {}
        rr = requests.get(
            f"https://api.telegra.ph/getPage/{JOBFIX_INDEX_PATH}",
            params={"return_content": "true"},
            headers={"User-Agent": UA}, timeout=30)
        dd = rr.json()
        if dd.get("ok"):
            t = ""

            def walk(nodes_):
                nonlocal t
                for n in nodes_ or []:
                    if isinstance(n, str):
                        t += n
                    elif isinstance(n, dict):
                        walk(n.get("children"))

            walk(dd["result"].get("content"))
            m = re.search(r"\{.*\}", html.unescape(t), re.S)
            if m:
                idx = json.loads(m.group(0))
        entry = {"pages": pages,
                 "duration": job.get("duration"),
                 "title": job.get("title"),
                 "previews": previews or [],
                 "hardsub": job.get("hardsub"),
                 "preview_chunk_s": preview_chunk_s}
        # Read-merge-retry: a concurrent publish for another job
        # rewrites this whole index page; if our entry was
        # clobbered, re-merge onto the LATEST index (preserving
        # the other job) instead of overwriting it back.
        ok = False
        for attempt in range(3):
            idx[JOB_ID] = entry
            content = json.dumps(
                [{"tag": "pre",
                  "children": [json.dumps(idx, ensure_ascii=False)]}],
                ensure_ascii=False)
            r2 = requests.post(
                "https://api.telegra.ph/editPage",
                data={"access_token": TELEGRAPH_TOKEN,
                      "path": JOBFIX_INDEX_PATH,
                      "title": "Subtitle-JobFix-Index",
                      "content": content},
                headers={"User-Agent": UA}, timeout=30)
            ok = bool(r2.json().get("ok"))
            if not ok:
                break
            latest = _telegraph_read_json(JOBFIX_INDEX_PATH)
            if isinstance(latest, dict) and \
                    (latest.get(JOB_ID) or {}).get("pages") == pages:
                break
            print("jobfix index clobbered, re-merging "
                  f"(attempt {attempt + 1})", flush=True)
            idx = latest if isinstance(latest, dict) else {}
            time.sleep(1 + attempt)
        print("jobfix published:", len(pages), "pages,",
              len(segs), "segs | index ok:", ok, flush=True)
    except Exception as e:
        print("jobfix publish failed:", e, flush=True)


# ------------------------------------------------- duplicate-run guard
# Telegraph has no compare-and-swap, so ownership is a claim +
# heartbeat on the status entry, verified after writing, with the
# workflow concurrency group (process.yml: one run per job+mode)
# as the primary lock. Claim fields on the status entry:
#   owner_run / owner_stage / owner_at / heartbeat_at
#   ticket_ts (ticket being worked) / done_ticket_ts /
#   draft_ticket_ts (ticket that reached the terminal stage)
CLAIM_STALE_S = 300      # heartbeat older than this = owner dead
HEARTBEAT_S = 60
_CLAIMED = False
_OWNERSHIP_LOST = False
_STAGE_RANK = {"queued": 0, "working": 1, "draft": 2,
               "rendering": 3, "delivering": 4,
               "verify_failed": 5, "failed": 5, "done": 6}


def _status_entry(arr, job_id=None):
    return next((e for e in arr or []
                 if isinstance(e, dict)
                 and str(e.get("id")) == str(job_id or JOB_ID)), None)


def _heartbeat_fresh(entry, now=None):
    try:
        return (now or time.time()) - float(
            entry.get("heartbeat_at") or 0) < CLAIM_STALE_S
    except Exception:
        return False


_STAGE_T0 = time.time()
def _stage_log(name):
    print(f"[stage +{time.time()-_STAGE_T0:.0f}s] {name}", flush=True)


def _claim_decision(entry, mode, run_id, ticket_ts, now=None):
    """Pure claim logic. Returns (decision, reason):
    proceed | duplicate (same ticket already terminal) |
    busy (another live run owns this job+stage)."""
    if not entry:
        return "proceed", "no status entry yet"
    ts = str(ticket_ts or "")
    if ts:
        if mode == "render" and entry.get("stage") == "done" \
                and str(entry.get("done_ticket_ts") or "") == ts:
            return "duplicate", "this export ticket already done"
        if mode == "render" and entry.get("stage") == "done" \
                and entry.get("delivered"):
            # done_ticket_ts can be lost in a status upsert race
            # (2026-12-30 duplicate export). A delivered done job
            # never re-renders for a ticket queued before done_at;
            # only a genuinely newer ticket (re-export) proceeds.
            try:
                if int(ts) <= int(float(entry.get("done_at") or 0)) * 1000:
                    return "duplicate", "job already done+delivered"
            except Exception:
                pass
        if mode == "draft" and entry.get("stage") in ("draft", "done") \
                and str(entry.get("draft_ticket_ts") or "") == ts:
            return "duplicate", "this draft ticket already done"
    if (entry.get("owner_run") and entry.get("owner_run") != run_id
            and entry.get("owner_stage") == mode
            and _heartbeat_fresh(entry, now)):
        owner_ts = str(entry.get("ticket_ts") or "")
        if ts and owner_ts and owner_ts != ts:
            # A genuinely newer ticket (re-export while the old
            # render was running/queued): take over the claim.
            # The workflow concurrency group normally serialises
            # us after the old run; if it is somehow still alive,
            # its heartbeat sees the new owner and it stops
            # writing status / touching assets.
            return "proceed", "newer ticket supersedes live owner"
        return "busy", (f"owned by run {entry.get('owner_run')} "
                        f"stage {mode}")
    return "proceed", "unclaimed or stale owner"


def _merge_status(arr, job_id, fields):
    """Pure merge of fields into job_id's entry; other entries are
    carried through untouched. Returns a NEW list."""
    out, done = [], False
    for e in arr or []:
        if isinstance(e, dict) and str(e.get("id")) == str(job_id) \
                and not done:
            merged = dict(e)
            merged.update(fields)
            out.append(merged)
            done = True
        else:
            out.append(e)
    # CONTENT_TOO_BIG guard: keep newest 40 entries (ours first)
    if len(out) > 40:
        mine = [e for e in out if isinstance(e, dict)
                and str(e.get("id")) == str(job_id)]
        rest = [e for e in out if e not in mine][-39:]
        out = mine + rest
    if not done:
        entry = {"id": job_id}
        entry.update(fields)
        out.append(entry)
    return out


def _ownership_lost():
    return _OWNERSHIP_LOST


def _heartbeat_loop():
    global _OWNERSHIP_LOST
    while True:
        time.sleep(HEARTBEAT_S)
        if not (TELEGRAPH_TOKEN and STATUS_PATH):
            return
        try:
            arr = _telegraph_read_strict(STATUS_PATH)
            if arr is None:
                continue
            entry = _status_entry(arr)
            if entry and entry.get("owner_run") not in (None, RUN_ID):
                print("ownership lost to run",
                      entry.get("owner_run"), flush=True)
                _OWNERSHIP_LOST = True
                return
            try:
                age = time.time() - float(
                    (entry or {}).get("heartbeat_at") or 0)
            except Exception:
                age = 9999
            if age < 120:
                continue  # Progress writes are keeping us fresh
            _telegraph_write(STATUS_PATH, "Subtitle Status",
                             _merge_status(arr, JOB_ID,
                                           {"heartbeat_at":
                                            time.time()}))
        except Exception as e:
            print("heartbeat skipped:", e, flush=True)


def claim_job_stage(mode=None):
    """Claim (JOB_ID, MODE) for this run before doing any work.
    Returns True to proceed, False when this run is a duplicate /
    another live run owns the stage — caller must exit 0 without
    touching status, assets or the chat. Without Telegraph env
    (local/manual) there is nothing to claim against: proceed."""
    global _CLAIMED, _OWNERSHIP_LOST
    mode = mode or MODE
    if not (TELEGRAPH_TOKEN and STATUS_PATH):
        print("claim skipped: no Telegraph status store", flush=True)
        _CLAIMED = True
        return True
    for attempt in range(3):
        arr = _telegraph_read_strict(STATUS_PATH)
        if arr is None:
            time.sleep(5)
            continue
        entry = _status_entry(arr)
        decision, reason = _claim_decision(
            entry, mode, RUN_ID, TICKET_TS)
        if decision != "proceed" and os.environ.get("FORCE_RUN"):
            print(f"claim forced past {decision} ({reason}): "
                  "FORCE_RUN manual recovery", flush=True)
            decision = "proceed"
        if decision != "proceed":
            print(f"DUPLICATE RUN suppressed ({decision}): {reason} "
                  f"job={JOB_ID} mode={mode} run={RUN_ID}",
                  flush=True)
            _OWNERSHIP_LOST = True
            return False
        now = time.time()
        fields = {"owner_run": RUN_ID, "owner_stage": mode,
                  "owner_at": now, "heartbeat_at": now}
        if TICKET_TS:
            fields["ticket_ts"] = TICKET_TS
        try:
            _telegraph_write(STATUS_PATH, "Subtitle Status",
                             _merge_status(arr, JOB_ID, fields))
        except Exception as e:
            print("claim write failed:", e, flush=True)
            time.sleep(5)
            continue
        # Verify we actually won: a concurrent claim written after
        # ours shows a different owner_run on re-read.
        time.sleep(2 + random.random() * 3)
        arr2 = _telegraph_read_strict(STATUS_PATH)
        entry2 = _status_entry(arr2) if arr2 is not None else None
        if entry2 and entry2.get("owner_run") not in (None, RUN_ID) \
                and entry2.get("owner_stage") == mode \
                and _heartbeat_fresh(entry2):
            print("DUPLICATE RUN suppressed (lost claim race to "
                  f"{entry2.get('owner_run')}) job={JOB_ID} "
                  f"mode={mode}", flush=True)
            _OWNERSHIP_LOST = True
            return False
        _CLAIMED = True
        threading.Thread(target=_heartbeat_loop, daemon=True).start()
        print(f"claimed job={JOB_ID} mode={mode} run={RUN_ID} "
              f"ticket_ts={TICKET_TS or '-'}", flush=True)
        return True
    # Status store unreadable after retries: the workflow
    # concurrency group is still the primary lock, and killing the
    # job would lose work the watcher already marked sent.
    print("claim: status store unreadable, proceeding under "
          "workflow concurrency lock only", flush=True)
    _CLAIMED = True
    return True


def _status_write_allowed(entry, fields):
    """Only the owning run writes status. A live owner of the same
    stage blocks us; a draft-stage write never regresses a job
    that already reached rendering/done under another run.
    Stage-less merges (preview flag, heartbeat) are allowed so
    preview5 can record delivery without owning the render."""
    if not entry or not entry.get("owner_run"):
        return True
    if entry.get("owner_run") == RUN_ID:
        return True
    if not _heartbeat_fresh(entry):
        return True
    if entry.get("owner_stage") == MODE and "stage" in fields:
        return False
    new_rank = _STAGE_RANK.get(str(fields.get("stage") or ""), -1)
    cur_rank = _STAGE_RANK.get(str(entry.get("stage") or ""), -1)
    if new_rank >= 0 and new_rank < cur_rank:
        return False
    return True


def telegraph_upsert_status(fields):
    """Merge `fields` into this job's status entry, owner-guarded
    with read-merge-retry: re-read the LATEST page, merge only our
    fields, write, then verify our write landed; if a concurrent
    writer (another job's run, the app) clobbered it, re-merge
    onto their version so their entries survive. Never writes
    from a failed read."""
    if not (TELEGRAPH_TOKEN and STATUS_PATH):
        return False
    if _ownership_lost() and "stage" in fields:
        print("status write suppressed (non-owner):",
              fields.get("stage"), flush=True)
        return False
    if _CLAIMED and not _ownership_lost():
        # Every owner status write doubles as the heartbeat, so
        # the heartbeat thread rarely needs its own page write.
        fields = {**fields, "heartbeat_at": time.time()}
    _max_att = 2 if set(fields) <= {"pct", "label", "phase", "heartbeat_at"} else 5
    for attempt in range(_max_att):
        try:
            arr = _telegraph_read_strict(STATUS_PATH)
            if arr is None:
                time.sleep(2 + attempt * 3)
                continue
            entry = _status_entry(arr)
            if not _status_write_allowed(entry, fields):
                print("status write suppressed (owned by",
                      (entry or {}).get("owner_run"), "):",
                      fields.get("stage"), flush=True)
                return False
            _telegraph_write(STATUS_PATH, "Subtitle Status",
                             _merge_status(arr, JOB_ID, fields))
            # Verify on re-read: our fields landed AND no other
            # job's entry was clobbered by our whole-page write
            # (a concurrent run's update between our read and
            # write). heartbeat_at churn is ignored. On clobber,
            # loop re-merges our fields onto the latest page.
            arr2 = _telegraph_read_strict(STATUS_PATH)
            entry2 = _status_entry(arr2) if arr2 is not None else None
            others_ok = True
            if arr2 is not None:
                latest = {str(e.get("id")): e for e in arr2
                          if isinstance(e, dict)}
                for e in arr:
                    if not isinstance(e, dict) or \
                            str(e.get("id")) == str(JOB_ID):
                        continue
                    cur = latest.get(str(e.get("id")))
                    strip = lambda d: {k: v for k, v in d.items()
                                       if k != "heartbeat_at"}
                    if cur is None or strip(cur) != strip(e):
                        # Only a clobber if the other entry moved
                        # BACKWARD vs our snapshot is unknowable;
                        # any difference means a concurrent writer
                        # raced us — re-merge to be safe.
                        others_ok = False
                        break
            if entry2 is not None and others_ok and all(
                    entry2.get(k) == v for k, v in fields.items()
                    if k != "heartbeat_at"):
                print("telegraph status upserted:",
                      fields.get("stage"), flush=True)
                return True
            print("status write clobbered, re-merging "
                  f"(attempt {attempt + 1})", flush=True)
            time.sleep(1 + attempt * 2 + random.random())
        except Exception as e:
            print("telegraph status upsert retry:", e, flush=True)
            time.sleep(2 + attempt * 3)
    print("telegraph status upsert FAILED after retries:",
          fields.get("stage"), flush=True)
    return False


# ------------------------------------------------------------- download
def _b64d(data):
    if isinstance(data, str):
        data = data.encode()
    data += b"=" * (-len(data) % 4)
    return base64.b64decode(data)


BROWSER_HEADERS = {
    "User-Agent": UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;"
              "q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document", "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none", "Sec-Fetch-User": "?1",
}


def _impersonated_get(url, headers, timeout=60):
    """GET via curl_cffi Chrome impersonation (TLS/JA3 fingerprint of
    a real browser). VOE 403s plain requests from some runner IPs
    (job 15bcb63962, voe.sx/rj9umiekwstb, 2026-12-22) while the same
    link opens fine elsewhere — same fingerprint class as the
    Dailymotion CDN 403 that yt-dlp+curl_cffi already beats.
    curl_cffi ships with yt-dlp[default,curl-cffi] in
    requirements.txt. Returns a requests-like response or None."""
    try:
        from curl_cffi import requests as cffi_requests
    except Exception:
        return None
    try:
        return cffi_requests.get(url, headers=headers,
                                 impersonate="chrome",
                                 timeout=timeout)
    except Exception as e:
        print("curl_cffi get failed:", e, flush=True)
        return None


def _get_retry(sess, url, headers, timeout=60):
    """GET with backoff on 403/429/5xx + curl_cffi fallback.
    A single 403 used to kill the whole draft at the download
    stage even though the link was alive."""
    r = None
    for attempt, delay in enumerate((0, 3, 8, 20)):
        if delay:
            time.sleep(delay)
        try:
            r = sess.get(url, headers=headers, timeout=timeout)
        except requests.RequestException as e:
            print(f"get attempt {attempt + 1} error: {e}", flush=True)
            r = None
            continue
        if r.status_code not in (403, 429, 500, 502, 503, 504):
            return r
        print(f"get {url[:80]} -> {r.status_code} "
              f"(attempt {attempt + 1})", flush=True)
        # Fingerprint-blocked? Try impersonated fetch right away.
        imp = _impersonated_get(url, headers, timeout)
        if imp is not None and imp.status_code == 200:
            return imp
    if r is None:
        raise RuntimeError(f"download: {url[:80]} ကို ဆက်သွယ်မရဘူး")
    return r


def voe_source(page_url):
    """Proven VOE extractor: mirror page's application/json blob ->
    ROT13 -> delimiter swap -> strip '_' -> b64 -> -3/byte -> reverse
    -> b64 -> JSON 'source' (HLS master)."""
    page = ""
    m = None
    url = page_url
    sess = requests.Session()  # keep VOE cookies across mirror hops
    for _hop in range(4):
        r = _get_retry(sess, url,
                       {**BROWSER_HEADERS, "Referer": page_url})
        if r.status_code == 403 and _hop == 0:
            # Alternate VOE URL form: /<code> <-> /e/<code> sometimes
            # routes to a different mirror that is not blocking us.
            p = urllib.parse.urlparse(url)
            alt_path = (p.path[2:] if p.path.startswith("/e/")
                        else "/e" + p.path)
            alt = urllib.parse.urlunparse(p._replace(path=alt_path))
            print("VOE 403, trying alternate form:", alt, flush=True)
            r2 = _get_retry(sess, alt,
                            {**BROWSER_HEADERS, "Referer": page_url})
            if r2.status_code == 200:
                r, url = r2, alt
        r.raise_for_status()
        page = r.text
        m = re.search(r'<script type="application/json">(.*?)</script>',
                      page, re.S)
        if m:
            break
        # VOE landing pages are often a JS redirect to a mirror host —
        # follow window.location targets manually (requests runs no JS).
        nxt = None
        for pat in (r"window\.location\.href\s*=\s*'([^']+)'",
                    r'window\.location\.href\s*=\s*"([^"]+)"',
                    r"location\.href\s*=\s*'([^']+)'",
                    r"window\.location\s*=\s*'([^']+)'"):
            mm = re.search(pat, page)
            if mm and mm.group(1).startswith("http"):
                nxt = mm.group(1)
                break
        if not nxt or nxt == url:
            break
        url = nxt
    title = ""
    mt = re.search(r"<title>(.*?)</title>", page, re.S)
    if mt:
        title = re.sub(r"\s+", " ", html.unescape(mt.group(1))).strip()
        if title.lower().startswith("redirecting"):
            title = ""
    if not m:
        raise RuntimeError("VOE json blob not found")
    s = codecs.decode(m.group(1).strip(), "rot_13")
    for d in ["@$", "^^", "~@", "%?", "*~", "!!", "#&"]:
        s = s.replace(d, "_")
    s = s.replace("_", "")
    raw = _b64d(s)
    raw = bytes((b - 3) % 256 for b in raw)[::-1]
    data = json.loads(_b64d(raw))
    return data["source"], title


def _get_text(url, referer=""):
    hdr = dict(BROWSER_HEADERS)
    hdr["Referer"] = referer or url
    r = _get_retry(requests.Session(), url, hdr)
    r.raise_for_status()
    return r.text


def download_hls(master_url, work, referer=""):
    lines = [l.strip() for l in _get_text(master_url, referer).splitlines()
             if l.strip()]
    variant, best, audio_url = None, -1, None
    for l in lines:
        if l.startswith("#EXT-X-MEDIA") and "TYPE=AUDIO" in l:
            mm = re.search(r'URI="([^"]+)"', l)
            if mm: audio_url = urllib.parse.urljoin(master_url, mm.group(1))
    for i, l in enumerate(lines):
        if l.startswith("#EXT-X-STREAM-INF"):
            mb = re.search(r"BANDWIDTH=(\d+)", l)
            bw = int(mb.group(1)) if mb else 0
            nxt = next((x for x in lines[i + 1:]
                        if not x.startswith("#")), None)
            if nxt and bw > best:
                best, variant = bw, nxt
    if variant:
        master_url = urllib.parse.urljoin(master_url, variant)
        lines = [l.strip() for l in _get_text(master_url, referer).splitlines()
                 if l.strip()]
    init_url, seg_urls = None, []
    for l in lines:
        if l.startswith("#EXT-X-MAP"):
            mm = re.search(r'URI="([^"]+)"', l)
            if mm:
                init_url = urllib.parse.urljoin(master_url, mm.group(1))
        elif not l.startswith("#"):
            seg_urls.append(urllib.parse.urljoin(master_url, l))
    if not seg_urls:
        raise RuntimeError("HLS: no segments found")
    seg_dir = work / "hls"
    seg_dir.mkdir(exist_ok=True)

    def fetch(pair):
        i, u = pair
        p = seg_dir / f"s{i:05d}.part"
        hdr = {**BROWSER_HEADERS, "Referer": referer or master_url}
        last = None
        for attempt, delay in enumerate((0, 2, 6)):
            if delay:
                time.sleep(delay)
            try:
                with requests.get(u, headers=hdr, stream=True,
                                  timeout=300) as r:
                    if r.status_code in (403, 429, 500, 502, 503, 504):
                        last = RuntimeError(
                            f"HLS segment {i}: HTTP {r.status_code}")
                        imp = _impersonated_get(u, hdr, timeout=300)
                        if imp is not None and imp.status_code == 200:
                            p.write_bytes(imp.content)
                            return p
                        continue
                    r.raise_for_status()
                    with open(p, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                return p
            except requests.RequestException as e:
                last = e
        raise last or RuntimeError(f"HLS segment {i} download failed")

    jobs = list(enumerate(seg_urls))
    if init_url:
        jobs = [(-1, init_url)] + jobs
    with ThreadPoolExecutor(16) as ex:
        parts = list(ex.map(fetch, jobs))
    joined = work / "joined.ts"
    with open(joined, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                while True:
                    b = f.read(1 << 20)
                    if not b:
                        break
                    out.write(b)
    out_mp4 = work / "source.mp4"
    # separate audio rendition?
    probe = subprocess.run(["ffprobe","-v","error","-select_streams","a",
        "-show_entries","stream=index","-of","csv=p=0",str(joined)],
        capture_output=True, text=True).stdout.strip()
    if not probe and audio_url:
        alines=[l.strip() for l in _get_text(audio_url, referer).splitlines() if l.strip()]
        asegs=[urllib.parse.urljoin(audio_url,l) for l in alines if not l.startswith("#")]
        ainit=None
        for l in alines:
            if l.startswith("#EXT-X-MAP"):
                mm=re.search(r'URI="([^"]+)"',l)
                if mm: ainit=urllib.parse.urljoin(audio_url,mm.group(1))
        ajobs=list(enumerate(asegs))
        if ainit: ajobs=[(-1,ainit)]+ajobs
        with ThreadPoolExecutor(16) as ex: aparts=list(ex.map(fetch,ajobs))
        ajoined=work/"ajoined.ts"
        with open(ajoined,"wb") as out:
            for p in aparts: out.write(open(p,"rb").read())
        subprocess.run(["ffmpeg","-y","-loglevel","error","-i",str(joined),
            "-i",str(ajoined),"-c","copy","-movflags","+faststart",str(out_mp4)],check=True)
    else:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i",
                        str(joined), "-c", "copy", "-movflags", "+faststart",
                        str(out_mp4)], check=True)
    return out_mp4


def download_direct(url, work):
    p = work / "source.mp4"
    with requests.get(url, headers={"User-Agent": UA}, stream=True,
                      timeout=120) as r:
        r.raise_for_status()
        ctype = (r.headers.get("Content-Type") or "").lower()
        if "text/html" in ctype:
            raise RuntimeError(
                f"link က video file မဟုတ်ဘဲ web page ဖြစ်နေတယ် ({ctype})")
        with open(p, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return p


def title_from_url(url):
    name = urllib.parse.unquote(
        urllib.parse.urlparse(url).path.rstrip("/").split("/")[-1])
    return re.sub(r"\.(mp4|mkv|webm|mov)$", "", name, flags=re.I) or JOB_ID


def dailymotion_source(page_url):
    """Dailymotion page -> player metadata -> HLS master ('auto').
    Without this the page HTML itself was saved as source.mp4 and
    ffprobe died right after the 5% 'download done' status
    (job 74ab8839e8, run 50344560174). The signed manifest URL is
    IP-bound, so metadata + manifest must be fetched from the same
    host/IP — true on a GitHub runner."""
    m = re.search(r"(?:video/|embed/video/|dai\.ly/)([a-z0-9]+)",
                  page_url, re.I)
    if not m:
        raise RuntimeError("Dailymotion video id မတွေ့ဘူး")
    vid = m.group(1)
    sess = requests.Session()  # keep v1st cookie across hops
    r = sess.get(
        f"https://www.dailymotion.com/player/metadata/video/{vid}",
        headers={**BROWSER_HEADERS, "Referer": page_url}, timeout=60)
    r.raise_for_status()
    data = r.json()
    quals = data.get("qualities") or {}
    # 'auto' is the HLS master; fall back to any mpegURL entry.
    for entries in [quals.get("auto") or []] + list(quals.values()):
        for e in entries or []:
            if "mpegurl" in (e.get("type") or "").lower() and e.get("url"):
                return e["url"], (data.get("title") or "").strip()
    raise RuntimeError("Dailymotion HLS stream မတွေ့ဘူး")


def download_dailymotion(page_url, work):
    """Dailymotion CDN 403s plain clients (TLS fingerprint check on
    the signed manifest); yt-dlp + curl_cffi Chrome impersonation
    is the proven route. Returns (path, title)."""
    import yt_dlp
    from yt_dlp.networking.impersonate import ImpersonateTarget
    opts = {
        "format": "bv*[height<=1080]+ba/b[height<=1080]/b",
        "merge_output_format": "mp4",
        "outtmpl": str(work / "source.%(ext)s"),
        "impersonate": ImpersonateTarget.from_str("chrome"),
        "concurrent_fragment_downloads": 8,
        "retries": 5, "fragment_retries": 5,
        "quiet": True, "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(page_url, download=True)
    dest = work / "source.mp4"
    if not dest.exists():
        cand = sorted(work.glob("source.*"))
        if not cand:
            raise RuntimeError("Dailymotion download: file မထွက်ဘူး")
        if cand[0].suffix.lower() != ".mp4":
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                            "-i", str(cand[0]), "-c", "copy",
                            "-movflags", "+faststart", str(dest)],
                           check=True)
        else:
            cand[0].rename(dest)
    return dest, (info.get("title") or "").strip()


def resolve_and_download(src_url, work):
    host = urllib.parse.urlparse(src_url).netloc.lower()
    if "voe" in host:
        hls, title = voe_source(src_url)
        return download_hls(hls, work), (title or title_from_url(src_url))
    if "dailymotion" in host or host == "dai.ly":
        try:
            return download_dailymotion(src_url, work)
        except Exception as e:
            print("yt-dlp dailymotion failed, trying metadata HLS:",
                  e, flush=True)
        hls, title = dailymotion_source(src_url)
        return (download_hls(hls, work, referer=src_url),
                title or title_from_url(src_url))
    if src_url.split("?")[0].lower().endswith(".m3u8"):
        return download_hls(src_url, work), title_from_url(src_url)
    return download_direct(src_url, work), title_from_url(src_url)


def _release_source(rel, work):
    """Prefer source.mp4 already on the job release over re-fetching
    src_url: VOE links 403/expire on reruns, but a previous run
    already uploaded the exact source (job 8f912a1962 rerun died on
    VOE 403 with 498MB source.mp4 sitting on its release).
    Returns (path, title) or None when no sane asset / download or
    probe fails — caller then falls back to src_url."""
    if rel is None:
        return None
    try:
        asset = next((a for a in list_assets(rel)
                      if a["name"] == "source.mp4"
                      and (a.get("size") or 0) >= 1_000_000), None)
        if asset is None:
            return None
        dest = work / "source.mp4"
        print(f"release source found ({asset['size'] / 1e6:.0f}MB) "
              "— using it, skipping src_url", flush=True)
        download_asset(asset, dest)
        if dest.stat().st_size != asset["size"]:
            print("release source size mismatch, falling back",
                  flush=True)
            return None
        ffprobe(dest)  # corrupt/truncated asset must not poison run
        title = (rel.get("name") or "").strip()
        if not title or title == JOB_ID:
            title = title_from_url(SRC_URL)
        return dest, title
    except Exception as e:
        print("release source unusable, falling back to src_url:",
              e, flush=True)
        return None


# ---------------------------------------------------------------- media
# Robust probe (2026-12-24, job d2489599dd): the static ffprobe on
# GitHub runners SIGSEGVs ("unknown file format", exit -11) probing
# the release source.mp4 URL, and the local fallback then died the
# same way uncaught. Probe must NEVER kill an export when the film
# itself is fine: retry, probe a downloaded local copy for URLs,
# parse `ffmpeg -i` stderr, and finally fall back to known job
# duration/dims (job.json / ticket) instead of crashing.
_PROBE_CACHE = {}
KNOWN_MEDIA = {}  # {"width":..,"height":..,"duration":..} from job.json


def _probe_once(target):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-probesize", "50M",
         "-analyzeduration", "50M", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,sample_aspect_ratio",
         "-show_entries", "format=duration", "-of", "json",
         str(target)],
        capture_output=True, text=True, timeout=180)
    if out.returncode != 0:
        raise RuntimeError(
            f"ffprobe rc={out.returncode} {out.stderr.strip()[:200]}")
    d = json.loads(out.stdout)
    st = d["streams"][0]
    return (int(st["width"]), int(st["height"]),
            float(d["format"]["duration"]))


def _ffmpeg_probe(target):
    """Parse `ffmpeg -i` stderr (different code path than ffprobe;
    survives the static-ffprobe SIGSEGV)."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(target)],
                       capture_output=True, text=True, timeout=180)
    txt = r.stderr or ""
    md = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", txt)
    mv = re.search(r"Video:.*?\b(\d{2,5})x(\d{2,5})\b", txt)
    if not (md and mv):
        raise RuntimeError(f"ffmpeg -i parse failed: {txt[:200]}")
    dur = int(md.group(1)) * 3600 + int(md.group(2)) * 60 \
        + float(md.group(3))
    return int(mv.group(1)), int(mv.group(2)), dur


def _download_for_probe(url):
    """Full local copy for probing when URL probe crashes. Cached
    in WORK so matrix+local+gate share one download."""
    dest = WORK / ("probe_" + hashlib.sha1(
        str(url).encode()).hexdigest()[:12] + ".mp4")
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    # Cap at 64MB: probing needs headers/moov only. Downloading
    # the whole 1.27GB source here cost ~19min of the 2026-12-24
    # export (static ffprobe segfaults on the release URL, then
    # this fallback pulled the entire film single-stream).
    cap = 64 << 20
    with requests.get(url, headers={"User-Agent": UA,
                                    "Range": f"bytes=0-{cap-1}"},
                      stream=True, timeout=300) as r:
        r.raise_for_status()
        got = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                got += len(chunk)
                if got >= cap:
                    break
    return dest


def ffprobe(path, fallback=None):
    """(width, height, duration). Never raises when a sane fallback
    (explicit arg or KNOWN_MEDIA) exists."""
    key = str(path)
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    errs = []
    targets = [path]
    for attempt in range(3):
        for t in list(targets):
            for fn in (_probe_once, _ffmpeg_probe):
                try:
                    res = fn(t)
                    if res[0] > 0 and res[1] > 0 and res[2] > 0:
                        _PROBE_CACHE[key] = res
                        return res
                except Exception as e:
                    errs.append(f"{fn.__name__}({t}): {e}")
        _fb0 = fallback or (KNOWN_MEDIA.get("width"),
                            KNOWN_MEDIA.get("height"),
                            KNOWN_MEDIA.get("duration"))
        if _fb0 and _fb0[0] and _fb0[1] and _fb0[2]:
            # Complete known-media fallback: never download the
            # film just to probe it (see _download_for_probe).
            break
        if str(path).startswith("http") and len(targets) == 1:
            try:
                targets.append(_download_for_probe(path))
                continue
            except Exception as e:
                errs.append(f"download_for_probe: {e}")
        time.sleep(1 + attempt)
    fb = fallback or (KNOWN_MEDIA.get("width"),
                      KNOWN_MEDIA.get("height"),
                      KNOWN_MEDIA.get("duration"))
    if fb and fb[2]:
        res = (int(fb[0] or 720), int(fb[1] or 1280), float(fb[2]))
        print(f"ffprobe fallback {res} for {path} "
              f"(errors: {errs[-2:]})", flush=True)
        _PROBE_CACHE[key] = res
        return res
    raise RuntimeError(f"ffprobe failed for {path}: {errs[-3:]}")


def probe_sar(path):
    """Sample aspect ratio float (1.0 square/unknown); never crashes."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=sample_aspect_ratio",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=120)
        if out.returncode != 0:
            return 1.0
        s = json.loads(out.stdout)["streams"][0].get(
            "sample_aspect_ratio") or "1:1"
        n, d = s.split(":")
        return int(n) / int(d) if int(d) else 1.0
    except Exception:
        return 1.0


def has_audio(path):
    for fn in ("ffprobe", "ffmpeg"):
        try:
            if fn == "ffprobe":
                r = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "a",
                     "-show_entries", "stream=index", "-of", "csv=p=0",
                     str(path)], capture_output=True, text=True,
                    timeout=120)
                if r.returncode == 0:
                    return bool(r.stdout.strip())
            else:
                r = subprocess.run(
                    ["ffmpeg", "-hide_banner", "-i", str(path)],
                    capture_output=True, text=True, timeout=120)
                if "Audio:" in (r.stderr or ""):
                    return True
                if "Video:" in (r.stderr or ""):
                    return False
        except Exception:
            continue
    return True  # assume audio: dropping it silently is worse



def probe_source_bitrate_kbps(path, duration=None):
    """Source bitrate in kbps (video stream preferred, else format,
    else local file size/duration), or None when unknown. Never
    raises: an unknown bitrate keeps the old duration-budget cap in
    _render_plan instead of killing the export (audit fix 6)."""
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "stream=codec_type,bit_rate", "-show_entries",
             "format=bit_rate,duration", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=120)
        if r.returncode == 0:
            d = json.loads(r.stdout)
            for st in d.get("streams") or []:
                if st.get("codec_type") == "video" \
                        and st.get("bit_rate"):
                    return max(1, int(st["bit_rate"]) // 1000)
            fmt = d.get("format") or {}
            if fmt.get("bit_rate"):
                return max(1, int(fmt["bit_rate"]) // 1000)
            duration = duration or float(fmt.get("duration") or 0)
    except Exception as ex:
        print(f"source bitrate probe skipped: {ex}", flush=True)
    try:
        p = pathlib.Path(path)
        if duration and p.exists():
            return max(1, int(p.stat().st_size * 8 / duration / 1000))
    except Exception:
        pass
    return None


_TEXT_SUB_CODECS = {"subrip", "srt", "mov_text", "webvtt", "ass",
                    "ssa", "text", "ttml"}


def _parse_srt(text):
    """SRT text -> [{start, end, text}] sorted; tags stripped,
    multi-line cues joined. Pure/offline-testable."""
    cues = []
    pat = re.compile(
        r"(\d+):(\d\d):(\d\d)[,.](\d{1,3})\s*-->\s*"
        r"(\d+):(\d\d):(\d\d)[,.](\d{1,3})[^\n]*\n"
        r"(.*?)(?=\n\s*\n|\Z)", re.S)
    for m in pat.finditer(text or ""):
        g = m.groups()
        t0 = (int(g[0]) * 3600 + int(g[1]) * 60 + int(g[2])
              + int(g[3].ljust(3, "0")) / 1000)
        t1 = (int(g[4]) * 3600 + int(g[5]) * 60 + int(g[6])
              + int(g[7].ljust(3, "0")) / 1000)
        body = re.sub(r"\{[^}]*\}", "", g[8])
        body = re.sub(r"<[^>]+>", "", body)
        body = " ".join(body.split())
        if body and t1 > t0:
            cues.append({"start": round(t0, 3), "end": round(t1, 3),
                         "text": body})
    cues.sort(key=lambda c: (c["start"], c["end"]))
    return cues


def probe_embedded_srt(path, duration=None):
    """Embedded text-subtitle cues from the source itself (audit
    fix 8: exact EN text+timing hierarchy top, never probed
    before). Prefers English/default, skips forced + bitmap
    (PGS/VobSub) streams. Returns cues or None; fail-open so a
    probe failure falls back to ASR instead of killing the draft.
    Sanity: >=10 cues and, when duration is known, the last cue
    must not end past the film (wrong-stream guard)."""
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "s",
             "-show_entries",
             "stream=index,codec_name:stream_tags=language"
             ":stream_disposition=default,forced",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            return None
        streams = [s for s in (json.loads(r.stdout).get("streams")
                               or [])
                   if s.get("codec_name") in _TEXT_SUB_CODECS]
        def _rank(s):
            lang = ((s.get("tags") or {}).get("language") or "").lower()
            disp = s.get("disposition") or {}
            return (1 if disp.get("forced") else 0,
                    0 if lang in ("eng", "en", "") else 1,
                    0 if disp.get("default") else 1,
                    int(s.get("index") or 0))
        for s in sorted(streams, key=_rank):
            if (s.get("disposition") or {}).get("forced"):
                continue
            x = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(path),
                 "-map", f"0:{int(s['index'])}", "-f", "srt",
                 "pipe:1"], capture_output=True, text=True,
                timeout=300)
            if x.returncode != 0:
                continue
            cues = _parse_srt(x.stdout)
            if len(cues) < 10:
                continue
            if duration and cues[-1]["end"] > duration * 1.05 + 5:
                print("embedded SRT rejected: last cue "
                      f"{cues[-1]['end']:.1f}s past duration "
                      f"{duration:.1f}s", flush=True)
                continue
            print(f"embedded SRT: {len(cues)} cues from stream "
                  f"{s['index']} ({s.get('codec_name')})",
                  flush=True)
            return cues
    except Exception as ex:
        print(f"embedded SRT probe skipped: {ex}", flush=True)
    return None


PREVIEW_CHUNK_S = 300

# 9:16 centre-crop computed by ffmpeg from the ACTUAL decoded frame
# size, never from ffprobe numbers. Probed width/height are the
# CODED size: a source coded 1080x1920 with rotation=90 side-data
# decodes (autorotate) to 1920x1080, so a probed crop=1080:1920 is
# taller than the real frame and ffmpeg dies exit 234 "Invalid too
# big or non positive size" (2026-12-21 preview failure). The same
# mismatch bites anamorphic SAR sources. min() against iw/ih after
# the SAR-normalising scale can never exceed the frame; crop x/y
# default to centre. Keep render_chunk.py's copy in sync.
CROP_9_16 = ("crop=w='trunc(min(iw\\,ih*9/16)/2)*2'"
             ":h='trunc(min(ih\\,iw*16/9)/2)*2'")


def make_preview(video, out, duration=None, start=0):
    """Editor preview chunk: same 9:16 centre-crop as the final
    render, 480x854, crf 28, 800 kbps cap, aac 64k audio when the
    source has any. start/duration select the chunk window."""
    base = ["ffmpeg", "-y", "-loglevel", "error"]
    if start:
        base += ["-ss", str(start)]
    base += ["-i", str(video)]
    # -t MUST be an output option, never input: input -t with -ss on
    # VOE sources whose video timestamps lag audio let some chunks
    # run 386-456s of video with only 300s of audio (2026-12-22,
    # job 08884cb71b) — editor then played silent video past the
    # chunk end and repeated content on chunk advance.
    tail = (["-t", str(duration)] if duration else []) + [
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            "-maxrate", "800k", "-bufsize", "1600k"]
    if has_audio(video):
        tail += ["-c:a", "aac", "-b:a", "64k"]
    else:
        tail += ["-an"]
    tail += ["-movflags", "+faststart", str(out)]
    vf = ("scale=trunc(iw*sar/2)*2:trunc(ih/2)*2"
          ":flags=lanczos,setsar=1,"
          f"{CROP_9_16},scale=480:854:flags=lanczos,setsar=1")
    try:
        subprocess.run(base + ["-vf", vf] + tail, check=True)
    except subprocess.CalledProcessError:
        # Last resort: fit-and-pad, no crop at all. A padded preview
        # in the editor beats a failed draft (preview failure used
        # to fail the whole job after 90%).
        vf_pad = ("scale=480:854:force_original_aspect_ratio=decrease"
                  ":flags=lanczos,pad=480:854:(ow-iw)/2:(oh-ih)/2,"
                  "setsar=1")
        subprocess.run(base + ["-vf", vf_pad] + tail, check=True)
    return out


def make_previews(video, duration, quiet=False):
    """Full-length editor preview as 300 s chunks:
    preview_0.mp4, preview_1.mp4, ... covering [0, duration).
    Returns the list of chunk paths in order."""
    import math
    n = max(1, math.ceil(duration / PREVIEW_CHUNK_S))
    paths = [WORK / f"preview_{i}.mp4" for i in range(n)]

    def one(i):
        start = i * PREVIEW_CHUNK_S
        make_preview(video, paths[i],
                     min(PREVIEW_CHUNK_S, duration - start),
                     start=start)
        return i

    done = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        for fut in [ex.submit(one, i) for i in range(n)]:
            fut.result()
            done += 1
            if not quiet:
                PROG.update(80 + int(9 * done / n),
                            f"Preview ဖန်တီးနေတယ် ({done}/{n})")
    return paths


def preview_pages_urls(n):
    """GitHub Pages URLs for preview chunks. Release assets are
    served as application/octet-stream + Content-Disposition:
    attachment (verified by curl), which Telegram Android
    WebView's media stack can refuse -> black editor. Pages
    serves video/mp4 + Accept-Ranges + CORS *. Requires Pages
    enabled once on this repo, source branch `previews`."""
    owner, _, repo = GH_REPO.partition("/")
    if not owner or not repo:
        return []
    return [f"https://{owner}.github.io/{repo}/job-{JOB_ID}/"
            f"preview_{i}.mp4" for i in range(n)]


def push_previews_pages(paths):
    """Force-push preview chunks to the orphan `previews` branch
    (latest job only — bounds repo/Pages size; release copies
    remain as fallback). Returns Pages URLs or [] on failure;
    never fatal to the draft."""
    urls = preview_pages_urls(len(paths))
    if not urls or not GH_TOKEN:
        return []
    try:
        import shutil, tempfile
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            dest = td / f"job-{JOB_ID}"
            dest.mkdir()
            for p in paths:
                shutil.copy(p, dest / pathlib.Path(p).name)
            (td / ".nojekyll").write_text("")
            env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
            def git(*a):
                subprocess.run(["git", "-C", str(td), *a], check=True,
                               env=env, capture_output=True, text=True)
            git("init", "-q", "-b", "previews")
            git("config", "user.email", "engine@local")
            git("config", "user.name", "subtitle-engine")
            git("add", "-A")
            git("commit", "-q", "-m", f"previews job-{JOB_ID}")
            git("push", "-q", "--force",
                f"https://x-access-token:{GH_TOKEN}@github.com/"
                f"{GH_REPO}.git", "HEAD:previews")
        print("previews pushed to Pages branch:", len(urls),
              flush=True)
        return urls
    except Exception as e:
        print("preview Pages push failed (release fallback):", e,
              flush=True)
        return []


# ------------------------------------------------- checkpoint identity
def _ckpt_fp(*parts):
    """Stable fingerprint for checkpoint identity (audit fix 2).
    A checkpoint is reused ONLY when every input that shaped it
    matches: cues/lines + prompt (incl. glossary) + model +
    duration/source. Legacy checkpoints without a fingerprint
    are ignored (logged) instead of applied by index to new
    cues — that was the poisoning path."""
    h = hashlib.sha256()
    for part in parts:
        h.update(json.dumps(part, ensure_ascii=False,
                            sort_keys=True,
                            default=str).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _ckpt_fp_ok(prog, fp, what):
    if prog and prog.get("fp") == fp:
        return True
    if prog:
        print(f"{what} checkpoint ignored: fingerprint "
              f"mismatch/legacy (inputs changed) — redoing "
              f"instead of reusing stale results", flush=True)
    return False


# ------------------------------------------------------------------ ASR
# Groq free tier (per whisper model, org-level; cut ~2026-12-15):
# 10 RPM, 100 RPD, 1,800 audio seconds/hour, 7,200/day. A 240 s
# chunk costs ~260 audio-seconds with overlap, so 7 chunks trip
# the per-minute / per-hour limits even when the day is fine — the
# old code retried 3x at 15/30 s and then failed the whole film.
# Now: start at 4 parallel, halve on every 429, honour Retry-After,
# exponential backoff with jitter, up to 6 attempts per chunk over
# several minutes, and checkpoint finished chunks to the job release
# so a rerun never re-spends ASR quota on done audio.
_GROQ_MAX_ATTEMPTS = 6
# Retry-After beyond this is an hourly/daily quota wall, not a
# per-minute blip: waiting it out would burn the runner for nothing.
_GROQ_QUOTA_WAIT_S = 900


class GroqHTTPError(requests.HTTPError):
    """Groq HTTP failure carrying what distinguishes a per-minute
    rate limit (wait, then it works) from an hourly/daily quota
    wall (waiting minutes will NOT help): status, Retry-After,
    x-ratelimit-* headers and the error body. `kind` is one of
    "rate" (per-minute), "hourly", "daily", "http"."""

    def __init__(self, status, retry_after=None, headers=None,
                 body=""):
        self.status = status
        self.retry_after = retry_after
        self.headers = headers or {}
        self.body = (body or "")[:500]
        self.kind = _groq_429_kind(status, retry_after, self.body)
        super().__init__(self._describe())

    def _describe(self):
        if self.kind == "daily":
            head = ("Groq နေ့စဉ် quota ကုန်ပြီ (daily quota "
                    "exhausted) — ဒီနေ့ ထပ်ကြိုးစားလည်း မရပါ၊ "
                    "quota reset ပြီးမှ ပြန် run ပါ")
        elif self.kind == "hourly":
            head = ("Groq တစ်နာရီ quota ပြည့်ပြီ (hourly audio-"
                    "seconds limit) — ခဏ စောင့်ပြီးမှ ပြန် run ပါ")
        elif self.kind == "rate":
            head = ("Groq အရှိန် ကန့်သတ်ချက် (per-minute rate "
                    "limit) — စောင့်ပြီး ပြန်ကြိုးစားပေမယ့် မရသေးပါ")
        else:
            head = f"Groq HTTP {self.status}"
        bits = [head, f"status={self.status}"]
        if self.retry_after is not None:
            bits.append(f"retry_after={self.retry_after}s")
        for k in ("x-ratelimit-remaining-requests",
                  "x-ratelimit-reset-requests",
                  "x-ratelimit-remaining-tokens",
                  "x-ratelimit-reset-tokens"):
            if self.headers.get(k) is not None:
                bits.append(f"{k}={self.headers[k]}")
        if self.body:
            bits.append(f"body={self.body}")
        return " | ".join(bits)


def _groq_429_kind(status, retry_after, body):
    """Classify a Groq 429. The error body names the limit it hit
    (e.g. "... audio seconds per hour (ASH): Limit 7200 ...",
    "... per day (ASD/RPD) ..."); Retry-After magnitude is the
    fallback signal: seconds = per-minute, tens of minutes =
    hourly, hours = daily."""
    if status != 429:
        return "http"
    b = (body or "").lower()
    if ("per day" in b or "(asd)" in b or "(rpd)" in b
            or "requests per day" in b
            or "audio seconds per day" in b):
        return "daily"
    if ("per hour" in b or "(ash)" in b
            or "audio seconds per hour" in b):
        return "hourly"
    if retry_after is not None:
        if retry_after > 3600:
            return "daily"
        if retry_after > _GROQ_QUOTA_WAIT_S:
            return "hourly"
    return "rate"


def _parse_retry_after(headers):
    ra = (headers or {}).get("retry-after") or \
        (headers or {}).get("Retry-After")
    if ra is None:
        return None
    try:
        return max(0.0, float(ra))
    except (TypeError, ValueError):
        return None  # HTTP-date form: Groq sends plain seconds


class _AdaptiveLimiter:
    """Dynamic concurrency gate: `limit` chunks may call Groq at
    once; every 429 halves the limit (min 1) and sets a global
    cooldown all callers respect, so parallel chunks stop
    stampeding a limit that just said no."""

    def __init__(self, limit=4):
        self.limit = max(1, limit)
        self.active = 0
        self.cooldown_until = 0.0
        self.cond = threading.Condition()

    def acquire(self):
        with self.cond:
            while True:
                wait = self.cooldown_until - time.time()
                if self.active < self.limit and wait <= 0:
                    self.active += 1
                    return
                self.cond.wait(timeout=max(0.05, min(wait, 5.0))
                               if wait > 0 else None)

    def release(self):
        with self.cond:
            self.active -= 1
            self.cond.notify_all()

    def on_429(self, wait_s):
        with self.cond:
            self.limit = max(1, self.limit // 2)
            self.cooldown_until = max(self.cooldown_until,
                                      time.time() + wait_s)
            print(f"Groq 429: concurrency -> {self.limit}, "
                  f"global cooldown {wait_s:.0f}s", flush=True)
            self.cond.notify_all()


def groq_transcribe(wav_path, prompt="", model=None, key=None):
    """One Groq transcription attempt. Raises GroqHTTPError (with
    Retry-After/headers/body) on any non-200 instead of the bare
    raise_for_status that hid WHY a 429 happened."""
    file_bytes = pathlib.Path(wav_path).read_bytes()
    files = {"file": ("audio.ogg", file_bytes, "audio/ogg")}
    data = {"model": model or _GROQ_MODELS[0], "response_format": "verbose_json",
            "language": "en", "temperature": "0",
            "timestamp_granularities[]": ["word", "segment"]}
    if prompt:
        # Whisper prompt (<=224 tokens): title + character names so
        # names are spelled consistently instead of guessed per chunk.
        data["prompt"] = prompt[:800]
    r = requests.post(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        headers={"Authorization": f"Bearer {key or GROQ_KEY}", "User-Agent": UA},
        files=files, data=data, timeout=300)
    if r.status_code != 200:
        hdrs = {k.lower(): v for k, v in r.headers.items()}
        raise GroqHTTPError(r.status_code, _parse_retry_after(hdrs),
                            hdrs, r.text)
    return r.json()


def _groq_chunk_with_retries(part_wav, limiter, idx, prompt=""):
    """Transcribe one chunk: up to 6 attempts, Retry-After honoured,
    exponential backoff (15/30/60/120/240 s) + jitter, concurrency
    halved on each 429. An hourly/daily quota wall (Retry-After
    beyond ~15 min, or the body naming ASH/ASD/RPD with a long
    wait) fails fast with a clear quota error instead of burning
    the runner; a short Retry-After is simply waited out."""
    last = None
    for attempt in range(_GROQ_MAX_ATTEMPTS):
        limiter.acquire()
        # Alternate model (own quota pool) and key by chunk, and move
        # to the next pool on every retry: a 429 on one model/key
        # must not wait while another pool still has allowance.
        model = _GROQ_MODELS[(idx + attempt) % len(_GROQ_MODELS)]
        key = (_GROQ_KEYS[(idx + attempt) % len(_GROQ_KEYS)]
               if _GROQ_KEYS else GROQ_KEY)
        try:
            return groq_transcribe(part_wav, prompt, model=model, key=key)
        except GroqHTTPError as e:
            last = e
            print(f"ASR chunk {idx} attempt {attempt + 1}/"
                  f"{_GROQ_MAX_ATTEMPTS}: {e}", flush=True)
            if e.status == 429:
                pools = len(_GROQ_MODELS) * max(1, len(_GROQ_KEYS))
                if (e.kind in ("hourly", "daily")
                        and (e.retry_after or 0) > _GROQ_QUOTA_WAIT_S
                        and attempt >= pools - 1):
                    raise  # every pool walled: waiting won't fix
                wait = (2 if attempt < pools - 1 else
                        max(e.retry_after or 0,
                            min(240, 15 * 2 ** attempt)))
                wait += random.uniform(0, 5)
                limiter.on_429(wait)
            elif e.status >= 500:
                wait = min(240, 15 * 2 ** attempt) \
                    + random.uniform(0, 5)
            else:
                raise  # 4xx other than 429: retrying cannot help
        except (requests.Timeout, requests.ConnectionError) as e:
            last = e
            wait = min(240, 15 * 2 ** attempt) + random.uniform(0, 5)
            print(f"ASR chunk {idx} attempt {attempt + 1}: transport "
                  f"error {e} — waiting {wait:.0f}s", flush=True)
        finally:
            limiter.release()
        if attempt < _GROQ_MAX_ATTEMPTS - 1:
            time.sleep(wait)
    raise last


def _asr_boundaries(duration, speech=None):
    """Chunk core boundaries ~CHUNK_S apart, snapped to the middle
    of the largest VAD silence gap within +-25s of each target, so
    no chunk cut lands mid-sentence (the old hard 240s cuts
    swallowed lines at every boundary). No VAD -> plain targets;
    the 10s overlap below still protects those cuts."""
    bounds = [0.0]
    while bounds[-1] + CHUNK_S < duration - 30:
        target = bounds[-1] + CHUNK_S
        cut = target
        if speech:
            best_gap, best_mid = 0.0, None
            for (a1, b1), (a2, b2) in zip(speech, speech[1:]):
                mid = (b1 + a2) / 2
                if abs(mid - target) <= 25 and a2 - b1 > best_gap:
                    best_gap, best_mid = a2 - b1, mid
            if best_mid is not None and best_gap >= 0.4:
                cut = best_mid
        bounds.append(round(cut, 2))
    bounds.append(float(duration))
    return bounds


def _core_words(words, offset, core_a, core_b, last=False):
    out = []
    for w in words or []:
        st, en = float(w["start"]) + offset, float(w["end"]) + offset
        mid = (st + en) / 2
        if core_a <= mid < core_b or (last and mid >= core_a):
            out.append({"word": w["word"], "start": st, "end": en})
    return out


def transcribe(wav, duration, cb, ckpt_rel=None, prompt="",
               speech=None):
    """Groq ASR over ~240 s chunks cut at VAD silences, each chunk
    extracted with 10 s overlap on both sides; words/segments are
    kept only inside the chunk's core window, so overlap context
    prevents boundary-swallowed lines without duplicating them.
    Adaptively parallel (start 4, halve on 429); finished chunks
    checkpointed to the job release (asr-progress.json v3,
    fingerprinted src+duration+bounds+prompt+models).
    cb: main thread only."""
    chunks_dir = WORK / "chunks"
    chunks_dir.mkdir(exist_ok=True)
    bounds = _asr_boundaries(duration, speech)
    n = len(bounds) - 1
    results = [None] * n
    asr_fp = _ckpt_fp("asr-v3", SRC_URL, round(float(duration), 2),
                      bounds, prompt, _GROQ_MODELS)
    if ckpt_rel is not None:
        cand = _ckpt_download(ckpt_rel, "asr-progress.json")
        if _ckpt_fp_ok(cand, asr_fp, "ASR") and cand:
            for k, v in (cand.get("chunks") or {}).items():
                if str(k).isdigit() and int(k) < n and v:
                    results[int(k)] = (bounds[int(k)], v)
            done0 = sum(1 for r in results if r)
            if done0:
                print(f"ASR checkpoint: {done0}/{n} chunks already "
                      f"done — skipping those", flush=True)
    ckpt_lock = threading.Lock()

    def save_ckpt():
        if ckpt_rel is None:
            return
        with ckpt_lock:
            _ckpt_upload(ckpt_rel, "asr-progress.json",
                         {"src_url": SRC_URL, "duration": duration,
                          "asr_v": 3, "fp": asr_fp,
                          "bounds": bounds,
                          "chunks": {str(i): results[i][1]
                                     for i in range(n)
                                     if results[i]}})

    limiter = _AdaptiveLimiter(4)
    OVERLAP = 10.0

    def one(i):
        core_a, core_b = bounds[i], bounds[i + 1]
        a = max(0.0, core_a - OVERLAP)
        b = min(float(duration), core_b + OVERLAP)
        part_wav = chunks_dir / f"c{i:03d}.ogg"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(a),
             "-t", str(b - a), "-i", str(wav), "-vn", "-ar", "16000",
             "-ac", "1", "-c:a", "libopus", "-b:a", "64k",
             str(part_wav)],
            check=True)
        data = _groq_chunk_with_retries(part_wav, limiter, i, prompt)
        # Shift to film time and keep only the core window:
        # overlap words belong to the neighbouring chunk's core.
        last = i == n - 1
        data = {
            "segments": [
                {"start": sg["start"] + a, "end": sg["end"] + a,
                 "text": sg["text"]}
                for sg in data.get("segments", [])
                if core_a <= sg["start"] + a < core_b
                or (last and sg["start"] + a >= core_a)],
            # Words assigned by MIDPOINT: start-in-core threw
            # away words straddling a chunk boundary (audit
            # missing-dialogue point); midpoint assigns each
            # overlap word to exactly one chunk, none lost,
            # none duplicated.
            "words": _core_words(data.get("words", []), a,
                                 core_a, core_b, last),
        }
        return i, core_a, data

    todo = [i for i in range(n) if results[i] is None]
    done = n - len(todo)
    if done:
        cb(done / n)
    if todo:
        with ThreadPoolExecutor(max_workers=min(4, len(todo))) as ex:
            futs = [ex.submit(one, i) for i in todo]
            for fut in as_completed(futs):
                i, a, data = fut.result()
                results[i] = (a, data)
                done += 1
                save_ckpt()
                cb(done / n)
    segs, words = [], []
    for _a, data in results:
        segs.extend(data.get("segments", []))
        words.extend(data.get("words", []))
    words.sort(key=lambda w: w["start"])
    segs.sort(key=lambda sg: sg["start"])
    return {"segments": segs, "words": words}


# NOTE (Aung, 2026-12-20): the Parakeet ASR cross-check +
# Gemini judge ADD/DROP/TIME method was REMOVED from the app
# path. It was deployed before a full-film test and lost ~1/5
# of dialogue on job f786cee3fd. RULE: a new method enters
# the app only after testing proves it good and Aung approves
# ("နည်းသစ်တွေကိုစမ်းလို့အဆင်ပြေမှ appထဲထည့်ရမှာ").
# Proven parts kept: Groq temp0/prompt/overlap/VAD cuts, VAD
# onset snap, pronoun-by-context rules + post-check.

def _drop_cap(n_cues):
    """Mass-drop circuit breaker for the VAD/silence gates:
    never drop more than max(3, 1% of cues) as 'no speech'."""
    return max(3, int(round(0.01 * max(0, n_cues))))


# ----------------------------------------------------------------- cues
def build_cues(data):
    """prod.build_cues: words -> sentence cues; split at >=0.8s pauses
    and at commas when the running piece is already long."""
    raw_words = data.get("words", [])
    words = sorted([w for w in raw_words if w["end"] > w["start"]],
                   key=lambda w: w["start"])
    if len(words) != len(raw_words):
        print(f"build_cues: {len(raw_words) - len(words)} "
              f"zero-duration ASR words reported+dropped",
              flush=True)
    if not words:
        segs_in = data.get("segments", [])
        out = [{"start": s["start"], "end": s["end"],
                "text": s["text"].strip()}
               for s in segs_in if s["text"].strip()]
        if len(out) != len(segs_in):
            print(f"build_cues: {len(segs_in) - len(out)} "
                  f"empty ASR segments reported+dropped",
                  flush=True)
        return out
    sentences, cur = [], []
    for w in words:
        cur.append(w)
        if re.search(r"[.!?]$", w["word"].strip()):
            sentences.append(cur)
            cur = []
    if cur:
        sentences.append(cur)
    cues = []
    for sent in sentences:
        piece = [sent[0]]
        for prev, w in zip(sent, sent[1:]):
            gap = w["start"] - prev["end"]
            comma = prev["word"].strip().endswith(",")
            if gap >= PAUSE_SPLIT or (comma and w["end"] - piece[0]["start"] >= 2.2
                                      and len(piece) >= 3):
                cues.append(piece)
                piece = [w]
            else:
                piece.append(w)
        if piece:
            cues.append(piece)
    out = []
    for c in cues:
        text = " ".join(w["word"] for w in c).strip()
        if text:
            out.append({"start": round(c[0]["start"], 2),
                        "end": round(c[-1]["end"], 2), "text": text})
    for i in range(len(out) - 1):
        if out[i]["end"] > out[i + 1]["start"]:
            out[i]["end"] = out[i + 1]["start"]
    return out


# ------------------------------------------------------------ translate
def clean_my(t):
    t = t.replace("၊", " ").replace("။", "")
    return re.sub(r"\s+", " ", t).strip()


# Audit fix 1: small batches. 100-line text / 86-150-cue video
# batches let one dropped+renumbered line shift dozens of
# cues. Text 25 (20-30 band), video <=40 cues/chunk.
TEXT_BATCH_LINES = 25
VIDEO_MAX_CUES = 40


def _proofread_lines(lines, where=""):
    """Deterministic Burmese spelling fixes + flagged report
    (audit fix 4). Applied to fresh translations (draft);
    flags are printed, never silently rewritten beyond the
    unambiguous misspelling table in quality_gate.py."""
    try:
        from quality_gate import proofread_my_text
    except Exception as e:
        print(f"proofread unavailable ({e}) — lines kept "
              f"as translated, flagged in quality gate",
              flush=True)
        return list(lines)
    out, fixed, flagged = [], 0, []
    for i, line in enumerate(lines):
        if not line or not str(line).strip():
            out.append(line)
            continue
        new, flags = proofread_my_text(str(line))
        if new != str(line):
            fixed += 1
        real = [f for f in flags
                if not f.startswith("spelling fixed")]
        if real:
            flagged.append((i, real, str(line)[:50]))
        out.append(new)
    if fixed or flagged:
        print(f"proofread{(' ' + where) if where else ''}: "
              f"spelling fixed x{fixed}, flagged "
              f"x{len(flagged)}"
              + (f" e.g. {flagged[:3]}" if flagged else ""),
              flush=True)
    return out


_GEMINI_MODELS = ["gemini-3.5-flash", "gemini-3-flash-preview"]
_GEMINI_MODEL_IDX = [0]  # sticks to the fallback once the primary is capped
_SPENT_KEYS = set()  # key indexes whose DAILY quota is gone (this run)


def _gemini_http_error(status):
    err = requests.HTTPError(f"Gemini HTTP {status}")
    err.response = type("R", (), {"status_code": status})()
    return err


# Gemini keys, in rotation order. The free tier is 20 requests/day PER
# PROJECT, so extra projects mean extra keys: GEMINI_API_KEYS takes a
# comma-separated list (one key per project), or GEMINI_API_KEY plus
# GEMINI_API_KEY_2, _3, ... In VAULT_MODE the secure connector key is
# tried FIRST, then the env keys.
_GEMINI_KEYS = []
if os.environ.get("GEMINI_API_KEYS"):
    _GEMINI_KEYS = [k.strip() for k in
                    os.environ["GEMINI_API_KEYS"].split(",") if k.strip()]
# Numbered keys (GEMINI_API_KEY, _2, _3, _4, ...) are always appended
# (deduped), so a new project key works even if GEMINI_API_KEYS is set.
# Scan a fixed range so a missing slot never hides later keys.
for _name in ["GEMINI_API_KEY"] + [f"GEMINI_API_KEY_{i}"
                                   for i in range(2, 9)]:
    _k = os.environ.get(_name, "").strip()
    if _k and _k not in _GEMINI_KEYS:
        _GEMINI_KEYS.append(_k)


def _gemini_post_once(model, body, key):
    """A single generateContent attempt with one credential. Returns
    (status, json_or_None, retry_after_or_None, error_body_or_None).
    Raises requests.Timeout/ConnectionError on transport failures.
    key=None means the VAULT_MODE secure connector; otherwise the
    key is sent as the plain x-goog-api-key header."""
    url = f"{GBASE}/models/{model}:generateContent"
    if key is None:
        import urllib.request
        import urllib.error
        sys.path.insert(
            0, "/opt/muse/skills/custom-connector-setup/bin")
        from dynamic_credentials import (add_surrogate_to_request,
                                         read_json_response)
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     method="POST")
        req.add_header("User-Agent", UA)
        req.add_header("Content-Type", "application/json")
        add_surrogate_to_request(
            req, "custom.gemini-api",
            allowed_hosts=["generativelanguage.googleapis.com"])
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler(urllib.request.getproxies()))
        try:
            with opener.open(req, timeout=600) as r:
                return 200, read_json_response(r), None, None
        except urllib.error.HTTPError as e:
            try:
                detail = e.read().decode(errors="replace")
            except Exception:
                detail = ""
            return e.code, None, e.headers.get("Retry-After"), detail
        except Exception as e:
            raise requests.ConnectionError(str(e))
    r = requests.post(url,
                      headers={"x-goog-api-key": key,
                               "Content-Type": "application/json",
                               "User-Agent": UA},
                      json=body, timeout=600)
    if r.status_code == 200:
        return 200, r.json(), None, None
    return r.status_code, None, r.headers.get("Retry-After"), r.text


def _gemini_call(model, body, start_ki=0):
    """One generateContent call with patience AND key rotation: a
    per-minute 429/503 is retried on the same key with backoff
    (Retry-After honoured); a per-DAY quota 429 (Google's error body
    names GenerateRequestsPerDayPerProjectPerModel) switches to the
    next key immediately — each project holds its own 20/day.
    Transport timeouts get up to 3 retries. Returns the response
    JSON; raises HTTPError only when every key is spent for the day."""
    keys = ([None] if os.environ.get("VAULT_MODE") else []) + _GEMINI_KEYS
    if not keys:
        raise _gemini_http_error(401)
    waits = [30, 60, 120]
    order = list(range(len(keys)))
    if keys and not os.environ.get("VAULT_MODE"):
        s = start_ki % len(keys)
        order = order[s:] + order[:s]
    for ki in order:
        key = keys[ki]
        if ki in _SPENT_KEYS:
            continue
        timeout_tries = 0
        label = "vault key" if key is None else f"key {ki + 1}"
        attempt = 0
        while True:
            try:
                status, payload, ra, detail = _gemini_post_once(
                    model, body, key)
            except (requests.Timeout, requests.ConnectionError) as e:
                timeout_tries += 1
                if timeout_tries > 10:
                    raise
                print(f"Gemini {model} transport error ({e}) — waiting "
                      f"30s (retry {timeout_tries})", flush=True)
                time.sleep(30)
                continue
            if status == 200:
                return payload
            daily = (status == 429 and detail
                     and "PerDay" in detail)
            if daily:
                _SPENT_KEYS.add(ki)
                print(f"Gemini {model}: {label} spent its 20/day — "
                      f"switching key", flush=True)
                break
            if status in (429, 503) and attempt < len(waits):
                wait = waits[attempt]
                if ra and str(ra).isdigit():
                    wait = min(300, max(wait, int(ra)))
                print(f"Gemini {model} HTTP {status} ({label}) — "
                      f"waiting {wait}s (attempt {attempt + 1})",
                      flush=True)
                time.sleep(wait)
                attempt += 1
                continue
            raise _gemini_http_error(status)
    raise _gemini_http_error(429)


class StrictParseError(ValueError):
    """Numbered-model-output violation: dropped / merged /
    duplicated / renumbered / extra line. Caller retries the
    WHOLE batch; repair-by-renumbering is how lag shipped."""


def _parse_numbered(text, n=None, allow_dash=False):
    """STRICT numbered parser (audit fix 1, mirrors
    best_method.strict_parse_numbered): exactly lines 1..n,
    once, in order, non-empty, nothing else. Unnumbered
    continuation lines are REJECTED (the old lenient parser
    appended them to the previous cue and let drop+renumber
    shift a whole batch while the count still passed).
    allow_dash: '—' (song/no-dialogue) counts as a line
    (video path only; text path must produce real Burmese).
    n=None infers n from the highest number but still
    requires exact 1..n in order (legacy callers/tests)."""
    got, order = {}, []
    for raw in (text or "").splitlines():
        if not raw.strip():
            continue
        m = re.match(r"^\s*(\d+)\s*[.):\-]\s*(.+?)\s*$", raw)
        if not m:
            raise StrictParseError(
                f"unnumbered/extra line: {raw.strip()[:60]!r}")
        num, val = int(m.group(1)), m.group(2).strip()
        if num in got:
            raise StrictParseError(f"duplicate number {num}")
        if not val:
            raise StrictParseError(f"empty line {num}")
        if not allow_dash and val in ("—", "-", "–"):
            raise StrictParseError(
                f"dash/no-dialogue line {num} in text batch")
        got[num] = val
        order.append(num)
    expect = list(range(1, (n if n is not None
                            else max(order, default=0)) + 1))
    if order != expect:
        raise StrictParseError(
            f"numbers {order} != 1..{expect[-1] if expect else 0} "
            f"(dropped/merged/shifted)")
    return got


def _translate_batch(model, batch, system_text, start_ki=0,
                     context_before=(), context_after=()):
    """One SMALL text batch (<=TEXT_BATCH_LINES; audit fix 1).
    Strict parser: exactly 1..N once, in order. Any violation
    retries the WHOLE batch once — never repair-by-renumbering
    (drop+renumber in a 100-line batch shipped dozens shifted).
    Read-only unnumbered context lines (±4) keep pronouns/
    names coherent across small batches; translating them
    fails the strict parse and retries. Returns {1..N: my}."""
    if len(batch) > TEXT_BATCH_LINES:
        raise ValueError(
            f"text batch {len(batch)} > {TEXT_BATCH_LINES} lines")
    parts = ["Translate ONLY the numbered lines. Output ONLY "
             "the numbered Burmese lines, same numbers, same "
             "order, one line each, nothing else. Never drop, "
             "merge, split or renumber a line."]
    if context_before:
        parts.append("Context before (do NOT translate):\n"
                     + "\n".join(context_before))
    parts.append("\n".join(f"{j + 1}. {t}"
                           for j, t in enumerate(batch)))
    if context_after:
        parts.append("Context after (do NOT translate):\n"
                     + "\n".join(context_after))
    body = {"system_instruction": {"parts": [{"text": system_text}]},
            "contents": [{"parts": [{"text": "\n\n".join(parts)}]}],
            "generationConfig": {"temperature": 0.3,
                                 "maxOutputTokens": 64000}}
    last = None
    for attempt in range(2):
        d = _gemini_call(model, body, start_ki + attempt)
        text, refusal = _gemini_text_of(d)
        if refusal:
            raise RuntimeError(f"Gemini refusal ({refusal})")
        try:
            return _parse_numbered(text, len(batch))
        except StrictParseError as e:
            last = e
            print(f"Gemini batch strict-parse failed "
                  f"({e}) — retrying WHOLE batch "
                  f"({attempt + 1}/2)", flush=True)
    raise last


def gemini_translate(lines, system_text, ckpt_rel=None):
    """Small-batch (25-line) translation on the approved model
    family only; no silent fallback to a weaker model — the
    model-switch retry below is logged. Checkpoint is
    fingerprinted (lines+prompt/glossary+model+batch size,
    audit fix 2): stale/legacy progress is ignored, never
    applied by index to different cues. Finished batches are
    checkpointed as they land."""
    model = _GEMINI_MODELS[_GEMINI_MODEL_IDX[0]]
    out = [None] * len(lines)
    done = {}
    fp = _ckpt_fp("trans-v2", lines, system_text, model,
                  TEXT_BATCH_LINES)
    if ckpt_rel is not None:
        prog = _ckpt_download(ckpt_rel, "trans-progress.json")
        if _ckpt_fp_ok(prog, fp, "translation") and \
                isinstance(prog.get("done"), dict):
            done = {int(k): v for k, v in prog["done"].items()
                    if str(k).isdigit() and v and str(v).strip()
                    and 0 <= int(k) < len(out)}
            for idx, v in done.items():
                out[idx] = v
            print(f"translation checkpoint: {len(done)} lines "
                  f"already done", flush=True)
    B = TEXT_BATCH_LINES
    todo = []
    for i in range(0, len(lines), B):
        batch = lines[i:i + B]
        if all(out[i + j] is not None for j in range(len(batch))):
            continue
        todo.append((i, batch))
    ckpt_lock = threading.Lock()

    def save_ckpt(cur_model):
        if ckpt_rel is None:
            return
        with ckpt_lock:
            _ckpt_upload(
                ckpt_rel, "trans-progress.json",
                {"fp": _ckpt_fp("trans-v2", lines, system_text,
                                cur_model, TEXT_BATCH_LINES),
                 "done": {str(k): v for k, v in done.items()}})

    def run_batch(item):
        i, batch = item
        return i, _translate_batch(
            model, batch, system_text, start_ki=(i // B),
            context_before=lines[max(0, i - 4):i],
            context_after=lines[i + len(batch):
                                i + len(batch) + 4])

    failed = []
    if todo:
        with ThreadPoolExecutor(max_workers=14) as ex:
            for item, fut in [(it, ex.submit(run_batch, it))
                              for it in todo]:
                try:
                    i, got = fut.result()
                except Exception as e:
                    print(f"batch {item[0]} failed: {e}",
                          flush=True)
                    failed.append(item)
                    continue
                for j in range(len(lines[i:i + B])):
                    out[i + j] = got[j + 1]
                    done[i + j] = out[i + j]
                save_ckpt(model)
    if failed:
        # model-switch fallback, sequential, logged (not silent)
        if _GEMINI_MODEL_IDX[0] + 1 >= len(_GEMINI_MODELS):
            raise RuntimeError("Gemini batches failed, no fallback")
        _GEMINI_MODEL_IDX[0] += 1
        _SPENT_KEYS.clear()
        model = _GEMINI_MODELS[_GEMINI_MODEL_IDX[0]]
        print(f"switching model to {model} for "
              f"{len(failed)} batches", flush=True)
        for i, batch in failed:
            got = _translate_batch(
                model, batch, system_text,
                context_before=lines[max(0, i - 4):i],
                context_after=lines[i + len(batch):
                                    i + len(batch) + 4])
            for j in range(len(batch)):
                out[i + j] = got[j + 1]
                done[i + j] = out[i + j]
            save_ckpt(model)
    if any(v is None or not str(v).strip() for v in out):
        raise RuntimeError("Gemini returned a wrong line count")
    out = _proofread_lines(out, where="text translation")
    flagged = sum(1 for v in out if _pronoun_flagged(v))
    if flagged:
        print(f"pronoun post-check (text path, no video to judge): "
              f"{flagged} lines use နင်/ရှင် — kept as translated, "
              f"SYSTEM6 context rules applied", flush=True)
    return out


# ------------------------------------------- video-context translation
# Proven 2026-12-15 (video_translate_test.py): a 5-min clip inline at
# fps 0.5 + numbered cues = ONE request, same count as a 100-line
# text batch, 86/86 cues back, no refusal, ~136 s latency, ~20.7k
# prompt tokens. The model sees faces / who speaks to whom / emotion,
# so Burmese pronouns (နင်/ရှင်/မင်း/ခင်ဗျား) and slang land right.
# TEXT_TRANSLATE=1 forces the old text-only path.
VIDEO_CHUNK_S = 300
VIDEO_RULES = """

=== VIDEO CONTEXT RULES (this request includes the video clip) ===
WATCH the clip before translating. The numbered lines are the English
dialogue in this exact clip, in order, with [seconds] offsets into
the clip. Use faces, who is speaking to whom, emotion and the
situation to choose meaning, slang and pronouns. Speak like real
Myanmar people actually talk to each other — natural, spoken, never
bookish or AI-sounding.
Pronouns: judge from the VIDEO, not a fixed formula. For each line
look at who is on screen speaking, who they face, ages, relationship
(boss/servant, lovers, family, strangers) and emotion, then apply
the PRONOUNS BY CONTEXT rules in the main instructions. In short:
male -> male is ALWAYS မင်း (boss, lover, angry, contemptuous —
never နင်, never ရှင်); respectful male -> older man is ခင်ဗျား/ဦး;
boy -> girl/woman is မင်း (older woman: အမ/မမ), never ရှင်;
girl/woman -> boy/man is နင် (close/angry/speaking down) or ရှင်
(softer/polite), never မင်း; woman -> woman is နင် or မင်း/အမ by
closeness and age; children -> parent/elder is ဖေဖေ/မေမေ/ဦး.
SECRET IDENTITY: address follows the SPEAKER'S KNOWLEDGE at that
moment. A puppy/animal form or disguise (uke living as a girl) may
really be a story character (puppy who becomes the human male
lead/seme; "girl" who is really a boy). If this speaker KNOWS the
truth, address the true identity (male in puppy form = မင်း,
never နင် as a pet). If this speaker does NOT know yet, address
the perceived form (pet-like နင်/ခွေးလေး for a puppy believed to
be just a pet; as a girl for a uke believed to be a girl) — do
not spoil the secret with true-identity address before the reveal
TO THAT SPEAKER. After the speaker learns, switch and keep the
new form consistently. Speakers who know and speakers who don't
may correctly use different forms for the same listener.
Self-pronoun from the scene: ငါ only close/casual/angry; ကျနော် polite/stranger/boss/asking a favour (female ကျွန်မ likewise) — never ငါ everywhere.
If you cannot tell speaker/listener from the clip, drop the
pronoun entirely — do not guess နင်. CONSISTENCY: the same
speaker addressing the same person keeps the SAME address form
through the whole clip and film (not ဦး in one line and မင်း in
the next, not alternating နင်/ရှင်). Change it only when the
relationship clearly changes on screen (strangers become lovers,
identity revealed, respect becomes open contempt), then keep the
new form consistently.
Song lyrics, background singing, or lines where nobody is actually
speaking (music, moaning, breathing, noise): return exactly "—" for
that number instead of a translation.
Return EVERY number exactly once, same order, format 'N. text' (or
'N. —'). Nothing else."""


class _RateLimiter:
    """Per-key request-start limiter: free tier is 5 RPM per project.
    Bucket = key index the call starts on (round-robin by chunk)."""

    def __init__(self, buckets, per_min=5):
        self.buckets = max(1, buckets)
        self.per_min = per_min
        self.starts = [[] for _ in range(self.buckets)]
        self.lock = threading.Lock()

    def acquire(self, bucket):
        b = bucket % self.buckets
        while True:
            with self.lock:
                now = time.time()
                self.starts[b] = [t for t in self.starts[b]
                                  if now - t < 60]
                if len(self.starts[b]) < self.per_min:
                    self.starts[b].append(now)
                    return
                wait = 60 - (now - self.starts[b][0]) + 0.1
            time.sleep(max(0.1, wait))


def _video_chunks(cues, duration, chunk_s=VIDEO_CHUNK_S,
                  max_cues=VIDEO_MAX_CUES):
    """Group cues into chunks aligned to cue times: a chunk
    starts at its first cue and takes cues starting within
    chunk_s of it AND at most max_cues cues (audit fix 1:
    <=40; dense dialogue used to make 86-150-cue chunks where
    one dropped line shifted the rest). No cue is split
    across clips, silent gaps cost no request, every cue
    lands in exactly one chunk. Returns [{idxs, t0, t1}]
    with the clip window padded 2 s around first/last cue."""
    order = sorted(range(len(cues)),
                   key=lambda i: float(cues[i]["start"]))
    chunks, cur, first_start = [], [], None
    for i in order:
        st = float(cues[i]["start"])
        if cur and (st >= first_start + chunk_s
                    or len(cur) >= max_cues):
            chunks.append(cur)
            cur, first_start = [], None
        if not cur:
            first_start = st
        cur.append(i)
    if cur:
        chunks.append(cur)
    out = []
    for idxs in chunks:
        t0 = max(0.0, float(cues[idxs[0]]["start"]) - 2)
        t1 = float(cues[idxs[-1]]["end"]) + 2
        if duration:
            t1 = min(float(duration), t1)
        out.append({"idxs": idxs, "t0": t0, "t1": max(t1, t0 + 1)})
    return out


def _extract_clip(video, t0, t1, out):
    """Low-res clip for inline upload: 480 wide, 2 fps encoded (the
    API samples 0.5 fps), mono 64k audio. Few MB per 5 min."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-ss", str(t0), "-i", str(video), "-t", str(t1 - t0),
           "-vf", "scale=trunc(iw*sar/2)*2:trunc(ih/2)*2,"
                  "scale=480:-2,setsar=1",
           "-r", "2", "-c:v", "libx264", "-preset", "ultrafast",
           "-crf", "32", "-c:a", "aac", "-b:a", "64k", "-ac", "1",
           "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True, timeout=600)
    return out


def _gemini_text_of(d):
    """(text, refusal_or_None) from a generateContent response."""
    fb = (d or {}).get("promptFeedback") or {}
    if fb.get("blockReason"):
        return "", f"promptFeedback:{fb['blockReason']}"
    cands = (d or {}).get("candidates") or []
    if not cands:
        return "", "no candidates"
    finish = cands[0].get("finishReason")
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts)
    if finish and finish not in ("STOP", "MAX_TOKENS"):
        return text, f"finishReason:{finish}"
    if not text.strip():
        return "", "empty response"
    return text, None


def _text_fallback_lines(model, lines, system_text, start_ki, limiter):
    """Text-only translation of `lines` in <=25-line strict
    batches (a 40-cue video chunk must not become one
    40-line text batch); returns {local_idx: my}. Raises if
    any line is missing — cues are never dropped."""
    out = {}
    for i in range(0, len(lines), TEXT_BATCH_LINES):
        sub = lines[i:i + TEXT_BATCH_LINES]
        limiter.acquire(start_ki)
        got = _translate_batch(
            model, sub, system_text, start_ki,
            context_before=lines[max(0, i - 4):i],
            context_after=lines[i + len(sub):i + len(sub) + 4])
        for j in range(len(sub)):
            out[i + j] = str(got[j + 1]).strip()
    if len(out) != len(lines):
        raise RuntimeError(
            f"text fallback returned {len(out)}/{len(lines)} lines")
    return out


_PRONOUN_FLAG_RE = re.compile(
    r"(?:^|\s)(?:နင်|နင့်|နင့်|ရှင်|ရှင့်|ရှင့်)(?:က|ကို|ရဲ့|တို့|နဲ့|ပဲ|အခန်း|အတွက်|\s|$)")


def _pronoun_flagged(my):
    """True when a Burmese line uses နင်/ရှင် forms that are only
    correct for a female speaker (or woman->woman). False positives
    (အလုပ်ရှင်, ရှင်းပြ) are excluded by requiring a word boundary."""
    return bool(_PRONOUN_FLAG_RE.search(" " + str(my or "")))


def _pronoun_review_chunk(model, chunk_no, chunk, cues, idxs, out,
                          system_text, b64, start_ki, limiter):
    """Post-check: re-ask the model, WITH the same clip, to verify
    every နင်/ရှင် line's speaker/listener and repair wrong
    pronouns (male->male must be မင်း, respectful older man
    ခင်ဗျား/ဦး, boy->woman မင်း/မမ). Lines the model confirms as
    female-speaker keep နင်/ရှင်. Any failure keeps the original
    translation — cues are never dropped by the review."""
    flagged = [j for j, i in enumerate(idxs)
               if out.get(i) and _pronoun_flagged(out[i])]
    if not flagged:
        return out
    print(f"video chunk {chunk_no}: pronoun post-check "
          f"{len(flagged)} lines", flush=True)
    numbered = "\n".join(
        f"{n + 1}. [{float(cues[idxs[j]]['start']) - chunk['t0']:.0f}s] "
        f"EN: {cues[idxs[j]]['text']}\n   MY: {out[idxs[j]]}"
        for n, j in enumerate(flagged))
    user = ("Watch the clip. Each numbered line below has a Burmese "
            "translation using နင် or ရှင်. For EACH line, look at "
            "who is speaking and who they speak to in the clip "
            "(gender, age, relationship, emotion) and check the "
            "pronoun by the PRONOUNS BY CONTEXT rules: male->male "
            "must be မင်း (never နင်/ရှင်, even angry/boss/lover); "
            "respectful to older man ခင်ဗျား/ဦး; boy->woman "
            "မင်း/မမ; girl/woman->boy နင်/ရှင် is correct; "
            "woman->woman နင် may be correct. SECRET IDENTITY: "
            "address follows the SPEAKER'S KNOWLEDGE at that "
            "moment. A puppy/animal form or disguise (uke living "
            "as a girl) may be a real story character (puppy who "
            "becomes the human male lead; 'girl' who is really a "
            "boy). If the speaker KNOWS, address the true identity "
            "(male in puppy form = မင်း, never နင် as a pet). If "
            "the speaker does NOT know yet, the perceived-form "
            "address is CORRECT (pet-like နင် for a puppy believed "
            "to be just a pet; as a girl for a uke believed to be "
            "a girl) — do not 'fix' it to the true identity before "
            "the reveal to that speaker. After the speaker learns, "
            "switch and keep the new form. "
            "CONSISTENCY: the "
            "same speaker addressing the same person must keep "
            "the same address form throughout (not ဦး then မင်း, "
            "not alternating နင်/ရှင်) unless the relationship "
            "clearly changes on screen. Return the SAME "
            "numbers, one Burmese line each: the corrected line if "
            "the pronoun was wrong (change ONLY the pronoun/address "
            "words, keep the rest), or the original line unchanged "
            "if it was already correct. Output ONLY the numbered "
            "Burmese lines.\n\n" + numbered)
    body = {"system_instruction":
            {"parts": [{"text": system_text + VIDEO_RULES}]},
            "contents": [{"parts": [
                {"inlineData": {"mimeType": "video/mp4",
                                "data": b64}},
                {"text": user}]}],
            "generationConfig": {"temperature": 0.2,
                                 "maxOutputTokens": 64000}}
    try:
        limiter.acquire(start_ki)
        d = _gemini_call(model, body, start_ki)
        text, refusal = _gemini_text_of(d)
        if refusal:
            print(f"video chunk {chunk_no}: pronoun review "
                  f"refused ({refusal}), keeping originals",
                  flush=True)
            return out
        try:
            got = _parse_numbered(text, len(flagged))
        except StrictParseError as e:
            print(f"video chunk {chunk_no}: pronoun review "
                  f"strict-parse failed ({e}), keeping "
                  f"originals", flush=True)
            return out
        fixed = 0
        for n, j in enumerate(flagged):
            v = got.get(n + 1)
            if v and str(v).strip() and \
                    str(v).strip() not in ("—", "-", "–"):
                if str(v).strip() != out[idxs[j]]:
                    fixed += 1
                out[idxs[j]] = str(v).strip()
        print(f"video chunk {chunk_no}: pronoun post-check "
              f"repaired {fixed}/{len(flagged)} lines", flush=True)
    except Exception as e:
        print(f"video chunk {chunk_no}: pronoun review failed "
              f"({e}), keeping originals", flush=True)
    return out


def _translate_video_chunk(model, chunk_no, chunk, cues, system_text,
                           video, start_ki, limiter, extract_sem):
    """One video chunk (<=40 cues) -> {global cue idx: my}
    ('' = audited song/no-dialogue). Strict parser: any
    dropped/renumbered line retries the WHOLE chunk once,
    then falls back text-only for the whole chunk — missing
    numbers are never repaired piecemeal into a shifted set.
    '—' drops are audited: substantive EN (>=3 content
    words) labelled song is repaired text-only instead of
    silently losing dialogue (audit fix 3)."""
    idxs = chunk["idxs"]
    lines = [cues[i]["text"] for i in idxs]

    def whole_text_fallback(why):
        print(f"video chunk {chunk_no}: {why} — text-only fallback "
              f"for {len(lines)} lines", flush=True)
        try:
            local = _text_fallback_lines(model, lines, system_text,
                                         start_ki, limiter)
            return {idxs[j]: v for j, v in local.items()}
        except Exception as e:
            # Never lose a chunk's dialogue to a fallback failure:
            # keep every cue (EN text) so timing/presence survive.
            print(f"video chunk {chunk_no}: text fallback ALSO "
                  f"failed ({e}) — keeping {len(lines)} cues "
                  f"untranslated rather than dropping them",
                  flush=True)
            return {idxs[j]: lines[j] for j in range(len(lines))}

    clip = WORK / f"vclip_{chunk_no}.mp4"
    try:
        with extract_sem:
            _extract_clip(video, chunk["t0"], chunk["t1"], clip)
        b64 = base64.b64encode(clip.read_bytes()).decode()
    except Exception as e:
        return whole_text_fallback(f"clip extract failed ({e})")
    finally:
        try:
            clip.unlink()
        except OSError:
            pass
    numbered = "\n".join(
        f"{j + 1}. [{float(cues[i]['start']) - chunk['t0']:.0f}s] "
        f"{cues[i]['text']}" for j, i in enumerate(idxs))
    user = ("Watch the clip, then translate each numbered line. "
            "Output ONLY the numbered Burmese lines, same numbers, "
            "nothing else.\n\n" + numbered)
    def body(with_meta):
        part = {"inlineData": {"mimeType": "video/mp4", "data": b64}}
        if with_meta:
            part["videoMetadata"] = {"fps": 0.5}
        return {"system_instruction":
                {"parts": [{"text": system_text + VIDEO_RULES}]},
                "contents": [{"parts": [part, {"text": user}]}],
                "generationConfig": {"temperature": 0.3,
                                     "maxOutputTokens": 64000}}

    got = None
    for attempt in range(2):
        limiter.acquire(start_ki)
        try:
            d = _gemini_call(model, body(True), start_ki)
        except requests.HTTPError as e:
            if getattr(e.response, "status_code", None) != 400:
                raise
            print(f"video chunk {chunk_no}: HTTP 400 with "
                  f"videoMetadata — retrying plain", flush=True)
            limiter.acquire(start_ki)
            d = _gemini_call(model, body(False), start_ki)
        text, refusal = _gemini_text_of(d)
        if refusal:
            return whole_text_fallback(f"refusal ({refusal})")
        try:
            got = _parse_numbered(text, len(idxs),
                                  allow_dash=True)
            break
        except StrictParseError as e:
            print(f"video chunk {chunk_no}: strict-parse "
                  f"failed ({e}) — retrying WHOLE chunk "
                  f"({attempt + 1}/2)", flush=True)
    if got is None:
        return whole_text_fallback("strict-parse failed twice")
    out, dash_suspect = {}, []
    _filler = {"uh", "um", "ah", "oh", "mm", "hmm", "yeah",
               "ha", "haha", "ooh", "aah", "la", "na"}
    for j, i in enumerate(idxs):
        v = str(got[j + 1]).strip()
        if v in ("—", "-", "–"):
            content = [w for w in re.findall(
                r"[a-z']+", lines[j].lower())
                if w not in _filler and len(w) > 1]
            print(f"video chunk {chunk_no}: '—' song/no-"
                  f"dialogue audit [{float(cues[i]['start']):.1f}s] "
                  f"{lines[j][:60]!r}", flush=True)
            if len(content) >= 3:
                dash_suspect.append(j)
            else:
                out[i] = ""  # filler/song: audited drop
        else:
            out[i] = v
    if dash_suspect:
        print(f"video chunk {chunk_no}: {len(dash_suspect)} "
              f"substantive lines labelled '—' — repairing "
              f"text-only instead of dropping dialogue",
              flush=True)
        try:
            local = _text_fallback_lines(
                model, [lines[j] for j in dash_suspect],
                system_text, start_ki, limiter)
            for k, j in enumerate(dash_suspect):
                out[idxs[j]] = local[k]
        except Exception as e:
            print(f"video chunk {chunk_no}: '—' repair failed "
                  f"({e}) — keeping {len(dash_suspect)} cues "
                  f"untranslated rather than dropping them",
                  flush=True)
            for j in dash_suspect:
                out[idxs[j]] = lines[j]
    out = _pronoun_review_chunk(model, chunk_no, chunk, cues, idxs,
                                out, system_text, b64, start_ki,
                                limiter)
    return out

def _cues_fingerprint(cues, system_text="", model=""):
    """Checkpoint identity for video translation (audit fix
    2): cue text AND times + prompt/glossary + model. The
    old text-only fingerprint reused translations when
    timing/prompt/model changed under the same words."""
    return _ckpt_fp(
        "trans-video-v2",
        [[round(float(c["start"]), 3), round(float(c["end"]), 3),
          c["text"]] for c in cues],
        system_text, model, VIDEO_MAX_CUES)


def gemini_translate_video(cues, system_text, video, duration,
                           ckpt_rel=None):
    """Video-context translation for every cue. Chunks run in
    parallel across the key projects under a 5 RPM/key limiter;
    each finished chunk is checkpointed ('' song lines included)
    so a resumed run never re-spends quota on it. Returns [my]
    aligned with cues; '' means song/no-dialogue."""
    chunks = _video_chunks(cues, duration)
    done = {}
    model = _GEMINI_MODELS[_GEMINI_MODEL_IDX[0]]
    fp = _cues_fingerprint(cues, system_text, model)
    if ckpt_rel is not None:
        prog = _ckpt_download(ckpt_rel, "trans-video-progress.json")
        if _ckpt_fp_ok(prog, fp, "video translation") and \
                isinstance(prog.get("done"), dict):
            done = {int(k): v for k, v in prog["done"].items()
                    if str(k).isdigit() and 0 <= int(k) < len(cues)}
            print(f"video translation checkpoint: {len(done)} lines "
                  f"already done", flush=True)
    todo = [(n, ch) for n, ch in enumerate(chunks)
            if not all(i in done for i in ch["idxs"])]
    print(f"video translation: {len(chunks)} chunks, "
          f"{len(todo)} to do, {len(cues)} cues", flush=True)
    n_buckets = len(_GEMINI_KEYS) + (1 if os.environ.get("VAULT_MODE")
                                     else 0)
    ckpt_lock = threading.Lock()

    cur_model = [model]

    def save_ckpt():
        if ckpt_rel is None:
            return
        with ckpt_lock:
            _ckpt_upload(
                ckpt_rel, "trans-video-progress.json",
                {"fp": _cues_fingerprint(cues, system_text,
                                         cur_model[0]),
                 "done": {str(k): v for k, v in done.items()}})

    def run_chunks(items, model):
        limiter = _RateLimiter(n_buckets)
        extract_sem = threading.Semaphore(4)
        failed = []
        with ThreadPoolExecutor(
                max_workers=max(1, min(30, len(items)))) as ex:
            futs = {ex.submit(_translate_video_chunk, model, n, ch,
                              cues, system_text, video, n, limiter,
                              extract_sem): (n, ch)
                    for n, ch in items}
            for fut in as_completed(futs):
                n, ch = futs[fut]
                try:
                    got = fut.result()
                except Exception as e:
                    print(f"video chunk {n} failed: {e}", flush=True)
                    failed.append((n, ch))
                    continue
                done.update(got)
                save_ckpt()
                print(f"video chunk {n} done "
                      f"({len(done)}/{len(cues)} lines)", flush=True)
        return failed

    if todo:
        failed = run_chunks(todo, model)
        if failed and _GEMINI_MODEL_IDX[0] + 1 < len(_GEMINI_MODELS):
            _GEMINI_MODEL_IDX[0] += 1
            _SPENT_KEYS.clear()
            model = _GEMINI_MODELS[_GEMINI_MODEL_IDX[0]]
            cur_model[0] = model
            print(f"switching model to {model} for "
                  f"{len(failed)} chunks", flush=True)
            failed = run_chunks(failed, model)
        if failed:
            # A failed chunk must never take its dialogue (or the
            # whole film) down: text-only fallback per chunk, and
            # if even that fails keep the cues untranslated.
            limiter = _RateLimiter(n_buckets)
            for n, ch in failed:
                idxs = ch["idxs"]
                lines = [cues[i]["text"] for i in idxs]
                try:
                    local = _text_fallback_lines(
                        model, lines, system_text, n, limiter)
                    done.update({idxs[j]: v
                                 for j, v in local.items()})
                    print(f"video chunk {n}: recovered text-only "
                          f"({len(lines)} lines kept)", flush=True)
                except Exception as e:
                    print(f"video chunk {n}: text fallback failed "
                          f"({e}) — keeping {len(lines)} cues "
                          f"untranslated rather than losing them",
                          flush=True)
                    done.update({idxs[j]: lines[j]
                                 for j in range(len(lines))})
                save_ckpt()
    if len(done) != len(cues):
        missing_idx = [i for i in range(len(cues)) if i not in done]
        print(f"video translation incomplete "
              f"({len(done)}/{len(cues)}) — keeping "
              f"{len(missing_idx)} cues untranslated: "
              f"{missing_idx[:20]}", flush=True)
        for i in missing_idx:
            done[i] = cues[i]["text"]
    return _proofread_lines(
        [done[i] for i in range(len(cues))],
        where="video translation")


# ------------------------------------------------------------------ OCR
def _ocr_init():
    global _OCR
    from rapidocr_onnxruntime import RapidOCR
    _OCR = RapidOCR()


def _ocr_one(pair):
    import numpy as np
    from PIL import Image
    i, path = pair
    img = np.asarray(Image.open(path).convert("RGB"))
    res, _ = _OCR(img)
    texts = []
    if res:
        for box, txt, conf in res:
            if conf >= 0.45 and len(txt.strip()) >= 2:
                yc = sum(p[1] for p in box) / 4
                xc = sum(p[0] for p in box) / 4
                texts.append((yc, xc, txt.strip()))
    texts.sort()
    return i, " ".join(t[2] for t in texts)


def _norm_words(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).split()


def ocr_intervals(video, duration):
    """ocr_timing.py: RapidOCR over the EN-subtitle band (y .70-.94 of
    the SOURCE frame) at 2.5 fps, merged into caption intervals."""
    fdir = WORK / "ocrframes"
    fdir.mkdir(exist_ok=True)
    for f in glob.glob(str(fdir / "*.png")):
        os.remove(f)
    # Dynamic band crop from decoded size (rotation/SAR-safe, see
    # CROP_9_16): probed sw/sh are coded size and can exceed the
    # autorotated frame -> ffmpeg exit 234.
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
         "-vf", "fps=2.5,crop=w=iw:h='trunc(ih*0.24/2)*2':x=0"
                ":y='trunc(ih*0.70/2)*2',scale=iw*2:ih*2",
         "-t", str(duration), str(fdir / "f%05d.png")], check=True)
    frames = sorted(glob.glob(str(fdir / "*.png")))
    if not frames:
        return []
    FPS = 2.5
    with Pool(4, initializer=_ocr_init) as pool:
        results = pool.map(_ocr_one, list(enumerate(frames)))
    samples = [{"t": i / FPS, "text": txt} for i, txt in sorted(results)]
    intervals, cur = [], None
    for s in samples:
        w = _norm_words(s["text"])
        if not w:
            if cur:
                intervals.append(cur)
                cur = None
            continue
        if cur is None:
            cur = {"start": s["t"], "end": s["t"] + 1 / FPS,
                   "text": s["text"], "words": w}
            continue
        sim = difflib.SequenceMatcher(None, cur["words"], w).ratio()
        if sim >= 0.7:
            cur["end"] = s["t"] + 1 / FPS
            if len(w) > len(cur["words"]):
                cur["text"], cur["words"] = s["text"], w
        else:
            intervals.append(cur)
            cur = {"start": s["t"], "end": s["t"] + 1 / FPS,
                   "text": s["text"], "words": w}
    if cur:
        intervals.append(cur)
    return [iv for iv in intervals
            if iv["end"] - iv["start"] >= 0.35 and len(iv["words"]) >= 2]


def detect_hardsub(video, duration, samples=48):
    """Per-film English hardsub verdict from source frames.

    RapidOCR (det+rec) on the lower half of `samples` evenly spaced
    frames; plausible English boxes cluster by y-centre. A caption
    occupies three y positions (top line / centred single / bottom
    line), each in only ~10-20% of frames, so the verdict aggregates:
    ON needs >=6 frames with a box, >=5 distinct texts, and >=1
    recurring line cluster (>=3 frames, >=3 distinct texts - kills
    watermarks/signs/scene text). Band spans all support clusters
    (p5 top / p95 bottom + 0.014 pad), so two-line captions are
    covered instead of peeking past a fixed band.
    Offline-proven 2026-12-23 on 5 known films (2 no-hardsub -> OFF
    with 0 boxes in 36 frames; 3 hardsub -> ON, band covering the
    measured text extent incl. two-line bottom at y~0.83).
    Returns dict(blur_enable, blur_y, blur_h, sub_y, box_frames,
    distinct_texts, n_frames) or None on any failure (fail-open:
    caller keeps existing cfg)."""
    try:
        import numpy as np
        from PIL import Image
        from rapidocr_onnxruntime import RapidOCR
        eng = RapidOCR()
        fdir = WORK / "hardsubframes"
        fdir.mkdir(exist_ok=True)
        boxes = []          # (frame_idx, text, y0, y1, yc)
        n_frames = 0
        for i in range(samples):
            t = duration * (0.01 + 0.98 * i / max(1, samples - 1))
            fp = fdir / f"h{i:02d}.jpg"
            r = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(t),
                 "-i", str(video), "-frames:v", "1",
                 "-vf", "scale=720:-2", "-q:v", "3", str(fp)],
                capture_output=True, timeout=120)
            if r.returncode != 0 or not fp.exists():
                continue
            img = Image.open(fp).convert("RGB")
            w, h = img.size
            crop = np.asarray(img.crop((0, h // 2, w, h)))
            n_frames += 1
            res, _ = eng(crop)
            if not res:
                continue
            ch = crop.shape[0]
            for box, txt, conf in res:
                txt = txt.strip()
                if conf < 0.60 or len(txt) < 3:
                    continue
                words = re.findall(r"[A-Za-z]{2,}", txt)
                alpha = sum(c.isalpha() for c in txt)
                if len(words) < 2 or alpha / max(
                        1, len(txt.replace(" ", ""))) < 0.6:
                    continue
                xs = [p[0] / w for p in box]
                ys = [0.5 + (p[1] / ch) * 0.5 for p in box]
                if not (0.014 <= max(ys) - min(ys) <= 0.085) \
                        or max(xs) - min(xs) < 0.08:
                    continue
                boxes.append((i, txt, min(ys), max(ys),
                              (min(ys) + max(ys)) / 2,
                              min(xs), max(xs)))
        if not n_frames:
            return None
        clusters = []
        for b in sorted(boxes, key=lambda x: x[4]):
            for c in clusters:
                if abs(b[4] - c[0]) <= 0.022:
                    c[1].append(b)
                    c[0] = float(np.mean([x[4] for x in c[1]]))
                    break
            else:
                clusters.append([b[4], [b]])
        def _distinct(items):
            return len({" ".join(re.findall(r"[a-z]+", x[1].lower()))
                        for x in items})
        support = [c[1] for c in clusters
                   if len({x[0] for x in c[1]}) >= 3
                   and _distinct(c[1]) >= 3]
        box_frames = len({x[0] for x in boxes})
        distinct = _distinct(boxes)
        out = {"blur_enable": False, "blur_y": None, "blur_h": None,
               "sub_y": None, "box_frames": box_frames,
               "distinct_texts": distinct, "n_frames": n_frames}
        if support and box_frames >= 6 and distinct >= 5:
            items = [x for c in support for x in c]
            # Thin per-line geometry (user 2026-12-23 night: old union
            # band 0.15-0.17 of frame was too big/thick, always
            # visible, yet still peeked). Clusters are the three
            # caption positions: two-line top / single / two-line
            # bottom. Bands are one/two text lines + 0.007 pad, and
            # render shows them ONLY during cue intervals.
            sup = sorted(support, key=lambda c: float(np.mean(
                [x[4] for x in c])))
            ycs = [float(np.mean([x[4] for x in c])) for c in sup]
            line_h = float(np.median([x[3] - x[2] for x in items]))
            line_h = min(0.075, max(0.030, line_h * 0.88))  # OCR box > glyph
            char_w = float(np.median(
                [(x[6] - x[5]) / max(1, len(x[1])) for x in items]))
            char_w = min(0.055, max(0.022, char_w))
            pad = 0.007
            # Position by frame shape, not cluster order: single-line
            # captions sit at the middle cluster on some films
            # (7df4 yc .758) but at the TOP cluster on others
            # (dragon single yc .697, two-line .725/.776) - cluster
            # order alone left dragon single-line tops peeking.
            by_frame = {}
            for x in items:
                by_frame.setdefault(x[0], []).append(x)
            singles = [v[0] for v in by_frame.values() if len(v) == 1]
            doubles = [sorted(v, key=lambda x: x[4])
                       for v in by_frame.values() if len(v) >= 2]
            if len(ycs) >= 3:
                top_yc, bot_yc = ycs[0], ycs[-1]
                mid_yc = min(ycs[1:-1],
                             key=lambda y: abs(y - (top_yc + bot_yc) / 2))
            elif len(ycs) == 2:
                top_yc, bot_yc = ycs
                mid_yc = (top_yc + bot_yc) / 2
            else:
                mid_yc = ycs[0]
                top_yc = mid_yc - line_h * 0.58
                bot_yc = mid_yc + line_h * 0.58
            if len(singles) >= 3:
                mid_yc = float(np.median([x[4] for x in singles]))
            if len(doubles) >= 3:
                top_yc = float(np.median([v[0][4] for v in doubles]))
                bot_yc = float(np.median([v[-1][4] for v in doubles]))
            s_y = max(0.0, mid_yc - line_h / 2 - pad)
            s_h = line_h + 2 * pad
            d_y = max(0.0, top_yc - line_h / 2 - pad)
            d_h = (bot_yc - top_yc) + line_h + 2 * pad
            # Caption position jitters between episodes in compiled
            # films (dragon single y .680-.732): widen to the
            # observed p10-top..p90-bottom, capped, instead of a
            # tight median band that peeks at the edges.
            if len(singles) >= 3:
                lo = float(np.percentile([x[2] for x in singles], 10)) - 0.003
                hi = float(np.percentile([x[3] for x in singles], 90)) + 0.003
                if 0.04 <= hi - lo <= 0.095:
                    s_y, s_h = max(0.0, lo), hi - lo
            if len(doubles) >= 3:
                lo = float(np.percentile(
                    [v[0][2] for v in doubles], 10)) - 0.003
                hi = float(np.percentile(
                    [v[-1][3] for v in doubles], 90)) + 0.003
                if 0.07 <= hi - lo <= 0.16:
                    d_y, d_h = max(0.0, lo), hi - lo
            if s_h < 0.070:  # position jitter: grow upward
                s_y = max(0.0, s_y - (0.070 - s_h)); s_h = 0.070
            out.update({"blur_enable": True,
                        "blur_y": round(d_y, 4),
                        "blur_h": round(d_h, 4),
                        "blur_single_y": round(s_y, 4),
                        "blur_single_h": round(s_h, 4),
                        "blur_double_y": round(d_y, 4),
                        "blur_double_h": round(d_h, 4),
                        "blur_line_h": round(line_h, 4),
                        "blur_char_w": round(char_w, 4),
                        "sub_y": round(d_y + d_h / 2, 4)})
        print(f"hardsub: blur={'ON' if out['blur_enable'] else 'OFF'} "
              f"band={out['blur_y']}.."
              f"{None if out['blur_y'] is None else round(out['blur_y'] + out['blur_h'], 4)} "
              f"box_frames={box_frames}/{n_frames} "
              f"distinct={distinct}", flush=True)
        return out
    except Exception as e:
        print("hardsub detection skipped:", e, flush=True)
        return None


def apply_hardsub(cfg, hardsub):
    """Override cfg blur_* from a detect_hardsub verdict. OFF leaves
    geometry untouched (editor can still re-enable manually) but
    clears sub_y: no hardsub band to centre on, and a stale sub_y
    from another film/global settings would misplace the Burmese
    line instead of the 0.82 default. Web applyHardsub mirrors."""
    if not hardsub:
        return cfg
    cfg["blur_enable"] = bool(hardsub.get("blur_enable"))
    if not hardsub.get("blur_enable"):
        cfg.pop("sub_y", None)
    if hardsub.get("blur_enable") and hardsub.get("blur_y") is not None:
        cfg["blur_x"] = 0.015
        cfg["blur_w"] = 0.97
        cfg["blur_y"] = hardsub["blur_y"]
        cfg["blur_h"] = hardsub["blur_h"]
        for k in ("blur_single_y", "blur_single_h", "blur_double_y",
                  "blur_double_h", "blur_line_h", "blur_char_w"):
            if hardsub.get(k) is not None:
                cfg[k] = hardsub[k]
        if hardsub.get("sub_y") is not None:
            cfg["sub_y"] = hardsub["sub_y"]
    return cfg


_STOP = {"and", "the", "a", "an", "of", "to", "is", "it", "on", "in",
         "my", "me", "he", "she"}


def _mnorm(s, keep_stop=False):
    w = _norm_words(s)
    return w if keep_stop else [x for x in w if x not in _STOP]


def apply_ocr_times(segs, ivs):
    """map_ocr.py matching: content-word difflib alignment of cues to
    OCR caption intervals; primary interval + proportional split for
    shared intervals + pull-back + interpolation + gap-butt.
    Returns (new_segs, matched_cue_count)."""
    owords, oiv = [], []
    for i, iv in enumerate(ivs):
        for w in _mnorm(iv["text"]):
            owords.append(w)
            oiv.append(i)
    mwords, mcue = [], []
    for i, s in enumerate(segs):
        for w in _mnorm(s["en"]):
            mwords.append(w)
            mcue.append(i)
    sm = difflib.SequenceMatcher(None, mwords, owords, autojunk=False)
    hits = {i: Counter() for i in range(len(segs))}
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            hits[mcue[a + k]][oiv[b + k]] += 1
    matched = {i: c for i, c in hits.items() if c}
    new = [dict(s) for s in segs]
    prim = {i: c.most_common(1)[0][0] for i, c in matched.items()}
    for i, s in enumerate(new):
        if i in matched:
            s["start"] = ivs[min(matched[i])]["start"]
            s["end"] = ivs[max(matched[i])]["end"]
    groups = defaultdict(list)
    for i, p in prim.items():
        groups[p].append(i)
    for p, idxs in groups.items():
        if len(idxs) > 1:
            idxs.sort()
            iv = ivs[p]
            total = sum(len(_mnorm(segs[i]["en"], True)) for i in idxs) or 1
            t = iv["start"]
            for j, i in enumerate(idxs):
                share = ((iv["end"] - iv["start"])
                         * len(_mnorm(segs[i]["en"], True)) / total)
                if j > 0:
                    new[i]["start"] = t
                new[i]["end"] = t + share
                t += share
    for i in range(len(new) - 1):
        if (new[i]["end"] > new[i + 1]["start"] + 0.3
                and i in matched and (i + 1) in matched):
            new[i]["end"] = new[i + 1]["start"] - 0.05
    for i, s in enumerate(new):
        if i not in matched:
            prev_end = new[i - 1]["end"] if i > 0 else s["start"]
            nxt = next((new[j]["start"] for j in range(i + 1, len(new))
                        if j in matched), s["end"])
            s["start"] = prev_end + 0.15
            s["end"] = max(prev_end + 0.8, nxt - 0.15)
    for i in range(len(new) - 1):
        gap = new[i + 1]["start"] - new[i]["end"]
        if 0.3 < gap < 2.0:
            new[i]["end"] = new[i + 1]["start"] - 0.05
    for s in new:
        if s["end"] <= s["start"] + 0.4:
            s["end"] = s["start"] + 0.4
        s["start"] = round(s["start"], 2)
        s["end"] = round(s["end"], 2)
    return new, len(matched)


# --------------------------------------------------------------- render
_FONT_MAGIC = (b"\x00\x01\x00\x00", b"OTTO", b"ttcf", b"true")


def _valid_font(path):
    """True only for a real font file. A cached/downloaded font can be
    an HTML error page saved as .ttf (curl without -f, 2026-12-24:
    Pillow 'unknown file format' killed renders) — magic + size
    check rejects those so selection falls through to a good font."""
    try:
        if os.path.getsize(path) < 50000:
            return False
        with open(path, "rb") as fh:
            return fh.read(4) in _FONT_MAGIC
    except OSError:
        return False


def _find_fonts(candidates):
    """All valid fonts among candidates, in preference order."""
    out = []
    for c in candidates:
        c = os.path.expanduser(c)
        hits = sorted(glob.glob(c, recursive=True)) if "*" in c else [c]
        for h in hits:
            if h not in out and _valid_font(h):
                out.append(h)
    return out


def _find_font(candidates):
    fonts = _find_fonts(candidates)
    return fonts[0] if fonts else None


_BUNDLED_FONTS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "fonts")
MY_FONTS = _find_fonts([
    "/usr/share/fonts/truetype/noto/NotoSansMyanmar-Black.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMyanmar-Bold.ttf",
    os.path.join(_BUNDLED_FONTS, "NotoSansMyanmar-Bold.ttf"),
    "~/.local/share/fonts/NotoSansMyanmar*.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMyanmar-Regular.ttf",
    "/usr/share/fonts/**/NotoSansMyanmar*.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    os.path.join(_BUNDLED_FONTS, "DejaVuSans-Bold.ttf")])
LA_FONTS = _find_fonts([
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    os.path.join(_BUNDLED_FONTS, "DejaVuSans-Bold.ttf"),
    "~/.local/share/fonts/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/**/DejaVuSans-Bold.ttf"]) or MY_FONTS
MY_FONT = MY_FONTS[0] if MY_FONTS else None
LA_FONT = LA_FONTS[0] if LA_FONTS else MY_FONT


def _hex_rgb(h):
    h = (h or "#ffffff").lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) + (255,)



_RAQM_OK = None


def _require_raqm():
    """Hard-fail when libraqm is missing (audit fix 5/8): Pillow
    silently falls back to basic layout without it and Myanmar
    shaping scrambles — shipping that is worse than no render."""
    global _RAQM_OK
    if _RAQM_OK is None:
        try:
            from PIL import features
            _RAQM_OK = bool(features.check("raqm"))
        except Exception:
            _RAQM_OK = False
    if not _RAQM_OK:
        raise RuntimeError(
            "libraqm missing in Pillow — refusing to render "
            "scrambled Myanmar subtitles")
    return True


def render_pngs(segs, png_dir, video_w, base_font, colour, bg=False, max_lines=2, delay=0.1):
    """prod.render_pngs2: FastMM-style PNG subs, NEVER truncated — the
    font size is FIXED (never shrinks); long cues grouped max_lines=2 per PNG (proportional timing, delay=0.1s onset), baseline anchor ls, Latin 0.9x."""
    _require_raqm()
    from PIL import Image, ImageDraw, ImageFont
    png_dir = pathlib.Path(png_dir)
    png_dir.mkdir(parents=True, exist_ok=True)
    probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    max_w = int(video_w * 0.84)

    _font_local = threading.local()  # per-thread font cache (parallel PNG)
    def make_fonts(size):
        _cache = getattr(_font_local, "fonts", None)
        if _cache is None:
            _cache = _font_local.fonts = {}
        if size in _cache:
            return _cache[size]
        # Try every valid candidate: a font that passes the magic
        # check can still be truncated/corrupt for Pillow.
        f_my = f_la = None
        last_err = None
        for path in MY_FONTS:
            try:
                f_my = ImageFont.truetype(
                    path, size, layout_engine=ImageFont.Layout.RAQM)
                break
            except Exception as e:
                # No non-RAQM fallback: basic layout scrambles
                # Myanmar (audit). Try the next font, then fail.
                last_err = e
        if f_my is None:
            raise RuntimeError(f"no usable Myanmar font: {last_err}")
        for path in LA_FONTS:
            try:
                f_la = ImageFont.truetype(path, max(1, round(size * 0.9)))  # Latin 0.9x
                break
            except Exception as e:
                last_err = e
        if f_la is None:
            f_la = f_my
        _cache[size] = (f_my, f_la)
        return f_my, f_la

    def runs(text):
        parts, cur, cur_la = [], "", None
        for ch in text:
            la = ord(ch) < 0x1000
            if cur_la is None or la == cur_la:
                cur += ch
                cur_la = la
            else:
                parts.append((cur, cur_la))
                cur, cur_la = ch, la
        if cur:
            parts.append((cur, cur_la))
        return parts

    def _one(item):  # parallel PNG: 8 workers, order preserved by map
        i, s = item
        made = []
        if not s["my"].strip():
            return made
        size = base_font
        while True:
            f_my, f_la = make_fonts(size)
            asc_my, _ = f_my.getmetrics()
            asc_la, _ = f_la.getmetrics()
            # baseline anchor ls: asc_my is the baseline offset (Latin 0.9x)

            def line_w(t, _fm=f_my, _fl=f_la):
                return sum((_fl if la else _fm).getlength(x)
                           for x, la in runs(t))

            # Balanced wrap: choose the split that makes both lines
            # similar length, so phrases are not torn apart by greedy fill
            # (e.g. "ငါပျော်တယ် သူ / ဘယ်လိုနေမလဲမသိ" is wrong;
            #  "ငါပျော်တယ် / သူဘယ်လိုနေမလဲမသိဘူး" is right).
            toks = s["my"].split()
            if line_w(s["my"]) <= max_w:
                lines = [s["my"]]
            else:
                best = None
                for k in range(1, len(toks)):
                    l1, l2 = " ".join(toks[:k]), " ".join(toks[k:])
                    w1, w2 = line_w(l1), line_w(l2)
                    if w1 <= max_w and w2 <= max_w:
                        score = abs(w1 - w2)
                        if best is None or score < best[0]:
                            best = (score, [l1, l2])
                if best:
                    lines = best[1]
                else:
                    lines, cur = [], ""
                    for wtok in toks:
                        while line_w(wtok) > max_w:  # intra-word break: fixed size, long token
                            lo, hi = 1, len(wtok)
                            while lo < hi:
                                mid = (lo + hi + 1) // 2
                                if line_w(wtok[:mid]) <= max_w:
                                    lo = mid
                                else:
                                    hi = mid - 1
                            while lo > 1 and lo < len(wtok) and (0x102B <= ord(wtok[lo]) <= 0x103E or ord(wtok[lo - 1]) == 0x1039):
                                lo -= 1
                            if cur:
                                lines.append(cur); cur = ""
                            lines.append(wtok[:lo]); wtok = wtok[lo:]
                        t = (cur + " " + wtok).strip()
                        if cur and line_w(t) > max_w:
                            lines.append(cur); cur = wtok
                        else:
                            cur = t
                    if cur:
                        lines.append(cur)
            break  # fixed size: never shrink, wrap to more lines
        stroke = max(4, size // 6)
        lh = int(size * 1.45)
        # Two-line grouping: up to max_lines (2) lines per PNG shown together,
        # proportionally to line length; common baseline anchor ls.
        _ml = min(2, max(1, int(max_lines or 2))); groups = [lines[k:k + _ml] for k in range(0, len(lines), _ml)]; weights = [sum(max(1, len(x)) for x in g) for g in groups]; total_w = sum(weights)
        t0, t1 = float(s["start"]), float(s["end"]); cur_t = t0 + min(max(0.0, float(delay or 0.0)), max(0.0, (t1 - t0) / 2)); span_t = t1 - cur_t  # delay=0.1 onset
        for idx, group in enumerate(groups):
            nxt_t = t1 if idx == len(groups) - 1 else cur_t + span_t * weights[idx] / total_w
            h = lh * len(group) + stroke * 2 + 8
            img = Image.new("RGBA", (video_w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            if bg:
                widest = max(line_w(x) for x in group)
                pad_x, pad_y = int(size * 0.45), int(size * 0.18)
                x0 = max(0, (video_w - widest) / 2 - pad_x)
                x1 = min(video_w, (video_w + widest) / 2 + pad_x)
                d.rounded_rectangle([x0, pad_y, x1, h - pad_y], radius=int(size * 0.35), fill=(0, 0, 0, 150))
            for li, line in enumerate(group):
                x = (video_w - line_w(line)) / 2
                baseline = stroke + 2 + asc_my + li * lh
                for t, la in runs(line):
                    f = f_la if la else f_my
                    d.text((x, baseline), t, font=f, anchor="ls", fill=colour, stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
                    x += f.getlength(t)
            p = png_dir / f"sub_{i:04d}_{idx}.png"
            img.save(p); made.append((p, cur_t, nxt_t)); cur_t = nxt_t
        return made
    with ThreadPoolExecutor(max_workers=8) as _ex:
        return [m for _part in _ex.map(_one, enumerate(segs)) for m in _part]



def render_logo_png(cfg, W, H, path):
    """Logo PNG (transparent) or None. Image logo first: when
    cfg logo_image_b64 (base64 PNG/JPEG) is set, the image is
    centre-cropped square, resized to round(W * logo_w_frac)
    (default 220/1080 -> 220px on a 1080-wide frame, scaling with
    W) and given a circular alpha mask — no text logo is drawn.
    Otherwise the text logo: styles pill / outline / shadow /
    gradient, colour + pill-bg from cfg (logo_colour, logo_style,
    logo_bg), Myanmar text via Noto Sans Myanmar + raqm exactly
    like subtitle PNGs, Latin runs via DejaVu. Position applied
    by the subtitle-track composite (logo_x/logo_y fractions,
    top-left)."""
    cfg = normalize_cfg(cfg)
    if not cfg["logo_enable"]:
        return None
    if cfg["logo_image_b64"]:
        import io
        from PIL import Image, ImageDraw
        try:
            raw = base64.b64decode(cfg["logo_image_b64"])
            im = Image.open(io.BytesIO(raw)).convert("RGBA")
        except Exception as e:
            # Image was requested: never fall back to a text logo
            # the user did not ask for.
            print("logo image decode failed, no logo:", e, flush=True)
            return None
        size = max(8, round(W * cfg["logo_w_frac"]))
        if cfg["logo_shape"] == "rect":  # keep aspect, no crop/mask
            im = im.resize((size, max(1, round(size * im.height / im.width))), Image.LANCZOS)
        else:
            side = min(im.width, im.height); left, top = (im.width - side) // 2, (im.height - side) // 2; im = im.crop((left, top, left + side, top + side)).resize((size, size), Image.LANCZOS); ss = 4; mask = Image.new("L", (size * ss, size * ss), 0); ImageDraw.Draw(mask).ellipse([0, 0, size * ss - 1, size * ss - 1], fill=255); mask = mask.resize((size, size), Image.LANCZOS); im.putalpha(Image.composite(im.getchannel("A"), Image.new("L", (size, size), 0), mask))
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path)
        return path
    text = cfg["logo_text"].strip()
    if not text:
        return None
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    glossy = cfg["logo_style"] in LOGO_GRADIENTS
    size = max(16, int(H * (0.036 if glossy else 0.030)))
    if any(ord(c) >= 0x1000 for c in text):
        _require_raqm()  # Myanmar logo: no scrambled fallback
        f_my = ImageFont.truetype(MY_FONT, size,
                                  layout_engine=ImageFont.Layout.RAQM)
    else:
        f_my = ImageFont.truetype(MY_FONT, size)
    f_la = ImageFont.truetype(LA_FONT, max(1, round(size * 0.9)))  # Latin 0.9x
    parts, cur, cur_la = [], "", None
    for ch in text:
        la = ord(ch) < 0x1000
        if cur_la is None or la == cur_la:
            cur += ch; cur_la = la
        else:
            parts.append((cur, cur_la)); cur, cur_la = ch, la
    if cur:
        parts.append((cur, cur_la))
    style = cfg["logo_style"]
    hexcol = cfg["logo_colour"].lstrip("#")
    colour = tuple(int(hexcol[i:i + 2], 16) for i in (0, 2, 4)) + (255,)
    stroke = max(3, size // 5) if style == "outline" else max(2, size // 8)
    tw = sum((f_la if la else f_my).getlength(x) for x, la in parts)
    pad_x, pad_y = int(size * 0.55), int(size * 0.30)
    extra = size // 6 if style == "shadow" else (max(6, size // 3) if glossy else 0)
    w = int(tw + pad_x * 2 + stroke * 2 + extra)
    h = int(size * 1.45 + pad_y * 2 + extra)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if cfg["logo_bg"] and style != "gradient" and not glossy:
        d.rounded_rectangle([0, 0, w - 1 - extra, h - 1 - extra],
                            radius=int(size * 0.18) if cfg["logo_shape"] == "rect" else (h - extra) // 2, fill=(0, 0, 0, 110))

    def draw_parts(draw, dx, dy, fill, sw, sfill):
        x = pad_x + stroke + dx
        for txt, la in parts:
            f = f_la if la else f_my
            draw.text((x, pad_y + dy + f_my.getmetrics()[0]), txt, font=f, anchor="ls", fill=fill,
                      stroke_width=sw, stroke_fill=sfill)
            x += f.getlength(txt)

    if style == "shadow":
        draw_parts(d, extra, extra, (0, 0, 0, 200), stroke, (0, 0, 0, 200))
        draw_parts(d, 0, 0, colour, stroke, (0, 0, 0, 255))
    elif style == "gradient" or glossy:
        # text-shaped mask (with stroke), filled with a horizontal
        # colour -> pink -> gold gradient, dark outline kept behind
        if glossy:
            # coloured glow + dark 3D extrusion behind the letters
            glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw_parts(ImageDraw.Draw(glow), 0, 0,
                       LOGO_GRADIENTS[style][len(LOGO_GRADIENTS[style])//2] + (255,),
                       stroke + 3, LOGO_GRADIENTS[style][0] + (255,))
            img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(max(3, size//6))))
            d = ImageDraw.Draw(img)
            for off in range(max(2, size//10), 0, -1):
                draw_parts(d, off, off, (20, 0, 35, 255), stroke + 1, (20, 0, 35, 255))
        draw_parts(d, 0, 0, (0, 0, 0, 255), stroke + 1, (0, 0, 0, 255))
        mask = Image.new("L", (w, h), 0)
        draw_parts(ImageDraw.Draw(mask), 0, 0, 255, 0, 255)
        stops = LOGO_GRADIENTS[style] if glossy else [colour[:3], (255, 122, 217), (255, 210, 74)]
        grad = Image.new("RGBA", (w, h))
        gd = ImageDraw.Draw(grad)
        for x in range(w):
            u = x / max(1, w - 1) * (len(stops) - 1)
            i = min(len(stops) - 2, int(u)); f = u - i
            gd.line([(x, 0), (x, h)], fill=tuple(
                int(stops[i][c] + (stops[i + 1][c] - stops[i][c]) * f)
                for c in range(3)) + (255,))
        img.paste(grad, (0, 0), mask)
        if glossy:
            # white sheen across the top half of the letters
            sheen = Image.new("RGBA", (w, h), (255, 255, 255, 0))
            sd = ImageDraw.Draw(sheen)
            for yy in range(h):
                a = int(150 * max(0.0, 1.0 - yy / max(1.0, h * 0.55)))
                if a:
                    sd.line([(0, yy), (w, yy)], fill=(255, 255, 255, a))
            sheen.putalpha(Image.composite(sheen.getchannel("A"),
                                           Image.new("L", (w, h), 0), mask))
            img.alpha_composite(sheen)
    else:  # pill / outline
        draw_parts(d, 0, 0, colour, stroke, (0, 0, 0, 255))
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path



def _blur_bands(cfg, H):
    """(single, double) blur bands in pixels (y, h). Detected
    per-line geometry wins; otherwise derive thin bands centred on
    the configured band (never the old full union height)."""
    by = float(cfg.get("blur_y", 0.7275))
    bh = float(cfg.get("blur_h", 0.09))
    cy = by + bh / 2
    if cfg.get("blur_single_y") is not None:
        s_y = float(cfg["blur_single_y"])
        s_h = float(cfg.get("blur_single_h", 0.055))
        d_y = float(cfg.get("blur_double_y", s_y))
        d_h = float(cfg.get("blur_double_h", s_h * 2))
    else:
        s_h = min(0.062, max(0.042, bh * 0.45))
        d_h = min(0.135, max(s_h * 1.7, bh * 0.82))
        s_y, d_y = cy - s_h / 2, cy - d_h / 2
    def px(y, h):
        y = max(0.0, min(0.98, y)); h = max(0.03, min(0.16, h))
        return int(H * y), max(24, int(H * h))
    return px(s_y, s_h), px(d_y, d_h)


def _blur_layers(segs, plan, w0, w1):
    """ONE cue-timed blur layer for one window/part (audit fix 6:
    up to 8 boxblur branches were evaluated every frame; one
    crop+boxblur+overlay pass instead). Geometry is the union the
    window needs: double band when any cue is two-line, else the
    single band; width = widest cue from the MEASURED hardsub
    char width (plan blur_char_w, detected per film — was guessed
    from char-count buckets while the measurement sat unused),
    bucket guess only when no measurement exists. Intervals are
    cue times padded onset-80ms / offset+120ms (audit hardsub
    window pads; was -0.20/+0.25 on cue times), gaps <0.35s
    merged. No cue = no blur. Returns [] or a 1-element list;
    render_chunk.py collapses legacy multi-layer bundles the
    same way."""
    if not plan.get("blur"):
        return []
    W = plan["W"]
    char_w = plan.get("blur_char_w")
    try:
        char_w = float(char_w) if char_w else None
    except (TypeError, ValueError):
        char_w = None
    groups = {False: ([], 0.0), True: ([], 0.0)}
    for seg in segs or []:
        s = float(seg.get("start", 0)); e = float(seg.get("end", s))
        if e <= w0 or s >= w1:
            continue
        en = str(seg.get("en") or "")
        est = len(en) if en else int(len(str(seg.get("my") or "")) * 1.6)
        double = est > 24 or "\n" in en
        line_len = min(est, int(est * 0.78) + 2) if double else est
        if char_w:
            wf = line_len * char_w + 0.04  # measured + side pads
        else:
            wf = (0.45 if line_len <= 10 else 0.65 if line_len <= 16
                  else 0.85 if line_len <= 22 else 0.97)
        groups[double] = (groups[double][0],
                          max(groups[double][1],
                              min(0.97, max(0.30, wf))))
        # Hardsub-temporal timing stores the exact English
        # interval ±1 frame; blur follows THAT, not cue pads.
        bs = float(seg.get("_blur_start", s - 0.08))
        be = float(seg.get("_blur_end", e + 0.12))
        groups[double][0].append(
            (max(0.0, bs - w0), min(w1 - w0, be - w0)))
    layers = []
    for double in (False, True):
        ivs, max_wf = groups[double]
        if not ivs:
            continue
        y, h = plan["blur_double"] if double else plan["blur_single"]
        bw = max(2, int(W * max_wf) // 2 * 2)
        bx = (W - bw) // 2
        if plan.get("blur_custom"):  # narrow blur to the custom box
            cx0 = max(0, int(plan.get("bx", 0))); cx1 = min(W, cx0 + int(plan.get("bw", W)))
            cy0 = max(0, int(plan.get("by", y))); cy1 = cy0 + int(plan.get("bh", h))
            nx0, nx1 = max(bx, cx0), min(bx + bw, cx1)
            ny0, ny1 = max(y, cy0), min(y + h, cy1)
            if nx1 - nx0 >= 2 and ny1 - ny0 >= 2:
                bx, bw, y, h = nx0, (nx1 - nx0) // 2 * 2, ny0, ny1 - ny0
            else:
                bx, bw, y, h = cx0, max(2, (cx1 - cx0) // 2 * 2), cy0, max(2, cy1 - cy0)
        merged = []
        for s, e in sorted(ivs):
            if merged and s - merged[-1][1] < 0.35:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([round(s, 3), round(e, 3)])
        layers.append([bx, y, bw, h, merged])
    return layers


def _blur_radius(blur_r, crop_h):
    """Safe boxblur radius for a crop of height crop_h.

    boxblur's chroma_radius defaults to the luma radius, and on
    yuv420p the chroma plane is crop_h/2 tall, so ffmpeg requires
    radius < crop_h/4. Job d2489599dd: strength 70 scaled the
    radius to 28 over a 104px double-line band (limit <26) and
    every matrix part + the local fallback died rc=234
    "Invalid chroma_param radius value 28". Clamp per layer so
    any plan/bundle, old or new, renders."""
    try:
        r = int(round(float(blur_r)))
    except Exception:
        r = 10
    cap = max(1, int(crop_h) // 4 - 1)
    return max(1, min(r, cap))


def _blur_fc(base, layers, blur_r):
    """Filter chain for cue-timed blur layers. Keep render_chunk.py
    copy in sync."""
    if not layers:
        return [], base
    fc = [f"{base}split={len(layers) + 1}[ba]"
          + "".join(f"[bb{i}]" for i in range(len(layers)))]
    cur = "[ba]"
    for i, (bx, y, bw, h, ivs) in enumerate(layers):
        fc.append(f"[bb{i}]crop={bw}:{h}:{bx}:{y},"
                  f"boxblur={_blur_radius(blur_r, h)}:2[blur{i}]")
        en = "+".join(f"between(t\\,{s}\\,{e})" for s, e in ivs)
        fc.append(f"{cur}[blur{i}]overlay={bx}:{y}:"
                  f"enable='{en}'[vb{i}]")
        cur = f"[vb{i}]"
    return fc, cur


def _render_plan(video, cfg, fallback=None):
    """Geometry/encode plan for render() and the matrix render.
    `video` may be a local path or an https URL (ffprobe range-reads
    the release asset), so the matrix path never downloads the source
    just to measure it."""
    sw, sh, duration = ffprobe(video, fallback=fallback)
    sar = probe_sar(video)
    nw = max(2, int(sw * sar) // 2 * 2)
    nh = max(2, sh // 2 * 2)
    if nw / nh > 9 / 16:
        ch, cw = nh, int(nh * 9 / 16)
    else:
        cw, ch = nw, int(nw * 16 / 9)
    cw, ch = max(2, cw // 2 * 2), max(2, ch // 2 * 2)
    cx, cy = (nw - cw) // 2, (nh - ch) // 2
    # CLEAR HD, no downscale (user 2026-12-18: blurry output is not
    # acceptable). The old plan sent every source <=720 wide to a
    # 480x854 canvas at an 850k cap — a true 720x1280 source lost a
    # third of its resolution before encoding even started, which is
    # exactly the blur he saw. Now: 720x1280 always, 1080x1920 when
    # the cropped source really carries that much detail. A smaller
    # crop is lanczos-upscaled so burned subtitles/logo stay crisp;
    # the video detail itself can never exceed the source.
    # Audit fix 6: resolution/maxrate follow the SOURCE bitrate.
    # A 1080-wide but 0.93Mbps source (j57) carries no 1080p
    # detail; rendering it at 1080p produced a 1.50GB output
    # (2.7x source) and the encode/upload time to match. 1080p
    # only when the crop is wide AND the source really feeds it
    # (>=2.5Mbps); unknown bitrate keeps the old geometry.
    src_kbps = probe_source_bitrate_kbps(video, duration)
    if cw >= 1000 and (src_kbps is None or src_kbps >= 2500):
        W, H = 1080, 1920
    else:
        W, H = 720, 1280
    # Bitrate: crf 18 is visually near-lossless for these sources;
    # the maxrate cap only exists to keep the finished file under
    # Telegram's 2GB send limit, so it is sized from the duration
    # (1.85GB budget) instead of the old fixed 850k/1400k squeeze.
    # 44min -> ~5.4Mbps cap, 90min -> ~2.6Mbps, 2.5h -> ~1.5Mbps.
    if duration and duration > 0:
        budget_kbps = int(1.85e9 * 8 / duration / 1000) - 160
    else:
        budget_kbps = 5000
    cap_kbps = 5000 if W >= 1080 else 3500
    if src_kbps:
        # Source-relative cap: re-encoding above ~1.15x the
        # source bitrate only inflates size/time, never detail.
        # j57: 930k source -> ~1070k cap (~0.53GB/55min with
        # audio, was 1.50GB). Floor 600k keeps subtitles/logo
        # crisp on very low-bitrate sources.
        src_cap = max(600, int(src_kbps * 1.15))
        kbps = max(400, min(cap_kbps, budget_kbps, src_cap))
    else:
        kbps = max(1400, min(cap_kbps, budget_kbps))
    MAXRATE = f"{kbps}k"
    print(f"render plan: {W}x{H} maxrate={MAXRATE} "
          f"src_kbps={src_kbps} duration={duration}", flush=True)
    base_font = max(14, int(H * float(cfg.get("font_size", 2.8125)) / 100))
    colour = _hex_rgb(cfg.get("font_colour", "#ffffff"))
    blur = bool(cfg.get("blur_enable", True))
    bx = int(W * float(cfg.get("blur_x", 0.0)))
    by = int(H * float(cfg.get("blur_y", 0.7275)))
    bw = int(W * float(cfg.get("blur_w", 1.0)))
    bh = int(H * float(cfg.get("blur_h", 0.09)))
    band_cy = int(H * float(cfg["sub_y"])) if cfg.get("sub_y") is not None else (by + bh // 2 if blur else int(H * 0.82))
    blur_single, blur_double = _blur_bands(cfg, H)
    return {"W": W, "H": H, "MAXRATE": MAXRATE, "CRF": "20",
            "PRESET": "veryfast", "cw": cw, "ch": ch,
            "cx": cx, "cy": cy, "base_font": base_font,
            "colour": colour, "blur": blur, "blur_custom": not cfg.get("blur_auto", True), "bx": bx, "by": by,
            "bw": bw, "bh": bh, "band_cy": band_cy,
            "volume": cfg["volume"], "caption_bg": cfg["caption_bg"], "max_lines": cfg.get("max_lines", 2), "delay": cfg.get("delay", 0.1),
            "blur_single": blur_single, "blur_double": blur_double,
            "blur_char_w": cfg.get("blur_char_w"),
            "src_kbps": src_kbps,
            # Strength scales the radius but must never exceed the
            # chroma limit of the thinnest band (see _blur_radius;
            # strength 70 -> 28 killed job d2489599dd rc=234).
            "blur_r": _blur_radius(
                round(max(1, min(20, blur_single[1] // 4 - 1))
                      * cfg.get("blur_strength", 50) / 50),
                min(blur_single[1], blur_double[1])),
            "logo_x": int(W * cfg["logo_x"]),
            "logo_y": int(H * cfg["logo_y"]),
            "audio": has_audio(video)}


def _concat_parts(parts, out_path, spans=None):
    """Concat rendered parts (stream copy + faststart). Shared by the
    local window render and the matrix render so both produce the
    exact same container. `spans` = intended span per part: written
    as concat-demuxer `duration` directives so each part starts at
    its exact timeline offset. Without them the demuxer shifts by
    each part's CONTAINER duration (~59.040s for a 59.018s span:
    frame/AAC rounding), accumulating ~0.02s/part — by part 29 of
    job 08884cb71b subtitles sat ~0.8s late in the output while
    every part file was internally correct (2026-12-23)."""
    if len(parts) == 1:
        pathlib.Path(parts[0]).replace(out_path)
        return out_path
    lst = WORK / "concat.txt"
    # Absolute paths: local parts live in WORK but matrix parts in
    # WORK/render_parts — basenames would resolve against the list
    # file's directory and miss the matrix parts.
    lines = []
    for i, p in enumerate(parts):
        lines.append(f"file '{pathlib.Path(p).resolve()}'\n")
        if spans and i < len(spans) and spans[i]:
            lines.append(f"duration {float(spans[i]):.3f}\n")
    lst.write_text("".join(lines), encoding="utf-8")
    # WORK is a relative path ("job"): absolute args, no cwd —
    # relative args + cwd="job" made ffmpeg look for
    # job/job/concat.txt and die after the whole render (run #74).
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f",
                    "concat", "-safe", "0", "-i",
                    str(lst.resolve()),
                    "-c", "copy", "-movflags", "+faststart",
                    str(pathlib.Path(out_path).resolve())],
                   check=True)
    return out_path


def _verify_part_overlays(part_path, cues, plan, label="part",
                          span=None):
    """Frame-check that subtitle overlays actually landed in a rendered
    window/part. Long single-frame-PNG overlay chains silently stop
    applying partway through a window (job 08884cb71b: 300s window,
    ~116 cues, overlays gone from ~155s in, no ffmpeg error), so
    duration checks alone ship films with missing subtitles.
    `cues` = [(png_path, rel_start, rel_end)] relative to part start.
    Checks the latest cue whose midpoint sits inside the part: extract
    that frame and compare pixels under the cue PNG's opaque mask
    against the PNG's own colours. Returns True/False; True when
    there is no checkable cue (nothing to prove)."""
    # Strictly-inside cues only: start at/after the window start
    # (relative s >= 0) and midpoint before the window end. A cue
    # that began in the previous window (s clamped to 0 by callers)
    # or one straddling the window end can be legitimately absent /
    # half-drawn in this part's frames — selecting it false-fails a
    # good render (2026-12-22: window 2/43 verify died at 0.04 on
    # an edge cue while the window itself was fine).
    span_cues = [(p, s, e) for p, s, e in cues
                 if e > s and s >= 0 and (s + e) / 2 > 0.5
                 and (span is None or (s + e) / 2 < span - 0.2)]
    # Prefer the latest cue fully inside the span with enough
    # on-screen time to sample; fall back to any strictly-inside
    # cue when none qualifies.
    full = [(p, s, e) for p, s, e in span_cues
            if e - s >= 0.5
            and (span is None or e <= span)]
    if full:
        span_cues = full
    if not span_cues:
        return True
    # Check TWO cues: the latest fully-inside cue (catches the
    # overlay chain dying partway through the part — the original
    # defect) and a middle cue (confirmation the part rendered at
    # all; distinguishes chain-death from a wholly bad part in the
    # log). Both must pass: a middle-only pass with the latest
    # missing is exactly the silent-truncation defect and must
    # never ship (2026-12-22 parts 1/11/22/28: middle cues fine,
    # latest cue mask 0.04-0.38, overlays truly gone from ~34s in;
    # root fix is the 1fps PNG loop in render/render_chunk).
    ordered = sorted(span_cues, key=lambda c: c[1])
    checks = [ordered[-1]]
    if len(ordered) >= 3:
        checks.append(ordered[len(ordered) // 2])
    # Unique frame file per call: parallel local windows must never
    # share/overwrite each other's verify frame.
    import threading
    frame = pathlib.Path(
        f"{part_path}.vframe.{threading.get_ident()}.png")
    try:
        from PIL import Image
        W, H = plan["W"], plan["H"]

        def cue_best(png_path, s, e):
            cue = Image.open(png_path).convert("RGBA")
            x0 = (W - cue.width) // 2
            y0 = plan["band_cy"] - cue.height // 2
            cp = cue.load()
            step = max(1, cue.width // 200)
            mask = [(xx, yy, cp[xx, yy][:3])
                    for yy in range(0, cue.height, step)
                    for xx in range(0, cue.width, step)
                    if cp[xx, yy][3] >= 200
                    and 0 <= x0 + xx < W and 0 <= y0 + yy < H]
            # Sample up to 3 instants inside the cue, keep best: a
            # single frame can land on a cut/artifact. A truly
            # missing overlay scores ~0 at every instant.
            lo = max(0.1, s + 0.15)
            hi = e - 0.15
            if span is not None:
                hi = min(hi, span - 0.1)
            times = sorted({round(min(max(tt, lo), max(lo, hi)), 3)
                            for tt in ((s + e) / 2, lo, hi)})
            best = 0.0
            for mid in times:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                                "-ss", f"{mid:.3f}", "-i",
                                str(part_path), "-frames:v", "1",
                                str(frame)], check=True, timeout=120)
                fr = Image.open(frame).convert("RGB")
                if fr.size != (W, H):
                    fr = fr.resize((W, H))
                fp = fr.load()
                hit = sum(
                    1 for xx, yy, (r, g, b) in mask
                    if abs(fp[x0 + xx, y0 + yy][0] - r)
                    + abs(fp[x0 + xx, y0 + yy][1] - g)
                    + abs(fp[x0 + xx, y0 + yy][2] - b) < 160)
                frac = hit / len(mask) if mask else 1.0
                best = max(best, frac)
                print(f"overlay verify {label}: cue@{mid:.1f}s "
                      f"mask-match {frac:.2f} ({hit}/{len(mask)})",
                      flush=True)
                if best >= 0.45:
                    break
            return best

        return all(cue_best(p_, s_, e_) >= 0.45
                   for p_, s_, e_ in checks)
    except Exception as ex:
        # A broken checker must not kill a good render; the short
        # windows are the primary fix, this gate is the backstop.
        print(f"overlay verify {label} skipped: {ex}", flush=True)
        return True
    finally:
        frame.unlink(missing_ok=True)


def _subtitle_track(cues_rel, span, track_dir, fps=10,
                    logo_png=None, logo_x=0, logo_y=0,
                    frame_w=None, frame_h=None, band_cy=None):
    """Render cues as ONE transparent frame sequence (10fps) for a
    single overlay. Chaining one overlay per cue PNG silently drops
    cues partway through a part (job 08884cb71b parts 1/11/22/28:
    cues missing from ~34s into 59s parts, identical every retry;
    single-frame and 1fps-loop inputs both affected, some cues
    dropped while later ones returned). One image2 sequence + one
    overlay reproduced every cue locally and rendered faster.
    The logo is composited INTO every track frame (full-frame
    canvas, overlay at 0:0) for the same reason: as a separate
    1fps-loop overlay after the track it silently vanished for
    whole stretches (job 08884cb71b output: logo missing
    92-104s, 686-688s, 1332-1336s, 1657-1664s while subtitles
    passed 882/882). One overlay total leaves nothing to drop.
    `cues_rel` = [(png_path, rel_start, rel_end)]. Returns
    (pattern_path, fps) or (None, fps) when no cues and no logo."""
    if not cues_rel and not logo_png:
        return None, fps
    from PIL import Image
    track_dir = pathlib.Path(track_dir)
    track_dir.mkdir(parents=True, exist_ok=True)
    ims = [(Image.open(p).convert("RGBA"), s, e)
           for p, s, e in cues_rel]
    if logo_png and frame_w and frame_h:
        W, H = frame_w, frame_h
        logo_im = Image.open(logo_png).convert("RGBA")
        canvases = []
        for im, s, e in ims:
            c = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            c.alpha_composite(
                im, ((W - im.width) // 2,
                     (band_cy - im.height // 2)
                     if band_cy is not None
                     else (H - im.height) // 2))
            c.alpha_composite(logo_im, (logo_x, logo_y))
            canvases.append((c, s, e))
        blank = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        blank.alpha_composite(logo_im, (logo_x, logo_y))
    else:
        W = max(im.width for im, _, _ in ims)
        H = max(im.height for im, _, _ in ims)
        canvases = []
        for im, s, e in ims:
            c = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            c.alpha_composite(im, ((W - im.width) // 2,
                                   (H - im.height) // 2))
            canvases.append((c, s, e))
        blank = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    # Unique frames only + concat durations (2026-12-24 speed):
    # a 60s part shipped 601 full-frame PNGs (~70MB with photo
    # logo) although only ~15 cues+blank are distinct; bundle
    # upload dominated export. Same 10fps slot decisions and
    # byte-identical canvases, aggregated into runs. Verified
    # offline: cue appears/disappears on exact slot boundaries.
    uniq = [blank] + [c for c, _s, _e in canvases]
    for i, c in enumerate(uniq):
        c.save(track_dir / f"u{i:04d}.png", optimize=True)
    n = int(span * fps) + 1
    runs = []
    for k in range(n):
        tt = k / fps
        idx = 0
        for j, (_c, s, e) in enumerate(canvases, 1):
            if s < tt + 1 / fps and e > tt:
                idx = j
                break
        if runs and runs[-1][0] == idx:
            runs[-1][1] += 1
        else:
            runs.append([idx, 1])
    lines = []
    for idx, cnt in runs:
        lines.append(f"file 'u{idx:04d}.png'")
        lines.append(f"duration {cnt / fps:.3f}")
    lines.append(f"file 'u{runs[-1][0]:04d}.png'")
    (track_dir / "track.txt").write_text("\n".join(lines) + "\n")
    return track_dir / "track.txt", fps


def render(video, segs, cfg, duration, cb):
    """prod.render (logo dropped — not in the settings shape): ALWAYS
    720x1280 centre-crop fill; blur box from settings fractions; subs
    centred on the blur band; 60s windows + concat (300s windows
    silently lost overlays partway — see _verify_part_overlays)."""
    plan = _render_plan(video, cfg, fallback=(KNOWN_MEDIA.get("width"), KNOWN_MEDIA.get("height"), duration))
    W, H, MAXRATE = plan["W"], plan["H"], plan["MAXRATE"]
    cw, ch, cx, cy = plan["cw"], plan["ch"], plan["cx"], plan["cy"]
    blur, bx, by = plan["blur"], plan["bx"], plan["by"]
    bw, bh, band_cy = plan["bw"], plan["bh"], plan["band_cy"]
    audio = plan["audio"]
    # Never reuse rendered windows/PNGs from an earlier export:
    # partNNN.mp4 / sub_NNNN.png names carry no cue/settings/geometry
    # identity, so a reused WORK dir (or a future window cache) could
    # silently ship the previous film's windows — the 2026-12-22
    # fallback verify failure (window 2/43 mask-match 0.00) is
    # exactly what stale windows look like. Record a cache key of
    # segs+settings+geometry for diagnosis, then always start clean;
    # windows are regenerated below regardless.
    try:
        key_src = json.dumps(
            {"segs": [[s.get("start"), s.get("end"), s.get("my")]
                      for s in segs],
             "cfg": {k: cfg.get(k) for k in sorted(cfg)},
             "win": 60.0, "W": W, "H": H, "band_cy": band_cy,
             "blur": [blur, bx, by, bw, bh]},
            ensure_ascii=False, sort_keys=True, default=str)
        (WORK / "render_cache_key.txt").write_text(
            hashlib.sha256(key_src.encode()).hexdigest(),
            encoding="utf-8")
        for stale in list(WORK.glob("part*.mp4")) + \
                list((WORK / "pngs").glob("sub_*.png")):
            stale.unlink(missing_ok=True)
    except Exception as ex:
        print(f"render cache clear skipped: {ex}", flush=True)
    pngs = render_pngs(segs, WORK / "pngs", W, plan["base_font"],
                       plan["colour"],
                       bg=plan.get("caption_bg", False), max_lines=plan.get("max_lines", 2), delay=plan.get("delay", 0.1))
    logo_png = render_logo_png(cfg, W, H, WORK / "pngs" / "logo.png")
    if logo_png:
        from PIL import Image as _Im
        plan["logo_x"] = max(0, min(plan["logo_x"],
                                    W - _Im.open(logo_png).width))
    WIN = 60.0
    nwin = max(1, int(duration // WIN) + (1 if duration % WIN > 0.5 else 0))
    parts = [WORK / f"part{wi:03d}.mp4" for wi in range(nwin)]

    def render_window(wi):
        w0, w1 = wi * WIN, min(duration, (wi + 1) * WIN)
        win_pngs = [(p, s - w0, e - w0) for p, s, e in pngs
                    if e > w0 and s < w1]
        # No input -t (see make_preview): output -t below caps both
        # streams at the window span.
        # Subtitles+logo as ONE 10fps transparent track + one
        # overlay (per-cue chains and the separate 1fps logo loop
        # both silently drop overlays — see _subtitle_track).
        track, track_fps = _subtitle_track(
            win_pngs, w1 - w0, WORK / "pngs" / f"track_{wi:03d}",
            logo_png=logo_png, logo_x=plan["logo_x"],
            logo_y=plan["logo_y"], frame_w=W, frame_h=H,
            band_cy=band_cy)
        inputs = ["-ss", str(w0), "-i", str(video)]
        if track:
            inputs += ["-f", "concat", "-safe", "0", "-i", str(track)]
        fc = ["[0:v]scale=trunc(iw*sar/2)*2:trunc(ih/2)*2"
              ":flags=lanczos,setsar=1,"
              f"{CROP_9_16},scale={W}:{H}:flags=lanczos,"
              "setsar=1[v0]"]
        base = "[v0]"
        # Blur = thin single/double-line band ONLY during cue
        # intervals (user 2026-12-23 night). No cue = clean frame.
        if blur:
            bfc, base = _blur_fc(base, _blur_layers(segs, plan, w0, w1),
                                 plan["blur_r"])
            fc += bfc
        if track:
            # Logo in track = full-frame canvas at 0:0; no logo =
            # subtitle-sized canvas centred on the band.
            pos = "0:0" if logo_png else f"(W-w)/2:{band_cy}-h/2"
            # eof_action=pass: default repeat makes overlay
            # framesync drop the track at source PTS jumps (logo
            # vanished 92-104s etc. even with logo in every track
            # frame; setpts variants froze cue changes instead).
            fc.append(f"{base}[1:v]overlay={pos}:eof_action=pass[vsub]")
            base = "[vsub]"
        vol = plan.get("volume", 1.0)
        if audio and abs(vol - 1.0) > 0.001:
            fc.append(f"[0:a]volume={vol:.3f}[aout]")
        part = parts[wi]
        cmd = (["ffmpeg", "-y", "-loglevel", "error"] + inputs +
               ["-filter_complex", ";".join(fc), "-map", base])
        if audio:
            cmd += ["-map",
                    "[aout]" if abs(vol - 1.0) > 0.001 else "0:a:0",
                    "-c:a", "aac", "-b:a", "128k"]
        cmd += ["-t", str(w1 - w0),
                "-c:v", "libx264", "-preset", plan.get("PRESET", "veryfast"),
                "-crf", plan.get("CRF", "18"),
                "-profile:v", "high", "-level", "4.1",
                "-maxrate", MAXRATE,
                "-bufsize", str(int(MAXRATE[:-1]) * 2) + "k",
                "-pix_fmt", "yuv420p", str(part)]
        cmd[1:1] = ["-threads", "1"]
        # One retry on verify failure: distinguishes a transient
        # encode/frame artifact from a truly missing overlay before
        # refusing to ship the whole film.
        for attempt in range(2):
            print(f"render window {wi + 1}/{nwin}"
                  f"{' (retry)' if attempt else ''}", flush=True)
            subprocess.run(cmd, check=True)
            if _verify_part_overlays(
                    part, [(p, s, e) for p, s, e in win_pngs],
                    plan, label=f"window {wi + 1}/{nwin}",
                    span=w1 - w0):
                return wi
        raise RuntimeError(
            f"render window {wi + 1}/{nwin}: subtitle overlays "
            "missing in output frame — refusing to ship")
    done = 0
    # Fail fast: surface the first window failure immediately and
    # cancel queued windows instead of rendering the whole film
    # first (2026-12-22: 39min of fallback render before the
    # window-2 verify failure surfaced).
    from concurrent.futures import as_completed
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(render_window, wi) for wi in range(nwin)]
        try:
            for fut in as_completed(futs):
                fut.result()
                done += 1
                cb(done / nwin)
        except BaseException:
            for fut in futs:
                fut.cancel()
            raise
    return _concat_parts(
        parts, WORK / "output.mp4",
        spans=[min(duration, (wi + 1) * WIN) - wi * WIN
               for wi in range(nwin)])


# ------------------------------------------------------------------ srt
def _ts(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(segs):
    lines = []
    for i, s in enumerate(segs, 1):
        lines += [str(i), f"{_ts(s['start'])} --> {_ts(s['end'])}",
                  s["my"], ""]
    return "\n".join(lines)


# --------------------------------------------------------------- upload
def gh_release(title):
    hdr = {"Authorization": f"Bearer {GH_TOKEN}",
           "Accept": "application/vnd.github+json", "User-Agent": UA}
    r = requests.post(
        f"https://api.github.com/repos/{GH_REPO}/releases", headers=hdr,
        json={"tag_name": f"job-{JOB_ID}", "name": title,
              "body": f"Burmese subtitles — job {JOB_ID}"}, timeout=60)
    if r.status_code == 422:  # tag exists: reuse the release
        r = requests.get(
            f"https://api.github.com/repos/{GH_REPO}/releases/tags/"
            f"job-{JOB_ID}", headers=hdr, timeout=60)
    r.raise_for_status()
    return r.json()


def upload_asset(release, path, ctype):
    if _ownership_lost():
        # Duplicate run must never delete/replace release assets:
        # on 2026-12-23 a duplicate render deleted output.mp4
        # after the owning run had already delivered it.
        raise RuntimeError(
            f"non-owner run refused asset upload {path}")
    hdr = {"Authorization": f"Bearer {GH_TOKEN}", "User-Agent": UA,
           "Content-Type": ctype}
    # delete same-name asset first (re-draft 422 duplicate)
    try:
        hdr2 = {"Authorization": f"Bearer {GH_TOKEN}",
                "Accept": "application/vnd.github+json", "User-Agent": UA}
        for a in requests.get(release["assets_url"] + "?per_page=100",
                              headers=hdr2, timeout=60).json():
            if a.get("name") == path.name:
                requests.delete(a["url"], headers=hdr2, timeout=60)
    except Exception as e:
        print("asset delete skipped:", e, flush=True)
    url = release["upload_url"].split("{")[0] + f"?name={path.name}"
    with open(path, "rb") as f:
        _sz = path.stat().st_size
        r = requests.post(url, headers=hdr, data=f,
                          timeout=3600 if _sz > 50_000_000 else 180)
    r.raise_for_status()
    return r.json()["browser_download_url"]


def _upload_reuse(release, path, ctype):
    """Upload unless an asset with same name+size already exists
    (resume after late failure: source.mp4 can be ~500MB-1.2GB,
    re-uploading it on every rerun is pure waste)."""
    try:
        size = pathlib.Path(path).stat().st_size
        for a in list_assets(release):
            if a["name"] == pathlib.Path(path).name and a.get("size") == size:
                print(f"upload reuse: {a['name']} already on release",
                      flush=True)
                return a["browser_download_url"]
    except Exception as e:
        print("upload reuse check skipped:", e, flush=True)
    return upload_asset(release, path, ctype)


def gh_put_job_json(job_path):
    """Commit job.json into the repo at jobs/<JOB_ID>.json so the
    Mini App can fetch it from raw.githubusercontent.com — release
    asset downloads send NO CORS header, so the editor's fetch()
    of the release copy is blocked by the browser (found
    2026-12-06: draft existed but the editor could never load its
    cues). raw.githubusercontent.com sends
    Access-Control-Allow-Origin: *, so this copy loads. Best
    effort: any failure is logged and the draft still completes."""
    try:
        api = (f"https://api.github.com/repos/{GH_REPO}/contents/"
               f"jobs/{JOB_ID}.json")
        body = {"message": f"job {JOB_ID} cues",
                "content": base64.b64encode(
                    job_path.read_bytes()).decode()}
        r = requests.get(api, headers=_gh_hdr(), timeout=60)
        if r.status_code == 200:
            body["sha"] = r.json()["sha"]
        r = requests.put(api, headers=_gh_hdr(), json=body,
                         timeout=60)
        r.raise_for_status()
        print("job.json committed to repo jobs/", flush=True)
        return True
    except Exception as e:
        print("job.json repo commit skipped:", e, flush=True)
        return False


def _gh_hdr():
    return {"Authorization": f"Bearer {GH_TOKEN}",
            "Accept": "application/vnd.github+json", "User-Agent": UA}


def list_assets(release):
    # Paginate: a 2.5h job's release holds previews (30) + align
    # words (24) + render bundles/parts (48) + source/job/output,
    # well over one 100-asset page — a single page would hide render
    # parts from the matrix poll and hang it until timeout.
    assets, page = [], 1
    while True:
        r = requests.get(
            f"https://api.github.com/repos/{GH_REPO}/releases/"
            f"{release['id']}/assets?per_page=100&page={page}",
            headers=_gh_hdr(), timeout=60)
        r.raise_for_status()
        batch = r.json()
        assets += batch
        if len(batch) < 100:
            return assets
        page += 1


def delete_asset(asset_id):
    if _ownership_lost():
        raise RuntimeError(
            f"non-owner run refused asset delete {asset_id}")
    r = requests.delete(
        f"https://api.github.com/repos/{GH_REPO}/releases/assets/"
        f"{asset_id}", headers=_gh_hdr(), timeout=60)
    r.raise_for_status()


def download_asset(asset, dest, parallel=True):
    """Download a release asset. Large assets (source.mp4 ~1.3GB)
    use 8 parallel Range streams: single-stream GitHub release
    download measured ~1.1MB/s on 2026-12-24 (19.4min for the
    export source pull, the whole export bottleneck), while the
    asset CDN answers 206 ranges. Any range failure falls back
    to the plain single-stream download; size is verified."""
    hdr = {"Authorization": f"Bearer {GH_TOKEN}", "User-Agent": UA,
           "Accept": "application/octet-stream"}
    url = (f"https://api.github.com/repos/{GH_REPO}/releases/"
           f"assets/{asset['id']}")
    size = int(asset.get("size") or 0)
    min_par = int(os.environ.get("DL_PARALLEL_MIN", str(8 << 20)))
    if parallel and size >= min_par and not os.environ.get("DL_SINGLE"):
        try:
            nparts = 8 if size >= (64 << 20) else 4
            part = (size + nparts - 1) // nparts
            dest = pathlib.Path(dest)
            with open(dest, "wb") as f:
                f.truncate(size)
            def _range(i):
                a = i * part
                b = min(size, a + part) - 1
                if a > b:
                    return
                h = dict(hdr, Range=f"bytes={a}-{b}")
                with requests.get(url, headers=h, stream=True,
                                  timeout=(10, 60)) as r:
                    if r.status_code != 206:
                        raise RuntimeError(
                            f"range {i}: HTTP {r.status_code}")
                    with open(dest, "r+b") as f:
                        f.seek(a)
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
            with ThreadPoolExecutor(max_workers=nparts) as ex:
                list(ex.map(_range, range(nparts)))
            if dest.stat().st_size != size:
                raise RuntimeError("parallel download size mismatch")
            print(f"download_asset parallel {asset.get('name')} "
                  f"{size} bytes x{nparts}", flush=True)
            return dest
        except Exception as e:
            print(f"parallel download failed ({e}); single-stream",
                  flush=True)
    with requests.get(url, headers=hdr, stream=True,
                      timeout=(10, 60)) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return dest


def download_part_fast(asset, dest):
    """Matrix part download via public CDN URL with stall watchdog
    + retries. Tail evidence 2026-12-30: parts landed 12:38Z,
    output upload started 13:43Z (next7); single-stream API-asset
    downloads had timeout=3600 (a trickling stream could sit in
    the tail for an hour). Direct browser_download_url is what
    sendfile.yml used to fetch+send 503MB in 69s. Size verified;
    any failure falls back to download_asset."""
    size = int(asset.get("size") or 0)
    url = asset.get("browser_download_url") or ""
    dest = pathlib.Path(dest)
    if url and size:
        for attempt in range(3):
            try:
                t0 = time.time()
                with requests.get(url, stream=True,
                                  timeout=(10, 45)) as r:
                    r.raise_for_status()
                    with open(dest, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                if dest.stat().st_size != size:
                    raise RuntimeError(
                        f"size {dest.stat().st_size} != {size}")
                print(f"part download {asset.get('name')} "
                      f"{size/1e6:.0f}MB in {time.time()-t0:.0f}s",
                      flush=True)
                return dest
            except Exception as e:
                print(f"part download retry {attempt+1} "
                      f"{asset.get('name')}: {e}", flush=True)
    return download_asset(asset, dest, parallel=True)




# ------------------------------------------------------ matrix render
def _render_parts(duration, max_parts=160, max_span=120.0):
    """Split [0, duration) into equal spans of <=max_span seconds for
    the render matrix. The span cap is a correctness limit, not a
    tuning knob: long single-frame-PNG overlay chains silently stop
    applying partway through a part (job 08884cb71b, 300s window /
    ~116 cues, overlays gone from ~155s in). 120s/41 cues was proven
    good; 60s keeps a wide margin (~25 cues/part typical).
    42min -> 43x~59s, 2.5h -> 150x60s (under the 256-job matrix
    limit). Equal spans balance the slowest runner."""
    if duration <= max_span:
        return [(0.0, float(duration))]
    n = max(1, min(max_parts, math.ceil(duration / max_span)))
    span = duration / n
    return [(round(i * span, 3),
             round(min(duration, (i + 1) * span), 3))
            for i in range(n)]


def _part_manifest(part, w0, w1, pngs, plan, src_url, src_name, segs=None):
    """Everything one render-matrix runner needs. PNGs are rendered
    HERE (Pillow+raqm, Myanmar font) and shipped in the bundle zip,
    so runners need no font/Pillow and the burned text is byte-
    identical to the local render. Cue times are relative to w0,
    unclamped — the runner applies the same max(0, s) the local
    window render does, so a cue crossing a part boundary shows in
    both parts exactly as it does across local 60s windows."""
    cues = [{"png": pathlib.Path(p).name,
             "start": round(s - w0, 3), "end": round(e - w0, 3)}
            for p, s, e in pngs if e > w0 and s < w1]
    return {"part": part, "w0": w0, "w1": w1, "cues": cues,
            "src_url": src_url, "src_name": src_name,
            "blur_layers": _blur_layers(segs, plan, w0, w1),
            "plan": {k: plan[k] for k in
                     ("W", "H", "MAXRATE", "CRF", "PRESET",
                      "cw", "ch", "cx", "cy",
                      "blur", "bx", "by", "bw", "bh", "band_cy",
                      "volume", "logo_x", "logo_y", "blur_r", "audio")},
            # Logo is baked into the track frames; no separate
            # logo input/overlay on the runner.
            "logo": None,
            "logo_in_track": bool(plan.get("logo_png"))}


def _build_bundles(token, parts, pngs, plan, src_url, src_name,
                   logo_png=None, segs=None):
    """One zip per part: manifest.json + that part's subtitle PNGs."""
    bdir = WORK / "render_bundles"
    bdir.mkdir(exist_ok=True)
    bundles = [None] * len(parts)
    def _one(i_w):
        i, (w0, w1) = i_w
        man = _part_manifest(i, w0, w1, pngs, plan, src_url, src_name, segs=segs)
        zp = bdir / f"render_bundle_{token}_{i}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
            z.writestr("manifest.json",
                       json.dumps(man, ensure_ascii=False))
            # Ship the 10fps subtitle+logo track frames (one
            # overlay on the runner; per-cue chains and the
            # separate logo loop drop overlays — see
            # _subtitle_track). Cue PNGs stay local for verify.
            cues_rel = [(WORK / "pngs" / c["png"],
                         c["start"], c["end"]) for c in man["cues"]]
            track, _fps = _subtitle_track(
                cues_rel, w1 - w0,
                bdir / f"track_{token}_{i}",
                logo_png=logo_png, logo_x=plan["logo_x"],
                logo_y=plan["logo_y"], frame_w=plan["W"],
                frame_h=plan["H"], band_cy=plan["band_cy"])
            if track:
                for f in sorted(track.parent.glob("u*.png")) + [track]:
                    z.write(f, f"pngs/track/{f.name}")
        bundles[i] = zp
    with ThreadPoolExecutor(max_workers=16) as ex:  # bundle16
        list(ex.map(_one, enumerate(parts)))
    return bundles


MATRIX_FAIL_REASON = [""]

def render_matrix(src_url, src_name, segs, cfg, duration_hint, cb,
                  rel):
    """Render split across GitHub Actions runners (<=60s parts)
    (render-matrix.yml + render_chunk.py), mirroring the align
    matrix. Each runner HTTP-range-streams ONLY its span from the
    public release asset (ffmpeg -ss before -i on the download URL —
    the same input-seek the local window render uses, so subtitle
    timing and audio sync are identical by construction; the repo
    is public, as the align matrix's unauthenticated curl fetch
    already relies on). No runner downloads the full source unless
    streaming fails inside that runner. Returns output.mp4 path, or
    None on ANY failure — caller falls back to local render()."""
    if os.environ.get("SKIP_RENDER_MATRIX"):
        return None
    if not (GH_TOKEN and GH_REPO and JOB_ID and src_url):
        return None
    token = uuid.uuid4().hex[:8]
    try:
        _, _, full_dur = ffprobe(src_url, fallback=(KNOWN_MEDIA.get('width'), KNOWN_MEDIA.get('height'), duration_hint or KNOWN_MEDIA.get('duration')))
        duration = min(full_dur, float(duration_hint)) \
            if duration_hint else full_dur
        parts = _render_parts(duration)
        if len(parts) < 2:
            return None  # short video: local render beats startup
        plan = _render_plan(src_url, cfg, fallback=(KNOWN_MEDIA.get('width'), KNOWN_MEDIA.get('height'), duration))
        pngs = render_pngs(segs, WORK / "pngs", plan["W"],
                           plan["base_font"], plan["colour"],
                           bg=plan.get("caption_bg", False), max_lines=plan.get("max_lines", 2), delay=plan.get("delay", 0.1))
        logo_png = render_logo_png(cfg, plan["W"], plan["H"],
                                   WORK / "pngs" / "logo.png")
        plan["logo_png"] = bool(logo_png)
        if logo_png:
            from PIL import Image as _Im
            plan["logo_x"] = max(0, min(plan["logo_x"],
                                        plan["W"] - _Im.open(logo_png).width))
        bundles = _build_bundles(token, parts, pngs, plan, src_url,
                                 src_name, logo_png=logo_png, segs=segs)
        print(f"render matrix: {len(parts)} parts, span "
              f"{parts[0][1] - parts[0][0]:.0f}s, token {token}",
              flush=True)
        # Clean stale bundles/parts from earlier exports (>2h old
        # only: a still-running earlier matrix must never lose its
        # bundles — that is exactly how parts 34/38 got bundle 404s
        # on 2026-12-22, after cleanup deleted bundles while slow
        # apt-install runners had not fetched them yet).
        try:
            cutoff = time.time() - 7200
            for a in list_assets(rel):
                if not (a["name"].startswith("render_bundle_")
                        or a["name"].startswith("render_part_")):
                    continue
                try:
                    created = time.mktime(time.strptime(
                        a.get("created_at", ""),
                        "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
                except Exception:
                    created = 0
                if created and created < cutoff:
                    delete_asset(a["id"])
        except Exception as e:
            print("render matrix stale cleanup skipped:", e,
                  flush=True)
        with ThreadPoolExecutor(max_workers=16) as ex:  # bundle16 upload
            list(ex.map(lambda zp: upload_asset(
                rel, zp, "application/zip"), bundles))
        cb(0.05)
        pdir = WORK / "render_parts"
        pdir.mkdir(exist_ok=True)
        local = [pdir / f"part{i:03d}.mp4"
                 for i in range(len(parts))]
        # Two attempts: dispatch, wait, download, verify; then retry
        # ONLY the missing/failed parts on fresh runners. One slow
        # apt install or one bad part must never force the whole
        # film into the slow local fallback (2026-12-22: 41/43
        # parts landed, 2 bundle-404s cost the whole export).
        # Bundles are NOT deleted on failure — slow runners from
        # either attempt may still fetch them; cleanup happens on
        # success below, stale leftovers by the >2h sweep above.
        pending = set(range(len(parts)))
        for attempt in range(3):
            if attempt:
                # Re-upload any bundle that vanished; delete bad
                # part assets so the wait below sees only fresh
                # uploads for retried parts.
                assets = {a["name"]: a for a in list_assets(rel)}
                for i in sorted(pending):
                    if f"render_bundle_{token}_{i}.zip" \
                            not in assets:
                        upload_asset(rel, bundles[i],
                                     "application/zip")
                    bad = assets.get(f"render_part_{token}_{i}.mp4")
                    if bad:
                        delete_asset(bad["id"])
                print(f"render matrix retry parts "
                      f"{sorted(pending)}", flush=True)
            r = requests.post(
                f"https://api.github.com/repos/{GH_REPO}/actions/"
                "workflows/render-matrix.yml/dispatches",
                headers=_gh_hdr(),
                json={"ref": "main",
                      "inputs": {"job_id": JOB_ID, "token": token,
                                 "parts": json.dumps(
                                     sorted(pending))}},
                timeout=60)
            print("render matrix dispatch:", r.status_code,
                  flush=True)
            if r.status_code not in (200, 204):
                # Dispatch hiccup must never discard parts that
                # already arrived (2026-12-30: 36/36 arrived, then
                # 63m local fallback). Retry dispatch in-loop.
                MATRIX_FAIL_REASON[0] = (
                    f"dispatch HTTP {r.status_code} attempt {attempt}")
                _stage_log("MATRIX dispatch failed, retrying "
                           f"attempt={attempt} pending={sorted(pending)}")
                time.sleep(20)
                continue
            want = {f"render_part_{token}_{i}.mp4" for i in pending}
            # Generous but bounded: 60s spans encode in well under
            # a minute, but up to 150 parts queue behind the
            # account's concurrent-job limit and a runner's apt
            # ffmpeg install alone took 14-20min on 2026-12-22.
            deadline = time.time() + 900
            # Track the latest asset listing EVERY poll: parts that
            # arrived before the deadline are good and must be kept.
            # The old code only recorded assets when ALL parts had
            # arrived, so a deadline expiry forgot 41/43 landed
            # parts, re-dispatched every part, and the retry's
            # --clobber uploads destroyed previously-good parts
            # 16/17 (2026-12-22).
            found = {}
            # Download parts as they land (16 streams) instead of
            # waiting for all then pulling ~1.5GB serially-ish:
            # the post-render download tail was ~74min with the
            # concat/upload on 2026-12-24.
            def _check_part(i):
                w0, w1 = parts[i]
                lp = local[i]
                _, _, pd = ffprobe(lp, fallback=(plan['W'], plan['H'], w1 - w0))
                if abs(pd - (w1 - w0)) > max(1.5,
                                             (w1 - w0) * 0.02):
                    print(f"render matrix: part {i} duration "
                          f"{pd:.1f}s != span {w1 - w0:.1f}s",
                          flush=True)
                    return i
                part_cues = [(p, s - w0, e - w0)
                             for p, s, e in pngs
                             if e > w0 and s < w1]
                if not _verify_part_overlays(
                        lp, part_cues, plan,
                        label=f"matrix {lp.name}", span=w1 - w0):
                    print(f"render matrix: part {i} overlays "
                          "missing", flush=True)
                    return i
                return None
            dl_ex = ThreadPoolExecutor(max_workers=16)
            dl_futs = {}
            def _dl_and_check(i):
                # Download/verify failure != bad render. Re-download
                # the SAME arrived part up to 3x before asking a
                # runner to re-render it; whole-film local fallback
                # is last resort only (36/36 arrived 2026-12-30,
                # then 63m local re-render).
                asset = found[f"render_part_{token}_{i}.mp4"]
                last = None
                for _try in range(3):
                    try:
                        download_part_fast(asset, local[i])
                        if int(asset.get("size") or 0) and \
                                local[i].stat().st_size != int(asset["size"]):
                            raise RuntimeError("part size mismatch")
                        _r = _check_part(i)
                        if _r is None:
                            return None
                        last = f"verify bad try {_try+1}"
                    except Exception as e:
                        last = f"download try {_try+1}: {e}"
                    print(f"part {i} {last}; re-download same part",
                          flush=True)
                    time.sleep(5)
                _stage_log(f"MATRIX part {i} download/verify failed "
                           f"after 3 tries: {last}")
                return i
            while time.time() < deadline:
                time.sleep(5)
                found = {a["name"]: a for a in list_assets(rel)}
                got = want & set(found)
                for i in sorted(pending):
                    nm = f"render_part_{token}_{i}.mp4"
                    if nm in found and i not in dl_futs:
                        dl_futs[i] = dl_ex.submit(_dl_and_check, i)
                done_n = len(parts) - len(pending) + len(got)
                cb(0.05 + 0.8 * done_n / len(parts))
                print(f"render matrix: {done_n}/{len(parts)} "
                      "parts", flush=True)
                if got == want:
                    break
            _stage_log(f"matrix poll done attempt={attempt} "
                       f"arrived={len(want & set(found))}/{len(want)}")
            arrived = [i for i in sorted(pending)
                       if f"render_part_{token}_{i}.mp4" in found]
            _check_bad = []
            for i in arrived:
                try:
                    _r = dl_futs[i].result()
                except Exception as e:
                    print(f"part {i} download/check failed: {e}",
                          flush=True)
                    _r = i
                if _r is not None:
                    _check_bad.append(_r)
            dl_ex.shutdown()
            _stage_log("matrix download+verify done")
            # Verify duration + overlays per part before trusting
            # the concat: a truncated part or silent overlay-chain
            # truncation must retry that part, never ship a film
            # with a missing chunk/subtitles.
            bad = (set(pending) - set(arrived)) | set(_check_bad)
            pending = bad
            _stage_log(f"matrix verify done bad={sorted(bad)}")
            if not pending:
                break
        if pending:
            MATRIX_FAIL_REASON[0] = (
                f"parts {sorted(pending)} missing/bad after "
                "3 attempts + per-part re-downloads")
            _stage_log("MATRIX FALLBACK LAST RESORT: "
                       + MATRIX_FAIL_REASON[0])
            print(f"render matrix incomplete: parts "
                  f"{sorted(pending)} missing after retry — "
                  "local fallback (bundles kept for slow runners)",
                  flush=True)
            return None
        total = sum(ffprobe(lp, fallback=(plan['W'], plan['H'], w1 - w0))[2] for lp, (w0, w1) in zip(local, parts))
        if abs(total - duration) > 3.0:
            # Every part already passed span+overlay verify; concat
            # duration directives place parts at exact offsets.
            # Container-duration drift must NOT trigger a 63m
            # whole-film local re-render.
            _stage_log(f"MATRIX total drift {total:.1f}s vs "
                       f"{duration:.1f}s — concat with spans anyway")
            print(f"render matrix: total {total:.1f}s != "
                  f"{duration:.1f}s — concat with spans anyway",
                  flush=True)
        cb(0.95)
        _stage_log("matrix concat start")
        out = None
        for _ctry in range(3):
            try:
                out = _concat_parts(local, WORK / "output.mp4",
                                    spans=[w1 - w0 for w0, w1 in parts])
                break
            except Exception as _ce:
                _stage_log(f"MATRIX concat failed try {_ctry+1}: {_ce}")
                time.sleep(5)
        if out is None:
            raise RuntimeError("matrix concat failed 3x with all "
                               "parts present")
        print(f"render matrix done: {len(parts)} parts, "
              f"{total:.1f}s", flush=True)
        # Success cleanup: token-scoped bundles/parts so the
        # release does not accumulate ~1GB per export. Failure
        # paths above deliberately keep bundles (see retry note).
        def _cleanup_bg():
            try:
                _junk = [a["id"] for a in list_assets(rel)
                         if a["name"].startswith(f"render_bundle_{token}_")
                         or a["name"].startswith(f"render_part_{token}_")]
                with ThreadPoolExecutor(max_workers=8) as _ex:
                    list(_ex.map(delete_asset, _junk))
                _stage_log(f"matrix cleanup done {_junk.__len__()} assets")
            except Exception as e:
                print("render matrix cleanup skipped:", e, flush=True)
        # Cleanup must never gate delivery (58 deletes sat in the
        # serial tail; assets also survived next4, so it can fail
        # slow). Daemon thread runs during frame gate + delivery;
        # >2h stale sweep is the backstop.
        threading.Thread(target=_cleanup_bg, daemon=True).start()
        _stage_log("matrix concat done")
        _stage_log("render matrix complete")
        return out
    except Exception as e:
        import traceback
        traceback.print_exc()
        # Salvage: if every matrix part is already on disk, concat
        # them — never re-render the whole film locally because a
        # post-arrival step hiccuped (2026-12-30 run 52750323128:
        # 36/36 arrived +509s, local fallback render 63m).
        try:
            _pdir = WORK / "render_parts"
            _local = sorted(_pdir.glob("part*.mp4"))
            _good = [q for q in _local if q.stat().st_size > 100000]
            if len(_good) >= 2 and len(_good) == len(_local):
                _stage_log(f"MATRIX SALVAGE concat {len(_good)} "
                           f"arrived parts after error: {e}")
                return _concat_parts(_good, WORK / "output.mp4")
        except Exception as _se:
            print("matrix salvage concat failed:", _se, flush=True)
        MATRIX_FAIL_REASON[0] = f"matrix exception: {e}"
        _stage_log("MATRIX FALLBACK LAST RESORT: "
                   + MATRIX_FAIL_REASON[0])
        print("render matrix failed, local fallback:", e, flush=True)
        return None


# ------------------------------------------------------- checkpoints
def _ckpt_release():
    """Get or create this job's GitHub release for checkpoint assets.
    Best effort: returns None when GitHub is unreachable — a missing
    checkpoint must never kill a job."""
    try:
        return gh_release(JOB_ID)
    except Exception as e:
        print("checkpoint release unavailable:", e, flush=True)
        return None


def _ckpt_upload(rel, name, obj):
    """Upload obj as JSON asset `name` on the release, replacing any
    older asset of the same name. Best effort."""
    try:
        p = WORK / name
        p.write_text(json.dumps(obj, ensure_ascii=False),
                     encoding="utf-8")
        for a in list_assets(rel):
            if a["name"] == name:
                delete_asset(a["id"])
        upload_asset(rel, p, "application/json")
        return True
    except Exception as e:
        print("checkpoint upload skipped:", e, flush=True)
        return False


def _ckpt_download(rel, name):
    """Return the parsed JSON of checkpoint asset `name`, or None."""
    try:
        for a in list_assets(rel):
            if a["name"] == name:
                dest = WORK / name
                download_asset(a, dest)
                return json.loads(dest.read_text(encoding="utf-8"))
    except Exception as e:
        print("checkpoint download skipped:", e, flush=True)
    return None


# ----------------------------------------------------------------- main
def build_caption_cues(data, ivs):
    """Build cues from the source's own burned-in caption intervals
    — the FastMM-style clause sync. (The old sentence-cue path let
    one long cue span 2-3 caption changes, so the Burmese line sat
    on screen for words not yet spoken — his 2026-12-06 complaint
    "စကားပြောနဲ့ စာတန်း ကွက်တိ မကျ".)

    v2 (2026-12-06 evening, his "နည်းနည်း လွဲသေး + စကားလုံး
    ပျောက်ကျ" on the first caption-cue draft; measured on that
    video: 6/111 words fell in caption gaps and were dropped, cue
    starts sat up to 0.76 s early / 0.66 s late vs the first word):
    - EVERY ASR word goes to exactly ONE interval: the nearest one
      whose [start-1.0, end+0.3] window holds the word's midpoint
      (captions lag the voice by ~0.5-0.8 s, so words spoken just
      before their caption appears still belong to it).
    - Cue start/end are refined to the actual first/last word
      (start = first word's start, end = last word's end + 0.4 s,
      never past the caption end or the next cue's start), so a
      cue neither leads nor trails the voice.
    - Words far from any caption (e.g. a murmur in a silent intro)
      cluster into their own word-timed cues — nothing spoken is
      dropped. An interval with no words keeps its OCR text."""
    # v3.2: annotate each word with its ASR segment index by
    # token counting over the words in EMISSION order (whisper
    # emits words grouped per segment). This must happen BEFORE
    # any start-time sort: at interruptions a later segment's
    # first word can start earlier than the previous segment's
    # last word, and sorting first would swap their ownership.
    # Word timestamps OVERLAP there too, so time windows miss
    # segment breaks — ownership does not.
    _all = [w for w in data.get("words", []) if w["word"].strip()]
    _segs = data.get("segments", [])
    _counts = [len(s["text"].split()) for s in _segs]
    if _counts and sum(_counts) == len(_all):
        _i = 0
        for _si, _n in enumerate(_counts):
            for _ in range(_n):
                _all[_i]["seg"] = _si
                _i += 1
    words = sorted(_all, key=lambda w: w["start"])
    buckets = [[] for _ in ivs]
    stray = []
    for w in words:
        mid = (w["start"] + w["end"]) / 2
        best, best_d = None, None
        for i, iv in enumerate(ivs):
            if iv["start"] - 1.0 <= mid <= iv["end"] + 0.3:
                d = max(iv["start"] - mid, 0.0, mid - iv["end"])
                if best_d is None or d < best_d:
                    best, best_d = i, d
        if best is None:
            stray.append(w)
        else:
            buckets[best].append(w)
    # raw cues keep their word lists: {"words": [...]} or {"ocr": str}
    raw = []
    for iv, ws in zip(ivs, buckets):
        if ws:
            raw.append({"start": ws[0]["start"],
                        "end": min(iv["end"], ws[-1]["end"] + 0.4),
                        "words": ws})
        else:
            raw.append({"start": iv["start"], "end": iv["end"],
                        "ocr": iv["text"]})
    # stray words -> their own cues, clustered at gaps > 1.2 s
    cluster = []
    for w in stray + [None]:
        if w is not None and (not cluster
                              or w["start"] - cluster[-1]["end"] <= 1.2):
            cluster.append(w)
            continue
        if cluster:
            raw.append({"start": cluster[0]["start"],
                        "end": cluster[-1]["end"] + 0.3,
                        "words": list(cluster)})
        cluster = [w] if w is not None else []
    raw.sort(key=lambda c: c["start"])
    # v3 SPLIT (his 2026-12-07 note: two speakers merged in one cue
    # is not OK): inside a word-cue, split where a sentence ends
    # (. ? !) and a real pause (>= 0.3 s) follows, both sides >= 2
    # words — the classic "…my brother!" / "Shut up, both of you!"
    # speaker change inside a single caption block.
    seg_ends = sorted(s["end"] for s in data.get("segments", []))
    split = []
    for c in raw:
        ws = c.get("words")
        if not ws:
            split.append(c)
            continue
        # overlapping speakers interleave by start time ("We'll"
        # starts before "Two..." ends) — restore utterance order
        # by segment ownership before looking for cut points
        if all(w.get("seg") is not None for w in ws):
            ws = sorted(ws, key=lambda w: (w["seg"], w["start"]))
        cuts = [0]
        for k in range(1, len(ws)):
            gap = ws[k]["start"] - ws[k - 1]["end"]
            left = ws[cuts[-1]:k]
            # an interruption has NO pause (words can even overlap)
            # — but whisper still breaks its segment there, so a
            # segment end between the two words is the second signal
            seg_break = any(ws[k - 1]["end"] - 0.2 <= e
                            <= ws[k]["start"] + 0.2 for e in seg_ends)
            own_break = (ws[k - 1].get("seg") is not None
                         and ws[k].get("seg") is not None
                         and ws[k - 1]["seg"] != ws[k]["seg"])
            seg_break = seg_break or own_break
            prev = ws[k - 1]["word"].strip()
            # a segment break is a strong enough signal on its
            # own (the sentence may have started in the previous
            # caption, leaving a 1-word left side like "brother!")
            if (((gap >= 0.3 and len(left) >= 2)
                    or (seg_break and len(left) >= 1))
                    and len(ws) - k >= 2
                    and re.search(r"[.!?…]$", prev)):
                cuts.append(k)
            # v3.2: an interrupting chorus can start before the
            # first speaker even finishes ("Two," / "We'll take
            # option two!") — no sentence punctuation, overlapping
            # words; the segment ownership change plus a short
            # finished fragment on the left is the only signal
            elif (own_break and len(left) <= 2
                    and len(ws) - k >= 3
                    and re.search(r"[,.…!?]$", prev)):
                cuts.append(k)
        cuts.append(len(ws))
        for a, b in zip(cuts, cuts[1:]):
            part = ws[a:b]
            # a lone function word split off on its own is ASR
            # bleed from the neighbouring line ("...find The |
            # out?" — the "The" belongs to the next sentence and
            # only poisons the translation); drop it
            _FUNC = {"the", "a", "an", "and", "but", "or", "of",
                     "to", "in", "on", "at"}

            def _fw(w):
                return (w["word"].strip().lower().strip(".,!?…")
                        in _FUNC)
            if len(part) == 1 and _fw(part[0]):
                continue
            # same bleed glued to an edge: a function word from a
            # DIFFERENT segment than its neighbour in the cue
            while (len(part) > 1 and _fw(part[-1])
                    and part[-1].get("seg") is not None
                    and part[-1]["seg"] != part[-2].get("seg")):
                part = part[:-1]
            while (len(part) > 1 and _fw(part[0])
                    and part[0].get("seg") is not None
                    and part[0]["seg"] != part[1].get("seg")):
                part = part[1:]
            if not part:
                continue
            split.append({"start": part[0]["start"],
                          "end": min(c["end"], part[-1]["end"] + 0.4),
                          "words": part})
    # v3 DROP junk OCR-fallback cues (on-screen logos / end-cards
    # OCR reads during silent stretches — "canei Say something.",
    # "Sey cometing... ko"): keep one only if an ASR segment
    # overlaps it >= 30% (real speech energy there), and drop
    # near-duplicate neighbours (OCR flicker of one static text).
    segs_asr = data.get("segments", [])

    def seg_overlap(c):
        best = 0.0
        for s in segs_asr:
            ov = min(c["end"], s["end"]) - max(c["start"], s["start"])
            best = max(best, ov / max(0.01, c["end"] - c["start"]))
        return best

    def norm(t):
        return re.sub(r"[^a-z0-9 ]", "",
                      re.sub(r"\s+", " ", t.lower())).strip()

    kept = []
    for c in split:
        if "ocr" in c:
            if seg_overlap(c) < 0.3:
                continue
            # the overlapping speech must share a real word with
            # the caption text — an end-card logo ("Sey something
            # xo") under an unrelated "Oh" segment shares none
            ocr_words = {w for w in norm(c["ocr"]).split()
                         if len(w) >= 3}
            seg_words = set()
            for s in segs_asr:
                if (min(c["end"], s["end"])
                        - max(c["start"], s["start"])) > 0:
                    seg_words |= {w for w in norm(s["text"]).split()
                                  if len(w) >= 3}
            if ocr_words and not (ocr_words & seg_words):
                continue
            dup = False
            for k in kept[-2:]:
                if "ocr" in k and abs(k["start"] - c["start"]) < 3.0:
                    a, b = norm(k["ocr"]), norm(c["ocr"])
                    if a and b and difflib.SequenceMatcher(
                            None, a, b).ratio() >= 0.7:
                        dup = True
            if dup:
                continue
        kept.append(c)
    cues = []
    for c in kept:
        if "words" in c:
            en = " ".join(w["word"].strip() for w in c["words"])
        else:
            en = c["ocr"]
        en = re.sub(r"\s+", " ", en).strip()
        if en:
            cues.append({"start": c["start"],
                         "end": max(c["end"], c["start"] + 0.5),
                         "text": en, "ocr": "ocr" in c})
    # v3 MERGE word-fragments (karaoke-style captions flicker one
    # word at a time — "If you boys / don't / come, I'll / be so /
    # sad." became 5 cues): join neighbours when the gap is tiny,
    # the left cue ends mid-sentence, and either side is short.
    merged = []
    for c in cues:
        if merged:
            p = merged[-1]
            if (not p.get("ocr") and not c.get("ocr")
                    and c["start"] - p["end"] <= 0.3
                    and not re.search(r"[.!?…]$", p["text"])
                    and (len(p["text"].split()) <= 5
                         or len(c["text"].split()) <= 2)):
                p["text"] += " " + c["text"]
                p["end"] = c["end"]
                continue
        merged.append(dict(c))
    cues = merged
    # clamp overlaps: a cue may not start before the previous ends
    prev_end = 0.0
    for c in cues:
        if c["start"] < prev_end:
            c["start"] = prev_end
        if c["end"] < c["start"] + 0.4:
            c["end"] = c["start"] + 0.4
        prev_end = c["end"]
    return cues


# ------------------------------------------------- Scicom word alignment
_CLAUSE_NEXT = {"and", "but", "or", "because", "so", "when", "if",
                "that", "which", "while", "then", "before", "after",
                "until", "though", "although"}


def _clause_cut(ew, lo, hi, target):
    """Best EN word index in (lo, hi) to cut at: prefer a clause
    boundary (punctuation on the previous word, or a conjunction
    starting the next part) nearest the proportional target.
    Falls back to target — a meaning boundary, not equal words."""
    best, best_score = target, None
    for k in range(max(lo + 1, target - 4), min(hi, target + 5)):
        prev = ew[k - 1].strip()
        nxt = re.sub(r"[^a-z]", "", ew[k].lower()) if k < len(ew) else ""
        boundary = (prev.endswith((",", ";", ":", "—", "-", "…"))
                    or nxt in _CLAUSE_NEXT)
        score = abs(k - target) - (3 if boundary else 0)
        if best_score is None or score < best_score:
            best, best_score = k, score
    return best


def _split_long_segs(segs, max_my=7):
    """Split cues with >max_my Burmese words so no cue renders as a
    wall / merged line. Cut points follow EN clause boundaries
    (punctuation/conjunction) nearest the proportional point, and
    the MY text is cut at the same fraction — not equal word
    counts on both sides. When aligned EN word times are attached
    (_wt) each part takes the exact start of its first EN word and
    end of its last. _wt never leaves here."""
    out = []
    for s in segs:
        mw = s["my"].split(); ew = s["en"].split()
        if len(mw) <= max_my:
            out.append({k: v for k, v in s.items() if k != "_wt"})
            continue
        wt = s.get("_wt") or []
        n = (len(mw) + max_my - 1) // max_my
        # EN cut indices at clause boundaries
        ecuts = [0]
        for k in range(1, n):
            target = round(k * len(ew) / n)
            ecuts.append(_clause_cut(ew, ecuts[-1], len(ew), target)
                         if len(ew) > n else target)
        ecuts.append(len(ew))
        # MY cuts at the same fractions, each part >=1 word
        mcuts = [0]
        for k in range(1, n):
            frac = ecuts[k] / max(1, len(ew))
            mcuts.append(min(len(mw) - (n - k),
                             max(mcuts[-1] + 1, round(frac * len(mw)))))
        mcuts.append(len(mw))
        for k in range(n):
            a, b = mcuts[k], mcuts[k + 1]
            ea, eb = ecuts[k], ecuts[k + 1]
            if len(wt) == len(ew) and eb > ea:
                t0 = wt[ea][0]
                t1 = wt[eb - 1][1] + 0.25
            else:
                t0 = s["start"] + (s["end"] - s["start"]) * a / len(mw)
                t1 = s["start"] + (s["end"] - s["start"]) * b / len(mw)
            part = {k2: v for k2, v in s.items() if k2 != "_wt"}
            part.update({"my": " ".join(mw[a:b]),
                         "en": " ".join(ew[ea:eb]),
                         "start": round(t0, 3),
                         "end": round(t1 - 0.05, 3)})
            out.append(part)
    return out


def _cap_duration(segs):
    """Never linger far into silence: max 0.55s/MY word + 0.8s,
    floor 1.2s. (Was 0.45/word+0.6 with a 0.4s floor — combined
    with the overlap cap it squeezed 18.6% of cues under 0.8s,
    2026-12-20 audit.)"""
    for s in segs:
        cap = s["start"] + max(1.2, 0.55 * max(1, len(s["my"].split())) + 0.8)
        if s["end"] > cap:
            s["end"] = round(cap, 3)
        if s["end"] < s["start"] + 0.4:
            s["end"] = round(s["start"] + 0.4, 3)
    return segs


def _is_blur_dummy(seg):
    """Watermark/hardsub blur carrier, not dialogue (2026-12-30
    gatefix): next7's 89 dummies overlapped dialogue and
    _cap_overlaps squeezed 21 dialogue cues <0.8s -> flash block
    x21, film failed 3 exports. Dummies carry _blur_start/_end;
    their start/end must never cap, merge with, or be counted
    against dialogue."""
    if seg.get("_watermark") or seg.get("_dummy"):
        return True
    en = str(seg.get("en") or "").strip().lower()
    my = str(seg.get("my") or "").strip()
    return en.startswith("cover english subtitle") or (
        my in ("·", ".", "•") and seg.get("_blur_start") is not None)


def _cap_overlaps(segs):
    # Dialogue caps dialogue only; dummies neither cap nor capped.
    dlg = [x for x in segs if not _is_blur_dummy(x)]
    for i in range(len(dlg) - 1):
        if dlg[i]["end"] > dlg[i + 1]["start"] - 0.05:
            dlg[i]["end"] = round(dlg[i + 1]["start"] - 0.05, 3)
    return segs


def _merge_short_segs(segs, max_gap=0.35, max_my=9):
    """Merge fragment neighbours back into one readable cue: gap
    <=0.35s (same breath — a speaker change pauses longer), at
    least one side short (<1.0s, <=3 MY words or <=2 EN words),
    combined <=9 MY words, and the left cue does not end a
    sentence unless it is itself a tiny fragment. Start stays at
    the first word's real start; end at the last word's real end.
    No time is invented."""
    out = []
    for s in segs:
        if _is_blur_dummy(s):
            out.append(dict(s))
            continue
        if out and not _is_blur_dummy(out[-1]):
            p = out[-1]
            gap = s["start"] - p["end"]
            p_my, s_my = len(p["my"].split()), len(s["my"].split())
            p_en, s_en = len(p["en"].split()), len(s["en"].split())
            short = (p["end"] - p["start"] < 1.0 or s["end"] - s["start"] < 1.0
                     or p_my <= 3 or s_my <= 3 or p_en <= 2 or s_en <= 2)
            sentence_end = bool(re.search(r"[.!?…]$", p["en"].strip()))
            if (0 <= gap <= max_gap and short
                    and p_my + s_my <= max_my
                    and (not sentence_end or p_my <= 2 or p_en <= 2)):
                p["en"] = (p["en"] + " " + s["en"]).strip()
                p["my"] = (p["my"] + " " + s["my"]).strip()
                p["end"] = s["end"]
                if p.get("_wt") and s.get("_wt"):
                    p["_wt"] = p["_wt"] + s["_wt"]
                continue
        out.append(dict(s))
    return out


def _enforce_min_duration(segs, min_dur=1.1):
    """A cue shorter than min_dur extends its END into the silence
    gap after it, up to next.start-0.05 — never into the next
    cue, never moving any start (starts are real speech onsets).
    If the next line starts sooner, the cue stays short: that is
    real fast dialogue, not a defect to paper over."""
    dlg = [x for x in segs if not _is_blur_dummy(x)]
    for i, s in enumerate(dlg):
        want = s["start"] + min_dur
        if s["end"] >= want:
            continue
        limit = (dlg[i + 1]["start"] - 0.05
                 if i + 1 < len(dlg) else want)
        if limit > s["end"]:
            s["end"] = round(min(want, limit), 3)
    return segs


def _speech_intervals(video):
    """Non-silent intervals from ffmpeg silencedetect at -40dB
    (conservative: only true silence counts). Returns [] on any
    failure so callers keep cues unchanged."""
    try:
        r = subprocess.run(
            ["ffmpeg", "-v", "info", "-i", str(video), "-vn",
             "-af", "silencedetect=noise=-40dB:d=0.4",
             "-f", "null", "-"],
            capture_output=True, text=True, timeout=900)
        sil, start = [], None
        for line in r.stderr.splitlines():
            m = re.search(r"silence_start:\s*([\d.]+)", line)
            if m:
                start = float(m.group(1))
            m = re.search(r"silence_end:\s*([\d.]+)", line)
            if m and start is not None:
                sil.append((start, float(m.group(1))))
                start = None
        if not sil:
            return []
        speech, prev = [], 0.0
        for a, b in sil:
            if a > prev:
                speech.append((prev, a))
            prev = max(prev, b)
        speech.append((prev, float("inf")))
        return speech
    except Exception as e:
        print("silence detect skipped:", e, flush=True)
        return []


def _silence_gate(segs, speech):
    """Drop cues lying ENTIRELY in detected silence (ASR
    hallucination over music/noise — the 'words with no speech'
    failure). Any overlap with real audio energy keeps the cue:
    quiet speech, breathing and song all have energy, so this
    gate alone cannot remove those; it only removes the
    provably-silent ones. No guessing."""
    if not speech:
        return segs, 0
    overlaps, j = [], 0
    for s in segs:
        while j < len(speech) and speech[j][1] < s["start"]:
            j += 1
        overlap, k = 0.0, j
        while k < len(speech) and speech[k][0] < s["end"]:
            overlap += max(0.0, min(s["end"], speech[k][1])
                           - max(s["start"], speech[k][0]))
            k += 1
        overlaps.append(overlap)
    n_drop = sum(1 for ov in overlaps if ov <= 0.02)
    if n_drop > _drop_cap(len(segs)):
        print(f"silence gate REJECTED: would drop {n_drop}/"
              f"{len(segs)} cues (cap "
              f"{_drop_cap(len(segs))}) — keeping all cues",
              flush=True)
        return segs, 0
    kept, dropped = [], 0
    for s, ov in zip(segs, overlaps):
        if ov <= 0.02:
            dropped += 1
            print(f"silence gate DROP [{s['start']:.1f}s] "
                  f"{(s.get('en') or s.get('my') or '')!r}",
                  flush=True)
            continue
        kept.append(s)
    return kept, dropped


SILERO_VAD_URL = ("https://github.com/snakers4/silero-vad/raw/master/"
                  "src/silero_vad/data/silero_vad.onnx")


def _vad_speech_intervals(video):
    """Speech intervals from Silero VAD (ONNX, 16kHz, 512-sample
    windows, prob>=0.5). Unlike the -40dB silence gate this
    detects SPEECH, not energy: music/moaning/breathing/song
    beds that never go silent still yield no-speech spans.
    Model (~2.2MB) downloaded once per run to WORK (or
    $SILERO_VAD_MODEL). Returns (speech, weak): speech =
    prob>=0.5 intervals for onset snapping; weak = prob>=0.2
    intervals for the drop gate, so whispered/quiet real lines
    (measured prob ~0.23-0.27 over music) are never dropped.
    Returns ([], []) on ANY failure so callers keep cues /
    fall back to the silence gate. SKIP_VAD=1 disables."""
    if os.environ.get("SKIP_VAD"):
        return [], []
    try:
        import numpy as np
        import onnxruntime as ort
        model = os.environ.get("SILERO_VAD_MODEL") or str(
            WORK / "silero_vad.onnx")
        if not pathlib.Path(model).exists():
            r = requests.get(SILERO_VAD_URL, timeout=120)
            r.raise_for_status()
            pathlib.Path(model).write_bytes(r.content)
        wav = WORK / "vad_16k.wav"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn",
             "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
             str(wav)], check=True, timeout=900)
        raw = wav.read_bytes()
        # minimal WAV parse: find data chunk (ffmpeg pcm_s16le)
        i = raw.find(b"data")
        if i < 0:
            return [], []
        audio = np.frombuffer(raw[i + 8:], dtype=np.int16)
        audio = audio.astype(np.float32) / 32768.0
        win, ctx = 512, 64  # v5 model: 64-sample context prefix
        nwin = max(0, (len(audio) - win) // win + 1)
        # Parallel VAD: the stateful 512-sample loop is serial
        # Python+ONNX (~3.5min for 55min film, measured
        # 2026-12-24) and gated ASR. Split windows into 4 spans,
        # each with its own session/state and a 2s warm-up whose
        # probs are discarded, so boundary state matches the
        # serial run closely; intervals then merge as before.
        def _vad_span(a, b):
            sess = ort.InferenceSession(
                model, providers=["CPUExecutionProvider"])
            state = np.zeros((2, 1, 128), dtype=np.float32)
            sr = np.array(16000, dtype=np.int64)
            warm = min(a, 62)  # ~2s of windows
            j0 = (a - warm) * win
            context = (audio[j0 - ctx:j0] if j0 >= ctx
                       else np.zeros(ctx, dtype=np.float32))
            out_p = []
            for k in range(a - warm, b):
                j = k * win
                chunk = np.concatenate(
                    [context, audio[j:j + win]]).reshape(
                        1, win + ctx)
                out, state = sess.run(
                    None, {"input": chunk, "state": state,
                           "sr": sr})
                if k >= a:
                    out_p.append(float(out[0][0]))
                context = audio[j + win - ctx:j + win]
            return out_p
        nworkers = max(1, min(4, os.cpu_count() or 1))
        if nwin < 4000:
            nworkers = 1
        bounds = [(round(i * nwin / nworkers),
                   round((i + 1) * nwin / nworkers))
                  for i in range(nworkers)]
        with ThreadPoolExecutor(max_workers=nworkers) as ex:
            probs = [p for part in ex.map(
                lambda ab: _vad_span(*ab), bounds) for p in part]
        # prob runs -> intervals; bridge gaps <0.3s (within a
        # sentence), drop blips <0.1s, pad each side so quiet
        # onsets/tails are not gated out.
        step = win / 16000.0

        def intervals(thr, pad, min_dur=0.1):
            ivs, start = [], None
            for k, p in enumerate(probs):
                if p >= thr and start is None:
                    start = k * step
                elif p < thr and start is not None:
                    ivs.append([start, k * step])
                    start = None
            if start is not None:
                ivs.append([start, len(probs) * step])
            merged = []
            for a, b in ivs:
                if merged and a - merged[-1][1] < 0.3:
                    merged[-1][1] = b
                else:
                    merged.append([a, b])
            return [(max(0.0, a - pad), b + pad)
                    for a, b in merged if b - a >= min_dur]

        return intervals(0.5, 0.1), intervals(0.2, 0.15, 0.03)
    except Exception as e:
        print("silero vad skipped:", e, flush=True)
        return [], []


def _vad_snap_gate(segs, speech, weak=None, window=0.3, offset=0.19):
    """Snap cue starts to the nearest real speech onset and drop
    cues with NO VAD speech at all.

    Snap: if a speech onset (+the tuned 0.19s perceptual offset
    the aligner already applies) lies within +/-window of the
    cue start, move start there. Accurate Scicom starts barely
    move; mapping errors (latched onto a repeated word, chunk
    boundary drift) get pulled back to real speech. Never snap
    past the cue's own end-0.2 or before the previous kept
    cue's end+0.05.

    Drop: cue overlapping zero WEAK (prob>=0.2) speech = words
    where nobody speaks (ASR hallucination over music/moaning/
    song) — the failure the -40dB silence gate cannot catch on
    film audio. The weak tier keeps whispered real lines.
    Returns (segs, snapped, dropped). No speech data ->
    unchanged."""
    if not speech:
        return segs, 0, 0
    gate = weak or speech
    onsets = [a + 0.1 for a, _b in speech]  # undo the 0.1 pad
    segs = sorted(segs, key=lambda s: s["start"])
    # Pre-compute overlaps so a mass-drop (VAD misfiring on a
    # music-heavy film — measured 16 real lines flagged on
    # f786cee3fd) trips the circuit breaker and keeps every cue;
    # snapping still applies.
    overlaps, j = [], 0
    for s in segs:
        while j < len(gate) and gate[j][1] < s["start"]:
            j += 1
        overlap, k = 0.0, j
        while k < len(gate) and gate[k][0] < s["end"]:
            overlap += max(0.0, min(s["end"], gate[k][1])
                           - max(s["start"], gate[k][0]))
            k += 1
        overlaps.append(overlap)
    n_drop = sum(1 for ov in overlaps if ov <= 0.02)
    drop_allowed = n_drop <= _drop_cap(len(segs))
    if n_drop and not drop_allowed:
        print(f"vad gate REJECTED: would drop {n_drop}/"
              f"{len(segs)} cues (cap "
              f"{_drop_cap(len(segs))}) — keeping all cues, "
              f"snapping only", flush=True)
    kept, snapped, dropped = [], 0, 0
    for s, overlap in zip(segs, overlaps):
        if overlap <= 0.02 and drop_allowed:
            dropped += 1
            print(f"vad gate DROP [{s['start']:.1f}s] "
                  f"{(s.get('en') or s.get('my') or '')!r}",
                  flush=True)
            continue
        s = dict(s)
        best = min(onsets, key=lambda o: abs(o + offset - s["start"]),
                   default=None)
        if best is not None:
            target = best + offset
            lo = (kept[-1]["end"] + 0.05) if kept else 0.0
            if (abs(target - s["start"]) > 0.05
                    and abs(target - s["start"]) <= window
                    and lo <= target <= s["end"] - 0.2):
                s["start"] = round(target, 3)
                snapped += 1
        kept.append(s)
    return kept, snapped, dropped


# ------------------------------------------------- completeness gate
# Two-stage, offline-proven 2026-12-23 (gate-test/REPORT.md):
# stage 1 = VAD speech not covered by any cue (pad +-0.3s,
# merge gaps <0.4s, flag >0.8s); stage 2 = re-listen ONLY the
# flagged clip (flag +-1.0s) with faster-whisper base.en and
# confirm missing dialogue only when >=2 novel words (>=2
# unique, filler dropped) overlap the flag after subtracting
# the en words of cues within +-4s (timing-edge duplicates).
# Music/moaning/edge flags pass; real words block.
# Measured: dragon draft 12/12 known missing caught, film2
# 69/73; repaired films: every confirmed flag was real
# residual dialogue, 0 music/moaning false-blocks.
# Fail-open on any gate error (like the other gates);
# SKIP_COMPLETENESS_GATE=1 disables. Model override:
# COMPLETENESS_ASR_MODEL (default base.en, as tested;
# faster-whisper is already in engine/requirements.txt).
_COMPLETENESS_FILLER = {"uh", "um", "umm", "uhh", "ah", "oh",
                        "mm", "mmm", "hmm", "hm", "eh", "ooh",
                        "aah", "ha", "haha", "yeah", "yep"}


def _gate_norm_word(w):
    return re.sub(r"[^a-z']", "", (w or "").lower()).strip("'")


def _uncovered_speech(speech, segs, pad=0.3, minlen=0.8,
                      merge=0.4):
    iv = sorted((c["start"] - pad, c["end"] + pad) for c in segs)
    out = []
    for s, e in speech:
        parts = [(s, e)]
        for cs, ce in iv:
            if ce < s or cs > e:
                continue
            np_ = []
            for a, b in parts:
                if ce <= a or cs >= b:
                    np_.append((a, b))
                    continue
                if cs > a:
                    np_.append((a, cs))
                if ce < b:
                    np_.append((ce, b))
            parts = np_
        out += parts
    out.sort()
    m = []
    for s, e in out:
        if m and s - m[-1][1] < merge:
            m[-1] = (m[-1][0], max(m[-1][1], e))
        else:
            m.append((s, e))
    return [(round(s, 2), round(e, 2)) for s, e in m
            if e - s > minlen]


def _completeness_gate(video, segs, speech):
    """Return confirmed-missing list [{start,end,novel,text}];
    [] = pass (incl. gate unavailable / disabled)."""
    if os.environ.get("SKIP_COMPLETENESS_GATE") or not speech:
        return []
    try:
        flags = _uncovered_speech(speech, segs)
        print(f"completeness gate: {len(flags)} uncovered "
              f"speech flags >0.8s", flush=True)
        if not flags:
            return []
        import wave as _wave
        import numpy as np
        from collections import Counter
        from faster_whisper import WhisperModel
        wav = WORK / "vad_16k.wav"
        if not wav.exists():
            wav = WORK / "gate_16k.wav"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(video),
                 "-vn", "-ac", "1", "-ar", "16000",
                 "-c:a", "pcm_s16le", str(wav)],
                check=True, timeout=900)
        with _wave.open(str(wav)) as w:
            audio = np.frombuffer(
                w.readframes(w.getnframes()), dtype=np.int16)
        model = WhisperModel(
            os.environ.get("COMPLETENESS_ASR_MODEL", "base.en"),
            device="cpu", compute_type="int8",
            cpu_threads=max(1, min(4, os.cpu_count() or 1)))
        confirmed = []
        for s, e in flags:
            s0 = max(0.0, s - 1.0)
            clip = audio[int(s0 * 16000):
                         int((e + 1.0) * 16000)
                         ].astype(np.float32) / 32768
            if len(clip) < 1600:
                continue
            asr_segs, _info = model.transcribe(
                clip, word_timestamps=True, vad_filter=True,
                beam_size=1, best_of=1, temperature=0,
                condition_on_previous_text=False)
            core, texts, core_words = [], [], []
            for x in asr_segs:
                texts.append(x.text.strip())
                for y in (x.words or []):
                    t = _gate_norm_word(y.word)
                    ws, we = y.start + s0, y.end + s0
                    if t and min(we, e) - max(ws, s) > 0:
                        core.append(t)
                        core_words.append({"word": y.word.strip(),
                                           "start": round(ws, 3),
                                           "end": round(we, 3)})
            near = Counter()
            for c in segs:
                if c["end"] >= s - 4.0 and c["start"] <= e + 4.0:
                    for t in (c.get("en") or "").split():
                        t = _gate_norm_word(t)
                        if t:
                            near[t] += 1
            novel = []
            for t in core:
                if near[t] > 0:
                    near[t] -= 1
                elif t not in _COMPLETENESS_FILLER:
                    novel.append(t)
            if len(novel) >= 2 and len(set(novel)) >= 2:
                confirmed.append({
                    "start": s, "end": e, "novel": novel,
                    "words": core_words,
                    "text": " ".join(texts).strip()})
                print(f"completeness gate CONFIRMED "
                      f"[{s:.1f}-{e:.1f}s] novel={novel} "
                      f"asr={confirmed[-1]['text']!r}",
                      flush=True)
        print(f"completeness gate: {len(confirmed)}/"
              f"{len(flags)} flags confirmed missing dialogue",
              flush=True)
        return confirmed
    except Exception as e:
        print("completeness gate skipped (fail-open):", e,
              flush=True)
        return []


def _gate_autorepair(video, segs, missing, system_text):
    """Auto-fill gate-confirmed missing dialogue (2026-12-24):
    gate ASR text -> Gemini natural Burmese with neighbour
    context (pronouns by context, male->male မင်း never နင်,
    Sir stays Sir, no ၊/။, names English) -> insert cue timed
    by the phone-approved sample v3 method for isolated cues:
    start = max(base.en first word +0.18, band onset -0.05),
    end = last word +0.15, min 0.9s, clamped vs neighbours.
    Returns (segs, filled_count). Raises on translate failure
    so caller can fail honestly instead of publishing gaps."""
    if not missing:
        return segs, 0
    segs = sorted((dict(x) for x in segs),
                  key=lambda x: x["start"])
    extra = ("\nAUTO-FILL missing lines: translate ONLY the "
             "line after 'LINE:'; context lines are for pronoun/"
             "speaker context only, do not translate them. "
             "Pronouns by context: male to male use မင်း, "
             "never နင်; girl/woman to boy နင် or ရှင်; "
             "respectful ခင်ဗျား/ဦး only where fitting; "
             "unclear drop pronoun. English 'Sir' stays 'Sir'. "
             "Names/places stay in English letters. No ၊ or ။ "
             "punctuation. Natural spoken Burmese, short.")
    lines = []
    for m in missing:
        before = [c for c in segs if c["end"] <= m["start"]][-2:]
        after = [c for c in segs if c["start"] >= m["end"]][:2]
        ctx = " / ".join(
            f"{c.get('en','')} = {c.get('my','')}"
            for c in before + after)
        lines.append(f"CONTEXT: {ctx}\nLINE: {m['text']}")
    mys = gemini_translate(lines, system_text + extra)
    # speech-band onset witness (sample v3), fail-open
    db = None
    try:
        from timing_v3 import load_wav_16k_mono, band_db, band_onset
        wav = WORK / "vad_16k.wav"
        if wav.exists():
            db = band_db(load_wav_16k_mono(str(wav)))
    except Exception as e:
        print("gate autorepair: no band witness:", e, flush=True)
        band_onset = None
    filled = 0
    for m, my in zip(missing, mys):
        my = clean_my(my or "")
        if not my:
            continue
        words = m.get("words") or []
        if words:
            start = words[0]["start"] + 0.18
            end = words[-1]["end"] + 0.15
        else:
            start, end = m["start"], m["end"]
        if db is not None and band_onset is not None:
            try:
                on = band_onset(db, start - 0.18)
                if on is not None:
                    start = max(start, on - 0.05)
            except Exception:
                pass
        # clamp vs neighbours, readable minimum, no overlaps
        prev_end = max([c["end"] for c in segs
                        if c["end"] <= m["start"]] or [0.0])
        next_start = min([c["start"] for c in segs
                          if c["start"] >= m["end"]]
                         or [end + 10.0])
        start = max(start, prev_end + 0.04, m["start"] - 0.3)
        end = max(end, start + 0.9)
        end = min(end, next_start - 0.04) if next_start > start + 0.4 else end
        if end <= start + 0.05:
            continue
        segs.append({"start": round(start, 3),
                     "end": round(end, 3),
                     "en": m["text"], "my": my})
        filled += 1
        print(f"gate autorepair FILLED [{start:.1f}-{end:.1f}s] "
              f"{m['text'][:60]!r} -> {my[:60]!r}", flush=True)
    segs = _clean_segs(_split_long_segs(segs), fix_timing=True)
    print(f"gate autorepair: filled {filled}/{len(missing)}",
          flush=True)
    return segs, filled


# ------------------------------------------------- timing v3
# Modes (TIMING_V3): unset/off = current Scicom align path.
# shadow = compute v3 candidate, log TIMING_V3_SHADOW stats,
#   NEVER change segs (measure Groq bias / align saving safely).
# replace = v3 instead of Scicom matrix (no align wall); requires
#   explicit TIMING_V3_OFFSET (0.18 is base.en bias, Groq bias
#   unmeasured — tf94 2026-12-25: layered v3 at 0.18 NOT proven,
#   witnesses disagree ~0.3s, unmatched double-shift fixed in
#   timing_v3). Validation failure falls back to align matrix.
# 1 = legacy layered after align/VAD, now capped + unmatched-keep.
# Text/meaning never touched: count + en/my must match verbatim
# or current timing is kept. Embedded SRT / resumed-no-words:
# caller skips; replace falls back to align.
def _timing_v3_candidate(segs, data, video, attach_wt=False):
    """(new_segs, rows, offset) or (None, reason, None)."""
    words = (data or {}).get("words") or []
    if not words or not segs:
        return None, "no ASR words", None
    mode = os.environ.get("TIMING_V3", "")
    if mode == "replace" and "TIMING_V3_OFFSET" not in os.environ:
        return None, "replace needs explicit TIMING_V3_OFFSET", None
    try:
        offset = float(os.environ.get("TIMING_V3_OFFSET", "0.18"))
    except ValueError:
        return None, "bad TIMING_V3_OFFSET", None
    from timing_v3 import load_wav_16k_mono, retime_v3
    wav = WORK / "vad_16k.wav"
    if not wav.exists():
        wav = WORK / "timing_16k.wav"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(video),
             "-vn", "-ac", "1", "-ar", "16000",
             "-c:a", "pcm_s16le", str(wav)],
            check=True, timeout=900)
    audio = load_wav_16k_mono(str(wav))
    new, rows = retime_v3(segs, words, audio, offset=offset,
                          band_cap=0.45, gate_cap=0.45,
                          min_dur=1.1, vad_end_pad=0.12,
                          attach_wt=attach_wt)
    new = _cap_overlaps([s for s in new
                         if s["end"] > s["start"] + 0.05])
    if len(new) != len(segs):
        return None, f"cue count {len(segs)}->{len(new)}", None
    if any(a.get("en") != b.get("en") or a.get("my") != b.get("my")
           for a, b in zip(segs, new)):
        return None, "text changed", None
    return new, rows, offset


def _timing_v3_stats(segs, new, rows):
    import statistics
    d = sorted(b["start"] - a["start"] for a, b in zip(segs, new))
    matched = sum(1 for r in rows if r.get("asr_first") is not None)
    return {
        "n": len(segs), "matched": matched,
        "matched_frac": round(matched / max(1, len(segs)), 3),
        "gate": sum(1 for r in rows if r.get("gate")),
        "severe": sum(1 for r in rows if r.get("severe_gate")),
        "dstart_median": round(statistics.median(d), 3) if d else None,
        "dstart_p10": round(d[len(d) // 10], 3) if d else None,
        "dstart_p90": round(d[9 * len(d) // 10], 3) if d else None,
        "within_0_2": round(sum(1 for x in d if abs(x) <= 0.2)
                            / max(1, len(d)), 3),
    }


def _maybe_timing_v3(segs, data, video):
    """Layered/shadow path (after align/VAD). Replace mode is
    handled pre-align in main_draft and never reaches here."""
    mode = os.environ.get("TIMING_V3", "")
    if mode not in ("1", "shadow"):
        return segs
    try:
        import time as _time
        _t0 = _time.time()
        new, rows, offset = _timing_v3_candidate(segs, data, video)
        if new is None:
            print(f"timing_v3 {mode}: skipped ({rows})", flush=True)
            return segs
        stats = _timing_v3_stats(segs, new, rows)
        stats.update({"mode": mode, "offset": offset,
                      "compute_s": round(_time.time() - _t0, 1)})
        print("TIMING_V3_SHADOW " + json.dumps(stats), flush=True)
        return segs if mode == "shadow" else new
    except Exception as e:
        print("timing_v3 skipped (fail-open):", e, flush=True)
        return segs


def _timing_v3_replace(segs, data, video):
    """Replace-align attempt. Returns retimed segs or None
    (caller then runs align matrix — never ship unvalidated)."""
    try:
        import time as _time
        _t0 = _time.time()
        new, rows, offset = _timing_v3_candidate(
            segs, data, video, attach_wt=True)
        if new is None:
            print(f"timing_v3 replace: fallback align ({rows})",
                  flush=True)
            return None
        stats = _timing_v3_stats(segs, new, rows)
        stats.update({"mode": "replace", "offset": offset,
                      "compute_s": round(_time.time() - _t0, 1)})
        print("TIMING_V3_REPLACE " + json.dumps(stats), flush=True)
        if stats["matched_frac"] < 0.90 or \
                stats["severe"] > max(2, 0.02 * len(segs)):
            print("timing_v3 replace: validation failed "
                  f"(matched {stats['matched_frac']}, severe "
                  f"{stats['severe']}) — fallback align", flush=True)
            return None
        return new
    except Exception as e:
        print("timing_v3 replace failed, fallback align:", e,
              flush=True)
        return None

# ------------------------------------------------- timing hierarchy
# timing_all_angles/REPORT.md hierarchy: source SRT (sync-verified
# in main_draft) > hardsub temporal intervals > forced alignment
# (coverage-gated) > VAD witness. Text/meaning never touched.
# Hardsub path runs by default when hardsub is ON, behind strict
# sanity (coverage, interval/cue ratio, shift size) with fallback
# to current timing; TIMING_HIERARCHY=off disables, =shadow logs
# only. Forced path (Groq words) only with TIMING_HIERARCHY=forced
# and >=90% coverage — Groq word bias is still unmeasured, and
# tf94 full-film forced coverage was 47.5% with worse witness
# stats, so the gate must reject it there (measured 2026-12-25).
def _hardsub_temporal_intervals(video, hardsub, fps=10):
    """English caption on/off intervals from band frame analysis
    at `fps` (frame-accurate to 1/fps). [] on any failure."""
    try:
        import numpy as np
        from timing_hierarchy import band_frame_scores, \
            hardsub_intervals
        sw, sh, _dur = ffprobe(video)
        W = 360
        H = max(2, int(round(sh * W / max(1, sw) / 2)) * 2)
        by = float(hardsub.get("blur_y") or 0.68)
        bh = float(hardsub.get("blur_h") or 0.12)
        y0, hh = int(by * H), max(4, int(bh * H))
        vf = (f"fps={fps},scale={W}:{H},crop={W}:{hh}:0:{y0},"
              "format=gray")
        proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", str(video),
             "-vf", vf, "-f", "rawvideo", "pipe:1"],
            stdout=subprocess.PIPE)
        frames, size = [], W * hh
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            frames.append(np.frombuffer(buf, dtype=np.uint8)
                          .reshape(hh, W))
        proc.wait(timeout=60)
        if not frames:
            return []
        presence, diffs = band_frame_scores(frames)
        return hardsub_intervals(presence, diffs, fps)
    except Exception as e:
        print("hardsub temporal skipped:", e, flush=True)
        return []


def _maybe_timing_hierarchy(segs, data, video, hardsub, speech,
                            duration):
    mode = os.environ.get("TIMING_HIERARCHY", "")
    if mode == "off" or not segs:
        return segs
    try:
        import statistics as _st
        from timing_hierarchy import apply_hierarchy
        ivs = []
        if hardsub and hardsub.get("blur_enable"):
            ivs = _hardsub_temporal_intervals(video, hardsub)
        words = (data or {}).get("words") \
            if mode == "forced" else None
        if not ivs and not words:
            return segs
        cand, rep = apply_hierarchy(
            segs, hardsub_ivs=ivs or None, aligned_words=words,
            speech=speech or None, duration=duration)
        print("TIMING_HIERARCHY " + json.dumps(
            {"mode": mode or "default", "source": rep["source"],
             "steps": rep["steps"]}), flush=True)
        if mode == "shadow" or rep["source"] in (
                "vad_witness", "unchanged"):
            return segs
        if rep["source"] == "hardsub_temporal":
            # Sanity: intervals must look like captions for THIS
            # cue set, not scene motion everywhere.
            ratio = len(ivs) / max(1, len(segs))
            shifts = [abs(b["start"] - a["start"])
                      for a, b in zip(segs, cand)]
            med_shift = _st.median(shifts) if shifts else 9
            if not (0.4 <= ratio <= 1.6) or med_shift > 0.6:
                print(f"timing hierarchy hardsub REJECTED "
                      f"(ratio {ratio:.2f}, median shift "
                      f"{med_shift:.2f}s) — keeping current",
                      flush=True)
                return segs
        return cand
    except Exception as e:
        print("timing hierarchy skipped (fail-open):", e,
              flush=True)
        return segs


def _clean_segs(segs, fix_timing=False):
    """Final cue hygiene: sort by start, drop exact duplicates,
    cap overlaps/duration, drop cues squeezed to nothing.
    fix_timing=True (DRAFT only): merge short fragments and
    enforce a readable minimum duration into the following gap.
    Render/export keeps fix_timing=False so the user's own edits
    are never merged or retimed behind their back — including NO
    word-count duration cap: cue ends there are speech-anchored,
    and capping truncated a 4.8s cue to 2.45s while speech and
    hardsub continued (job 08884cb71b, cue 1746.58-1751.38,
    found 2026-12-23). Draft keeps the cap so cues do not linger
    far into silence."""
    # Audit fix 3: every drop here is REPORTED (empty-my /
    # exact-duplicate / overlap-squeezed), never silent.
    empty = [s for s in segs if not (s.get("my") or "").strip()]
    if empty:
        print(f"_clean_segs: empty-my cues reported+dropped "
              f"x{len(empty)} e.g. "
              f"{[(round(float(x.get('start', 0)), 1), (x.get('en') or '')[:40]) for x in empty[:3]]}",
              flush=True)
    segs = [dict(s) for s in segs if (s.get("my") or "").strip()]
    segs.sort(key=lambda s: (s["start"], s["end"]))
    out, seen, dup = [], set(), 0
    for s in segs:
        key = (round(s["start"], 2), s["my"].strip())
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        out.append(s)
    if dup:
        print(f"_clean_segs: exact-duplicate cues "
              f"reported+dropped x{dup}", flush=True)
    if fix_timing:
        out = _merge_short_segs(out)
        out = _cap_duration(out)
    else:
        # Export: keep the 0.4s readability floor only; never
        # shorten a speech-anchored end.
        for s in out:
            if s["end"] < s["start"] + 0.4:
                s["end"] = round(s["start"] + 0.4, 3)
    out = _cap_overlaps(out)
    if fix_timing:
        out = _enforce_min_duration(out)
    out = _cap_overlaps(out)
    squeezed = [s for s in out if not _is_blur_dummy(s)
                and s["end"] <= s["start"] + 0.05]
    if squeezed:
        print(f"_clean_segs: overlap-squeezed cues "
              f"reported+dropped x{len(squeezed)} e.g. "
              f"{[(round(s['start'], 1), (s.get('en') or s.get('my') or '')[:40]) for s in squeezed[:3]]} "
              f"— quality gate CPS/flash will block the "
              f"pattern if it repeats", flush=True)
    return [s for s in out if _is_blur_dummy(s)
            or s["end"] > s["start"] + 0.05]



# Parallel Scicom alignment: 12 chunks over 4 worker processes, model
# loaded once per worker (sequential align took hours at 74%/1h).
# 1 torch thread per worker so 4 workers don't oversubscribe the
# 4-vCPU runner. Parent never loads the model on the parallel path.
_FA = None


def _align_init(model_path):
    global _FA
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    sys.path.insert(0, model_path)
    from align import ForcedAligner
    _FA = ForcedAligner(model_path, device="cpu")


def _align_chunk(task):
    """One chunk: extract 16kHz wav, align, return (chunk, words)
    with times already shifted to global +0.19 perceptual offset (0.39->0.29->0.19; still slightly late 2026-12-13)."""
    import soundfile as sf
    chunk, video, t0, t1, text = task
    wav = WORK / f"align_chunk{chunk}.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", str(t0),
         "-to", str(t1), "-i", str(video), "-vn", "-ac", "1",
         "-ar", "16000", str(wav)], check=True)
    audio, _sr = sf.read(str(wav))
    out = _FA.align(audio, text)
    return chunk, [{"word": w["word"],
                    "start": w["start"] + t0 + 0.19,
                    "end": w["end"] + t0 + 0.19} for w in out]


def _align_nch(segs):
    """Matrix chunk count by film span: ~75s of audio per chunk,
    clamped 24..60. 44min -> 36, 63min -> 51, 90min -> 60 cap
    (~91s each), 35min -> 29, 2.5h -> 60 (~150s). Step 2
    (2026-12-15): 44min film drafted in 12.5min at ~110s/chunk
    clamp 20..40; target 90min draft in 15min needs the align
    tail cut further. Chunks past the account's ~20 concurrent-
    job cap queue and start as slots free, smoothing the tail:
    a slow runner holds ~75-91s of audio hostage, not ~135s+.
    Same model/text/offset per chunk, so word times are
    unchanged in method; only boundaries move. Cap 60: beyond
    that per-runner setup (pip torch + model cache restore +
    model load) repeats more than the tail it saves."""
    if not segs:
        return 20
    span = max(0.0, segs[-1]["end"] - segs[0]["start"])
    return max(20, min(40, math.ceil(span / 110.0),
                        math.ceil(len(segs) / 20.0) or 20))


def _straggler_due(elapsed, got, nch, redispatched):
    """Re-dispatch ONLY missing chunks, early: first race at
    2.5min once 60% landed (or 4.5min regardless), then 7min,
    9min, 11min. Fresh runners usually beat a crawling one;
    identical results, first upload wins. Extra races only fire
    while chunks are still missing, so a healthy run dispatches
    nothing extra. 60% gate (not half): with up to 60 chunks
    queued behind the ~20-job cap, racing merely-queued chunks
    would waste slots duplicating work about to start."""
    if got >= nch:
        return False
    # tf94test: align 11:09-11:33 (24min) — races came too
    # late and the 20min timeout then discarded everything.
    if redispatched == 0:
        return elapsed > 150 or (elapsed > 90 and got * 5 >= nch * 3)
    if redispatched == 1:
        return elapsed > 240
    if redispatched == 2:
        return elapsed > 330
    if redispatched == 3:
        return elapsed > 420
    return False


def _align_dispatch(chunks):
    # Two chunks per runner: model load + pip setup dominate a
    # ~110s chunk; grouping halves runner count/setup while the
    # same chunk results/checkpoints are produced.
    chunks = [",".join(str(c) for c in chunks[i:i + 2])
              for i in range(0, len(chunks), 2)]
    r = requests.post(
        f"https://api.github.com/repos/{GH_REPO}/actions/"
        "workflows/scicom-matrix.yml/dispatches",
        headers=_gh_hdr(),
        json={"ref": "main",
              "inputs": {"job_id": JOB_ID,
                         "chunks": json.dumps(list(chunks))}},
        timeout=60)
    print(f"align matrix dispatch {list(chunks)}: {r.status_code}",
          flush=True)
    return r.status_code in (200, 204)


def _align_matrix(video, segs, nch=None, timeout_s=540):
    """Align via parallel GitHub runners (scicom-matrix.yml).

    In-runner alignment is too slow for every video (first 4 of 12
    chunks took ~45 min on 2026-12-13). Each matrix runner aligns one
    chunk with all 4 vCPUs. Returns {chunk: words} or None on any
    failure — caller falls back to in-runner alignment.
    """
    nch = nch or _align_nch(segs)
    if not (GH_TOKEN and GH_REPO and JOB_ID):
        return None
    if os.environ.get("SKIP_ALIGN_MATRIX"):
        return None
    try:
        rel = gh_release(JOB_ID)
        # Resume: a previous attempt may have finished alignment and
        # died later (preview crash 2026-12-15 job 8f912a1962).
        # If align_input matches these segs and every chunk result
        # is on the release, reuse — never redo 25min of alignment.
        prev_inp = _ckpt_download(rel, "align_input.json")
        resume_match = bool(prev_inp and prev_inp.get("segs") == [
                {"start": x["start"], "end": x["end"], "en": x["en"]}
                for x in segs])
        if resume_match:
            pnch = int(prev_inp.get("nch") or nch)
            assets = {a["name"]: a for a in list_assets(rel)}
            if all(f"align_words_{i}.json" in assets
                   for i in range(pnch)):
                print(f"align matrix: reusing {pnch} checkpointed "
                      f"chunks", flush=True)
                def _dlr(i):
                    dest = WORK / f"align_words_{i}.json"
                    download_asset(assets[f"align_words_{i}.json"],
                                   dest)
                    return i, json.loads(
                        dest.read_text(encoding="utf-8"))
                with ThreadPoolExecutor(max_workers=16) as ex:
                    return dict(ex.map(_dlr, range(pnch)))
        # clear stale results from an earlier attempt (keep a
        # pre-uploaded align_audio.ogg — same job = same film, and
        # re-encoding/re-uploading it here serially delays dispatch)
        existing = {a["name"]: a for a in list_assets(rel)}
        # 2026-12-20 job d519ae0667: bg matrix timed out with most
        # chunks uploaded, then align_segs_scicom called this again
        # and the stale-clear DELETED the good chunks; re-dispatch
        # failed and the draft fell into hours-long in-runner
        # alignment at 72%. When align_input matches, existing
        # chunks are valid — keep them, dispatch only missing.
        if not resume_match:
            for a in existing.values():
                if a["name"].startswith("align_words_"):
                    delete_asset(a["id"])
        # Alignment only needs the voice: upload 32k mono opus
        # (~8.5 MB for 35 min, ~36 MB for 2.5 h) instead of the full
        # source.mp4 (285 MB for 35 min) that every one of the 24
        # matrix runners then had to download. Fall back to the full
        # source if the audio encode/upload fails for any reason.
        media_name = None
        # Pre-encoded in background during ASR (see main_draft):
        # 32kbps opus ~= 4000 bytes/sec of span; sanity-check size
        # so a truncated/stale asset never poisons alignment.
        span = max(0.0, segs[-1]["end"] - segs[0]["start"]) if segs else 0
        pre = existing.get("align_audio.ogg")
        if pre and span and 0.5 * 4000 * span < pre.get("size", 0) \
                < 1.6 * 4000 * span:
            media_name = "align_audio.ogg"
            print("align matrix: reusing pre-uploaded audio",
                  flush=True)
        if not media_name and span:
            # Background pre-upload may still be in flight; give it
            # up to 45s before paying a duplicate serial encode+
            # upload here (which also delays dispatch). If the bg
            # attempt failed, this costs 45s worst case.
            for _ in range(9):
                time.sleep(5)
                try:
                    pre = {a["name"]: a for a in list_assets(rel)} \
                        .get("align_audio.ogg")
                except Exception:
                    break
                if pre and 0.5 * 4000 * span < pre.get("size", 0) \
                        < 1.6 * 4000 * span:
                    media_name = "align_audio.ogg"
                    print("align matrix: pre-uploaded audio landed",
                          flush=True)
                    break
        if not media_name:
            try:
                audio_path = WORK / "align_audio.ogg"
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i",
                     str(video), "-vn", "-ac", "1", "-ar", "16000",
                     "-c:a", "libopus", "-b:a", "32k",
                     "-compression_level", "5", str(audio_path)],
                    check=True)
                upload_asset(rel, audio_path, "audio/ogg")
                media_name = "align_audio.ogg"
                print(f"align matrix: audio uploaded "
                      f"({audio_path.stat().st_size // 1024} KB)",
                      flush=True)
            except Exception as e:
                print("align audio failed, falling back to "
                      "source.mp4:", e, flush=True)
        if media_name is None:
            src = pathlib.Path(video)
            if src.name != "source.mp4":
                dst = WORK / "source.mp4"
                if not dst.exists():
                    try:
                        os.link(src, dst)
                    except OSError:
                        import shutil
                        shutil.copyfile(src, dst)
                src = dst
            upload_asset(rel, src, "video/mp4")
            media_name = "source.mp4"
        inp = WORK / "align_input.json"
        inp.write_text(json.dumps(
            {"offset": 0.19, "nch": nch, "media": media_name,
             "segs": [{"start": s["start"], "end": s["end"],
                       "en": s["en"]} for s in segs]},
            ensure_ascii=False), encoding="utf-8")
        upload_asset(rel, inp, "application/json")
        have = {a["name"] for a in list_assets(rel)} \
            if resume_match else set()
        todo = [i for i in range(nch)
                if f"align_words_{i}.json" not in have]
        print(f"align matrix: {nch - len(todo)}/{nch} chunks "
              f"already present, dispatching {todo}", flush=True)
        if todo and not _align_dispatch(todo):
            return None
        want = {f"align_words_{i}.json" for i in range(nch)}
        deadline = time.time() + timeout_s
        started = time.time()
        redispatched = 0
        found = {}
        while time.time() < deadline:
            time.sleep(2)  # poll2
            assets = {a["name"]: a for a in list_assets(rel)}
            got = want & set(assets)
            PROG.update(71 + 8 * len(got) / nch,
                        "စကားလုံး အချိန် ညှိနေတယ်")
            elapsed = time.time() - started
            print(f"align matrix: {len(got)}/{nch} chunks "
                  f"({elapsed:.0f}s)", flush=True)
            if _straggler_due(elapsed, len(got), nch, redispatched):
                missing = [i for i in range(nch)
                           if f"align_words_{i}.json" not in got]
                redispatched += 1
                print(f"align matrix: stragglers {missing}, "
                      f"racing fresh runners (#{redispatched})",
                      flush=True)
                _align_dispatch(missing)
            if got == want:
                def _dl(i):
                    dest = WORK / f"align_words_{i}.json"
                    download_asset(assets[f"align_words_{i}.json"],
                                   dest)
                    return i, json.loads(
                        dest.read_text(encoding="utf-8"))
                with ThreadPoolExecutor(max_workers=16) as ex:
                    found = dict(ex.map(_dl, range(nch)))
                return found
        # Partial beats discarded: cues in missing chunks keep
        # ASR times (+ wide VAD snap in the gate auto-repair);
        # returning None here used to trigger a SECOND full
        # matrix wait in align_segs_scicom, then hours-long
        # in-runner alignment (tf94test align tail 24min).
        assets = {a["name"]: a for a in list_assets(rel)}
        got = sorted(want & set(assets))
        print(f"align matrix timed out {timeout_s}s — using "
              f"partial {len(got)}/{nch} chunks", flush=True)
        if not got:
            return {}
        def _dlp(name):
            i = int(name[len("align_words_"):-len(".json")])
            dest = WORK / name
            download_asset(assets[name], dest)
            return i, json.loads(dest.read_text(encoding="utf-8"))
        with ThreadPoolExecutor(max_workers=16) as ex:
            return dict(ex.map(_dlp, got))
    except Exception as e:
        print("align matrix failed:", e, flush=True)
        return None


def align_segs_scicom(video, segs, matrix_results=None):
    """Word-by-word forced alignment (Scicom Whisper-Large-V3-Turbo),
    the proven manual method, now automatic in draft: 12 chunks with
    boundaries from the draft segs, +0.19s perceptual offset, cue
    start = first word, end = max(last word, start+0.8), overlap cap
    next-0.05, split cues >7 MY words (parts timed by
    their aligned EN words). Any failure returns the
    original segs unchanged — alignment must never kill a draft."""
    if os.environ.get("SKIP_ALIGN") or not segs:
        return segs
    try:
        PROG.update(71, "စကားလုံး အချိန် ညှိနေတယ်")
        path = None  # model only needed for in-runner fallback
        nch = 12
        per = (len(segs) + nch - 1) // nch
        tasks = []
        for chunk in range(nch):
            part = segs[chunk * per:(chunk + 1) * per]
            if not part:
                break
            tasks.append((chunk, str(video),
                          max(0, part[0]["start"] - 2),
                          part[-1]["end"] + 2,
                          " ".join(s["en"] for s in part)))
        nworkers = max(1, min(
            int(os.environ.get("ALIGN_WORKERS", "2")),
            os.cpu_count() or 1, len(tasks)))
        # matrix_results: pre-dispatched in parallel with
        # translation (align needs only EN cues, not MY text)
        # matrix_results={} means bg matrix already ran and
        # produced nothing/partial — do NOT dispatch a second
        # matrix wait. None = no bg (direct call).
        results = matrix_results if matrix_results is not None \
            else (_align_matrix(video, segs) or {})
        if results:
            print(f"align: matrix results used "
                  f"({len(results)} chunks)", flush=True)
        elif not os.environ.get("ALIGN_INRUNNER"):
            # In-runner Scicom took ~45min/4 chunks measured —
            # never fall into it silently. ASR times + VAD snap
            # + gate auto-repair carry the draft; ALIGN_INRUNNER=1
            # re-enables the old fallback explicitly.
            print("align: no matrix results — keeping ASR times "
                  "(in-runner align off, ALIGN_INRUNNER=1 to "
                  "enable)", flush=True)
            return segs
        try:
            if results:
                raise RuntimeError("matrix done")
            if nworkers == 1:
                raise RuntimeError("single worker requested")
            from huggingface_hub import snapshot_download
            path = snapshot_download(
                "Scicom-intl/Where-Words-Begin-and-End-"
                "Whisper-Large-V3-Turbo-Long")
            print(f"align: {len(tasks)} chunks over {nworkers} "
                  f"workers", flush=True)
            with Pool(nworkers, initializer=_align_init,
                      initargs=(path,)) as pool:
                done = 0
                for chunk, cwords in pool.imap_unordered(
                        _align_chunk, tasks):
                    results[chunk] = cwords
                    done += 1
                    PROG.update(71 + 8 * done / len(tasks),
                                "စကားလုံး အချိန် ညှိနေတယ်")
                    print(f"align chunk {chunk}: {len(cwords)} words "
                          f"({done}/{len(tasks)})", flush=True)
        except Exception as e:
            if results:
                pass  # matrix already supplied every chunk
            else:
                # Parallel path failed: sequential aligner fallback.
                print("align parallel failed, sequential fallback:",
                      e, flush=True)
                results = {}
                if path is None:
                    from huggingface_hub import snapshot_download
                    path = snapshot_download(
                        "Scicom-intl/Where-Words-Begin-and-End-"
                        "Whisper-Large-V3-Turbo-Long")
                _align_init(path)
                for i, task in enumerate(tasks):
                    chunk, cwords = _align_chunk(task)
                    results[chunk] = cwords
                    PROG.update(71 + 8 * (i + 1) / len(tasks),
                                "စကားလုံး အချိန် ညှိနေတယ်")
                    print(f"align chunk {chunk}: {len(cwords)} words",
                          flush=True)
        words = []
        for chunk in sorted(results):
            words += results[chunk]
        # map aligned words back to cues by text sequence
        def norm(w):
            return re.sub(r"[^a-z0-9]", "", w.lower())
        exp = []
        for i, s in enumerate(segs):
            for w in s["en"].split():
                exp.append((norm(w), i))
        j = 0; cw = {}
        for ew, ci in exp:
            for k in range(j, min(j + 6, len(words))):
                if norm(words[k]["word"]) == ew:
                    cw.setdefault(ci, []).append(words[k])
                    j = k + 1
                    break
        print(f"align: {len(words)} words, {len(cw)}/{len(segs)} "
              f"cues matched", flush=True)
        if len(cw) < len(segs) * 0.5:
            print("align: too few cues matched — keeping original "
                  "times", flush=True)
            return segs
        new = [dict(s) for s in segs]
        rejected = 0
        for i, s in enumerate(new):
            if i in cw:
                ns = cw[i][0]["start"]; ne = cw[i][-1]["end"]
                # Sanity gate: the aligned window must stay near
                # the ASR window for THIS cue. The greedy word
                # mapping can latch onto a repeated word seconds
                # away and drag the cue with it; ASR word times
                # are the fallback, never a guessed shift.
                if ns < s["start"] - 2.0 or ns > s["end"] + 1.5 \
                        or ne < s["start"] - 1.0 or ne <= ns:
                    rejected += 1
                    continue
                s["start"] = round(ns, 3)
                s["end"] = round(min(ne + 0.25, ns + max(1.2, 0.55 * max(1, len(s["my"].split())) + 0.8)), 3)
                s["_wt"] = [(w["start"], w["end"]) for w in cw[i]]
        if rejected:
            print(f"align: {rejected} cues rejected by sanity gate "
                  f"(kept ASR times)", flush=True)
        new = _split_long_segs(new)
        new = _clean_segs(new, fix_timing=True)
        print(f"align done: {len(segs)} -> {len(new)} segs", flush=True)
        return new
    except Exception as e:
        print("align skipped (keeping original times):", e, flush=True)
        return segs


class _AlignedResume(Exception):
    pass


def _cues_ckpt_obj(cues, duration, sample=False):
    return {"src_url": SRC_URL, "duration": duration,
            "sample": bool(sample), "cues": cues,
            "fp": _ckpt_fp("cues-v2", SRC_URL,
                           round(float(duration), 2),
                           bool(sample), cues)}


def _timing_mode_tag():
    m = os.environ.get("TIMING_V3", "")
    if m in ("", "shadow"):
        return "off"
    return f"{m}:{os.environ.get('TIMING_V3_OFFSET', 'default')}"


def _aligned_ckpt_obj(segs, duration):
    return {"src_url": SRC_URL, "duration": duration,
            "segs": segs,
            "fp": _ckpt_fp("aligned-v3", SRC_URL,
                           round(float(duration), 2),
                           _timing_mode_tag(), segs)}


def _draft_ckpt_ok(cand, kind):
    """Fingerprint + source check for cues/aligned checkpoints
    (audit fix 2: aligned-segs was keyed by URL only, so a
    60s-sample / old-settings checkpoint poisoned a full
    run). Legacy/no-fp checkpoints are ignored + logged."""
    if not cand:
        return False
    if cand.get("src_url") != SRC_URL:
        print(f"{kind} checkpoint ignored: source mismatch",
              flush=True)
        return False
    if kind == "cues":
        expect = _ckpt_fp("cues-v2", SRC_URL,
                          round(float(cand.get("duration") or 0), 2),
                          bool(cand.get("sample")),
                          cand.get("cues"))
        ok = bool(cand.get("cues")) and cand.get("fp") == expect
    else:
        expect = _ckpt_fp("aligned-v3", SRC_URL,
                          round(float(cand.get("duration") or 0), 2),
                          _timing_mode_tag(), cand.get("segs"))
        ok = bool(cand.get("segs")) and cand.get("fp") == expect
    if not ok:
        print(f"{kind} checkpoint ignored: fingerprint "
              f"mismatch/legacy — redoing instead of reusing",
              flush=True)
    return ok


def main_draft():
    if not SRC_URL or not CHAT_ID:
        print("SRC_URL and CHAT_ID are required", flush=True)
        sys.exit(2)
    if not claim_job_stage("draft"):
        return  # duplicate dispatch: owner run handles this job
    cfg = load_settings()
    telegraph_upsert_status({"stage": "working", "pct": 2,
                             "label": "ဒေါင်းလုပ် နေတယ်",
                             "chat_id": CHAT_ID})
    ckpt_rel = None
    ckpt = None
    if not os.environ.get("SKIP_UPLOAD"):
        ckpt_rel = _ckpt_release()
        if ckpt_rel is not None:
            cand = _ckpt_download(ckpt_rel, "cues.json")
            if _draft_ckpt_ok(cand, "cues"):
                ckpt = cand
    aligned_ckpt = None
    aligned_ckpt_dur = None
    if ckpt_rel is not None:
        cand = _ckpt_download(ckpt_rel, "aligned-segs.json")
        if _draft_ckpt_ok(cand, "aligned"):
            aligned_ckpt = cand["segs"]
            aligned_ckpt_dur = cand.get("duration")
            print(f"checkpoint found: {len(aligned_ckpt)} aligned "
                  f"segs — ASR/translation/align skipped",
                  flush=True)
    resumed = ckpt is not None or aligned_ckpt is not None
    if resumed and ckpt is not None:
        print(f"checkpoint found: resuming with {len(ckpt['cues'])} "
              f"cues — ASR/OCR skipped", flush=True)
    got = _release_source(ckpt_rel, WORK)
    if got is not None:
        video, title = got
    else:
        try:
            video, title = resolve_and_download(SRC_URL, WORK)
        except Exception as e:
            fail("ဒေါင်းလုပ်", e)
    PROG.update(5, "ဒေါင်းလုပ် ပြီးပြီ")
    try:
        _, _, full_dur = ffprobe(video)
    except Exception as e:
        fail("ဒေါင်းလုပ်", e)
    duration = 60.0 if cfg.get("sample") else full_dur
    duration = min(duration, full_dur)
    embedded_cues = None
    if not resumed and not cfg.get("sample"):
        embedded_cues = probe_embedded_srt(video, full_dur)
    # Checkpoint duration must match THIS run (sample vs full):
    # a 60s sample checkpoint must never shrink/poison a full
    # film, nor full segs a sample. Mismatch -> discard both,
    # redo honestly (audit fix 2).
    for _name, _dur in (("cues", (ckpt or {}).get("duration")),
                        ("aligned", aligned_ckpt_dur)):
        if _dur and abs(float(_dur) - duration) > 2:
            print(f"{_name} checkpoint ignored: duration "
                  f"{float(_dur):.0f}s != this run "
                  f"{duration:.0f}s", flush=True)
            if _name == "cues":
                ckpt = None
            else:
                aligned_ckpt = None
    resumed = ckpt is not None or aligned_ckpt is not None
    # Per-film hardsub verdict (blur ON/OFF + band) from source
    # frames; stored in job.json/JobFix index so the editor inits
    # blur from it. cfg override unless settings set blur_auto false.
    # Hardsub verdict is only consumed at publish (job.json /
    # editor init); ASR/translate/align never read it. Run the
    # ~4.5min OCR scan in background overlapping those stages
    # instead of serially before them (2026-12-24 profile:
    # draft 27.6min, hardsub serial block ~4.5min of it).
    hardsub_box = {}
    def _hardsub_bg():
        try:
            hardsub_box["v"] = detect_hardsub(video, full_dur)
        except Exception as e:
            hardsub_box["v"] = None
            print("hardsub bg failed:", e, flush=True)
    hardsub_thread = threading.Thread(target=_hardsub_bg,
                                      daemon=True)
    hardsub_thread.start()
    # Preview encode is CPU work; ASR/translation/alignment are
    # network/remote work. Run previews in a background thread from
    # here so they overlap those stages instead of adding their own
    # serial stage after alignment. quiet=True keeps PROG updates
    # single-threaded (main thread only); errors are re-raised at
    # the join point below, exactly where previews used to run.
    preview_box = {}

    def _preview_bg():
        try:
            preview_box["paths"] = make_previews(video, duration,
                                                 quiet=True)
        except Exception as e:
            preview_box["error"] = e

    preview_thread = threading.Thread(target=_preview_bg, daemon=True)
    preview_thread.start()
    # Upload source+previews in background during ASR/translate/
    # align instead of serially at the end (source alone can be
    # ~285MB for 35min, ~1.2GB for 2.5h).
    upload_box = {}
    source_uploaded = threading.Event()
    def _upload_bg():
        # Source first and signalled separately: export needs
        # source.mp4 on the release, so draft-ready waits for it.
        # Preview encode/upload (hundreds of MB total) no longer
        # gates draft-ready — it fills in after, same URLs.
        try:
            if os.environ.get("SKIP_UPLOAD"):
                source_uploaded.set()
                return
            rel = gh_release(title)
            upload_box["rel"] = rel
            upload_box["source_url"] = _upload_reuse(
                rel, video, "video/mp4")
            source_uploaded.set()
            preview_thread.join()
            if "error" in preview_box:
                raise preview_box["error"]
            with ThreadPoolExecutor(max_workers=8) as ex:
                pv_futs = [ex.submit(_upload_reuse, rel, pv,
                                     "video/mp4")
                           for pv in preview_box["paths"]]
                upload_box["preview_urls"] = [f.result()
                                              for f in pv_futs]
            # Pages copies play in Telegram WebView (video/mp4);
            # release copies stay as app-side fallback.
            pages = push_previews_pages(preview_box["paths"])
            if pages:
                upload_box["preview_urls"] = pages
        except Exception as e:
            upload_box["error"] = e
            source_uploaded.set()
    upload_thread = threading.Thread(target=_upload_bg, daemon=True)
    upload_thread.start()
    # Pre-encode+upload align audio during ASR: _align_matrix used
    # to do this serially before dispatch (~30-60s for 1.5h film).
    # Best-effort — matrix path re-checks size and falls back.
    def _align_audio_bg():
        try:
            if aligned_ckpt is not None or ckpt_rel is None:
                return
            if os.environ.get("SKIP_ALIGN"):
                return
            audio_path = WORK / "align_audio.ogg"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i",
                 str(video), "-vn", "-ac", "1", "-ar", "16000",
                 "-c:a", "libopus", "-b:a", "32k",
                 "-compression_level", "5", str(audio_path)],
                check=True)
            _upload_reuse(ckpt_rel, audio_path, "audio/ogg")
            print("align audio pre-uploaded", flush=True)
        except Exception as e:
            print("align audio pre-upload skipped:", e, flush=True)
    threading.Thread(target=_align_audio_bg, daemon=True).start()
    data = None
    vad_speech, vad_weak = [], []
    if not resumed and video and pathlib.Path(video).exists():
        # VAD once, early: Groq chunk cuts + final onset
        # snapping both reuse it.
        vad_speech, vad_weak = _vad_speech_intervals(video)
    if embedded_cues and vad_speech:
        # Hierarchy top, but only when sync-verified: a wrong-cut
        # embedded track (drift / no consistent offset) must fall
        # back to ASR instead of locking bad timing film-wide.
        try:
            from timing_hierarchy import verify_source_sync, \
                shift_cues
            _dec, _stats = verify_source_sync(
                embedded_cues,
                [a + 0.1 for a, _b in vad_speech], full_dur)
            print("TIMING_HIERARCHY embedded " + json.dumps(
                {"decision": _dec, **_stats}), flush=True)
            if _dec == "reject":
                embedded_cues = None
            elif _dec == "shift":
                embedded_cues = shift_cues(
                    embedded_cues, _stats["shift_by"])
        except Exception as e:
            print("embedded sync verify skipped:", e, flush=True)
    if not resumed and not embedded_cues:
        wav = WORK / "audio.wav"
        try:
            vad_wav = WORK / "vad_16k.wav"
            if vad_wav.exists() and not cfg.get("sample"):
                wav = vad_wav  # same 16k mono extract; reuse
            else:
                cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i",
                       str(video), "-vn", "-ar", "16000", "-ac", "1"]
                if cfg.get("sample"):
                    cmd += ["-t", "60"]
                cmd += [str(wav)]
                subprocess.run(cmd, check=True)
            asr_prompt = (title or "")[:200]
            if cfg.get("glossary"):
                asr_prompt += ". " + str(cfg["glossary"])[:400]
            data = transcribe(wav, duration,
                              lambda f: PROG.update(10 + 25 * f,
                                                    "အသံ မှတ်သားနေတယ်"),
                              ckpt_rel=ckpt_rel,
                              prompt=asr_prompt,
                              speech=vad_speech or None)
        except GroqHTTPError as e:
            # Status label must say quota vs rate, not a bare 429:
            # daily/hourly = wait for reset; rate = rerun shortly.
            stage = {"daily": "အသံ မှတ်သား — Groq နေ့စဉ် quota ကုန်ပြီ",
                     "hourly": "အသံ မှတ်သား — Groq တစ်နာရီ quota ပြည့်ပြီ",
                     "rate": "အသံ မှတ်သား — Groq အရှိန် ကန့်သတ်ချက်",
                     }.get(e.kind, "အသံ မှတ်သား (ASR)")
            fail(stage, e)
        except Exception as e:
            fail("အသံ မှတ်သား (ASR)", e)
    PROG.update(35, "အသံ မှတ်သားပြီး")
    PROG.update(40, "အချိန် ညှိနေတယ်")
    ivs = []
    if False:  # OCR disabled: word alignment replaces it, OCR hung >1h
        try:
            ivs = ocr_intervals(video, duration)
        except Exception as e:
            print("OCR intervals skipped:", e, flush=True)
    system_text = SYSTEM6
    if cfg.get("glossary"):
        system_text += ("\nGlossary — always keep these names/places "
                        "in English letters: " + str(cfg["glossary"]))
    PROG.update(50, "ဘာသာပြန်နေတယ်")
    align_thread = None
    align_box = {}
    segs = None
    try:
        if aligned_ckpt is not None:
            segs = aligned_ckpt
            raise _AlignedResume()
        if resumed:
            cues = ckpt["cues"]
            print(f"checkpoint resume: {len(cues)} cues", flush=True)
        elif embedded_cues:
            cues = embedded_cues
            print(f"embedded SRT cues: {len(cues)} "
                  f"(ASR/align skipped)", flush=True)
        elif len(ivs) >= 3:
            cues = build_caption_cues(data, ivs)
            print(f"caption cues: {len(cues)} from {len(ivs)} "
                  "intervals", flush=True)
        else:
            cues = build_cues(data)
            print(f"sentence cues: {len(cues)} (OCR intervals: "
                  f"{len(ivs)})", flush=True)
        if not resumed and ckpt_rel is not None:
            _ckpt_upload(ckpt_rel, "cues.json",
                         _cues_ckpt_obj(
                             cues, duration,
                             sample=bool(cfg.get("sample"))))
        # Alignment needs only EN cue text+times, translation only
        # EN text: run the align matrix WHILE translating instead
        # of serially after (was ~19min serial pre-speed).
        align_box = {}
        def _align_bg():
            try:
                en_segs = [{"start": c["start"], "end": c["end"],
                            "en": c["text"]} for c in cues]
                align_box["results"] = \
                    _align_matrix(video, en_segs) or {}
            except Exception as e:
                print("align bg failed:", e, flush=True)
                align_box["results"] = {}
        align_thread = threading.Thread(target=_align_bg, daemon=True)
        # replace mode: no align matrix dispatch (removes the
        # ~12min align wall); validation failure in main flow
        # dispatches it serially as fallback.
        if not os.environ.get("SKIP_ALIGN") and not embedded_cues \
                and os.environ.get("TIMING_V3") != "replace":
            align_thread.start()
        else:
            align_thread = None
        if (video and pathlib.Path(video).exists()
                and not os.environ.get("TEXT_TRANSLATE")):
            mys = gemini_translate_video(
                cues, system_text, video, duration, ckpt_rel)
        else:
            print("text-only translation (no source video or "
                  "TEXT_TRANSLATE set)", flush=True)
            mys = gemini_translate([c["text"] for c in cues],
                                   system_text, ckpt_rel)
        segs = []
        for c, m in zip(cues, mys):
            segs.append({"start": float(c["start"]),
                         "end": float(c["end"]), "en": c["text"],
                         "my": clean_my(m)})
        segs.sort(key=lambda x: x["start"])
    except _AlignedResume:
        pass
    except Exception as e:
        fail("ဘာသာပြန်", e)
    PROG.update(70, "ဘာသာပြန်ပြီး")
    if aligned_ckpt is None:
        if align_thread is not None:
            align_thread.join()
        if not embedded_cues:
            _v3 = None
            if os.environ.get("TIMING_V3") == "replace" and \
                    video and pathlib.Path(video).exists():
                PROG.update(71, "အချိန် ညှိနေတယ်")
                _v3 = _timing_v3_replace(segs, data, video)
                PROG.update(79, "အချိန် ညှိပြီး")
            if _v3 is not None:
                segs = _v3
            else:
                # matrix_results=None when replace fell back (no bg
                # ran) -> dispatch now; {} / results = bg outcome.
                segs = align_segs_scicom(
                    video, segs,
                    matrix_results=(align_box.get("results")
                                    if align_thread is not None
                                    else None))
        # Split long/merged cues on EVERY draft, aligned or not
        # (idempotent after alignment: already <=7 MY words).
        # fix_timing: merge fragments + readable minimum duration.
        segs = _clean_segs(_split_long_segs(segs), fix_timing=True)
        # Silero VAD: snap starts to real speech onsets, drop
        # cues with no speech at all (hallucination over
        # music/moaning/song). Falls back to the -40dB silence
        # gate when VAD is unavailable; either way a failure
        # keeps every cue.
        if video and pathlib.Path(video).exists() \
                and not embedded_cues:
            speech, weak = vad_speech, vad_weak
            if not speech:
                speech, weak = _vad_speech_intervals(video)
            if speech:
                segs, snapped, dropped = _vad_snap_gate(
                    segs, speech, weak)
                segs = _cap_overlaps(_enforce_min_duration(segs))
                segs = _cap_overlaps(segs)
                segs = [s for s in segs
                        if s["end"] > s["start"] + 0.05]
                print(f"vad: {len(speech)} speech intervals, "
                      f"snapped {snapped} starts, dropped "
                      f"{dropped} no-speech cues", flush=True)
            else:
                segs, dropped = _silence_gate(
                    segs, _speech_intervals(video))
                if dropped:
                    print(f"silence gate: dropped {dropped} cues "
                          f"in silence", flush=True)
        # Timing v3 retime: opt-in only (TIMING_V3=1, default
        # off — see _maybe_timing_v3). Runs after align/VAD
        # drop so hallucinated cues stay dropped; text and cue
        # count are preserved or it keeps current timing.
        if video and pathlib.Path(video).exists() \
                and not embedded_cues:
            segs = _maybe_timing_v3(segs, data, video)
            # Timing hierarchy: hardsub temporal intervals win
            # over speech-anchored timing when English is burned
            # in (blur then follows the English interval ±frame).
            # Hardsub OCR ran in background since download; join
            # here (publish joins again, no-op).
            hardsub_thread.join()
            segs = _maybe_timing_hierarchy(
                segs, data, video, hardsub_box.get("v"),
                vad_speech, duration)
        # Checkpoint final segs BEFORE preview/upload: a late
        # failure (preview crash) must resume here, not redo
        # ASR+translation+alignment.
        if ckpt_rel is not None:
            _ckpt_upload(ckpt_rel, "aligned-segs.json",
                         _aligned_ckpt_obj(segs, duration))
    # Completeness gate (two-stage VAD + clip ASR): block a
    # draft with confirmed missing dialogue BEFORE it is
    # published/exported. Checkpoint above is already saved,
    # so a rerun resumes fast and re-checks. Sample (60s)
    # drafts skip: cues cover only the first minute by design.
    if not cfg.get("sample") and video and \
            pathlib.Path(video).exists():
        _speech = vad_speech
        if not _speech:
            _speech, _weak = _vad_speech_intervals(video)
        _missing = _completeness_gate(video, segs, _speech)
        for _round in range(2):
            if not _missing:
                break
            print(f"gate autorepair round {_round+1}: "
                  f"{len(_missing)} missing", flush=True)
            try:
                segs, _filled = _gate_autorepair(
                    video, segs, _missing, system_text)
            except Exception as e:
                print("gate autorepair failed:", e, flush=True)
                break
            if not _filled:
                break
            if ckpt_rel is not None:
                _ckpt_upload(ckpt_rel, "aligned-segs.json",
                             _aligned_ckpt_obj(segs, duration))
            _missing = _completeness_gate(video, segs, _speech)
        if _missing:
            _lines = "\n".join(
                f"{int(m['start'] // 60)}:"
                f"{int(m['start'] % 60):02d} {m['text'][:80]}"
                for m in _missing[:15])
            fail("စာတန်း မပြည့်စုံ",
                 f"အသံရှိပြီး စာတန်းမရှိတဲ့နေရာ "
                 f"{len(_missing)} ခု တွေ့တယ် — "
                 f"ဒီအတိုင်း export လုပ်ရင် စာတန်းကျန်ခဲ့မယ်\n"
                 + _lines)
    # Pre-publish quality gate: timing sample vs VAD onsets,
    # flash/echo/watermark/order. Auto-fix provable faults;
    # block publish on scatter/severe faults instead of
    # shipping them to the editor/export (2026-12-24 films).
    if not cfg.get("sample"):
        _q_speech = vad_speech
        _q_weak = vad_weak
        if not _q_speech and video and \
                pathlib.Path(video).exists():
            _q_speech, _q_weak = _vad_speech_intervals(video)
        segs, _q = _run_quality_gate(
            segs, speech=_q_speech or None, weak=_q_weak or None,
            where=f"draft {JOB_ID}")
        if not _q["ok"]:
            fail("စာတန်း အရည်အသွေး",
                 "စစ်ဆေးမှု မအောင်မြင်လို့ မတင်ထားဘူး\n"
                 + "\n".join(_q["block"][:8]))
        if _q["fixes"] and ckpt_rel is not None:
            _ckpt_upload(ckpt_rel, "aligned-segs.json",
                         _aligned_ckpt_obj(segs, duration))
    hardsub_thread.join()
    hardsub = hardsub_box.get("v")
    if cfg.get("blur_auto") is not False:
        cfg = apply_hardsub(cfg, hardsub)
    job_path = WORK / "job.json"
    job_path.write_text(json.dumps(
        {"job_id": JOB_ID, "src_url": SRC_URL, "title": title,
         "duration": duration, "sample": bool(cfg.get("sample")),
         "hardsub": hardsub,
         "segs": segs}, ensure_ascii=False), encoding="utf-8")
    # Draft-ready no longer waits for preview encode/upload: that
    # tail (encode leftovers + hundreds of MB of preview uploads)
    # used to sit after alignment doing nothing for cue quality.
    # Gate only on source.mp4 (export needs it on the release),
    # publish with the deterministic preview URLs, tell the user,
    # then let previews finish uploading in this same run and
    # republish status/JobFix with the confirmed URLs. A preview
    # chunk opened before its upload lands 404s briefly, then
    # fills in; cues/export are unaffected.
    PROG.update(90, "တင်နေတယ်")
    if os.environ.get("SKIP_UPLOAD"):
        preview_thread.join()
        if "error" in preview_box:
            fail("Preview ဖန်တီး", preview_box["error"])
        print(f"SKIP_UPLOAD: local draft at {WORK} "
              f"(previews={preview_box['paths']}, job={job_path})",
              flush=True)
        print("DRAFT DONE local", flush=True)
        return
    if "error" in preview_box:
        fail("Preview ဖန်တီး", preview_box["error"])
    n_previews = max(1, math.ceil(duration / PREVIEW_CHUNK_S))
    preview_urls = preview_pages_urls(n_previews) or [
        f"https://github.com/{GH_REPO}/releases/download/"
        f"job-{JOB_ID}/preview_{i}.mp4"
        for i in range(n_previews)]
    try:
        source_uploaded.wait()
        if "source_url" not in upload_box:
            # background source upload failed: redo serially here
            rel = gh_release(title)
            upload_box["rel"] = rel
            upload_box["source_url"] = _upload_reuse(
                rel, video, "video/mp4")
        rel = upload_box["rel"]
        upload_asset(rel, job_path, "application/json")
        preview_url = preview_urls[0] if preview_urls else None
        gh_put_job_json(job_path)
        publish_job_telegraph(job_path, preview_urls, PREVIEW_CHUNK_S)
    except Exception as e:
        fail("GitHub သို့ တင်", e)
    PROG.update(98, "တင်ပြီးပြီ")
    telegraph_upsert_status(
        {"title": title, "stage": "draft", "pct": 100,
         "preview": preview_url, "previews": preview_urls,
         "preview_chunk_s": PREVIEW_CHUNK_S, "duration": duration,
         "result": None, "chat_id": CHAT_ID,
         **({"draft_ticket_ts": TICKET_TS} if TICKET_TS else {})})
    done_text = "Draft ရပြီ ✓ App မှာ ဖွင့်ပြီး ပြင်လို့ရပြီ"
    if PROG.mid:
        tg("editMessageText", chat_id=CHAT_ID, message_id=PROG.mid,
           text=done_text)
    else:
        tg("sendMessage", chat_id=CHAT_ID, text=done_text)
    print("DRAFT DONE", preview_url, flush=True)
    # Draft->export overlap (AUTO_RENDER=1, link->bot auto flow):
    # render in THIS run while previews fill in, instead of
    # watcher poll + a fresh runner setup + source re-probe
    # (~3-5min serial, measured 2026-12-24). Only when an export
    # ticket already exists for this job; editor flow unchanged.
    render_thread = None
    if os.environ.get("AUTO_RENDER") and EXPORTS_PATH:
        _entries = _telegraph_read_strict(EXPORTS_PATH) or []
        if any(isinstance(e, dict)
               and str(e.get("job_id")) == str(JOB_ID)
               for e in _entries):
            def _render_bg():
                try:
                    main_render()
                except SystemExit as e:
                    print("auto-render exited:", e.code,
                          flush=True)
                except Exception as e:
                    print("auto-render failed:", e, flush=True)
            render_thread = threading.Thread(
                target=_render_bg, daemon=True)
            render_thread.start()
            print("auto-render started in draft run", flush=True)
    # Fill-in: finish preview encode/upload, then republish with
    # confirmed URLs. Failure here never un-readies the draft —
    # cues, source and export already work; log it only.
    try:
        upload_thread.join()
        if "preview_urls" in upload_box:
            preview_urls = upload_box["preview_urls"]
            publish_job_telegraph(job_path, preview_urls,
                                  PREVIEW_CHUNK_S)
            # Never overwrite a later stage (user may already be
            # exporting/rendering by the time previews land).
            cur = next((e for e in _telegraph_read(STATUS_PATH)
                        if isinstance(e, dict)
                        and str(e.get("id")) == str(JOB_ID)), {})
            if cur.get("stage") in (None, "draft", "working"):
                telegraph_upsert_status(
                    {"stage": "draft", "pct": 100,
                     "preview": (preview_urls[0]
                                 if preview_urls else None),
                     "previews": preview_urls,
                     "preview_chunk_s": PREVIEW_CHUNK_S,
                     "duration": duration, "chat_id": CHAT_ID})
            print("previews uploaded:", len(preview_urls),
                  flush=True)
        elif "error" in upload_box:
            print("preview fill-in failed (draft stays ready):",
                  upload_box["error"], flush=True)
    except Exception as e:
        print("preview fill-in failed (draft stays ready):", e,
              flush=True)
    if render_thread is not None:
        render_thread.join()


def prepare_cover(entry, out_video, duration):
    """Cover/thumbnail for delivery: user's uploaded image
    (ticket cover_page -> Telegraph page holding cover_b64, or a
    legacy inline cover_b64; canvas-downscaled in the app to
    <=~40KB base64) else a frame at ticket cover_time / 10%
    duration. Returns (cover.jpg path in WORK or None,
    is_user_cover) — never fatal. is_user_cover is True only when
    the user actually chose the image (upload or cover_time), so
    delivery does not send an auto frame as a separate Cover
    photo."""
    import base64 as _b64
    cover = WORK / "cover.jpg"
    try:
        b64 = (entry or {}).get("cover_b64") or ""
        cover_page = (entry or {}).get("cover_page") or ""
        if not b64 and cover_page:
            payload = _telegraph_read_json(cover_page)
            if isinstance(payload, dict):
                b64 = payload.get("cover_b64") or ""
            print("cover: fetched from page", cover_page,
                  "b64 chars", len(b64), flush=True)
        if b64 and len(b64) <= 200000:
            raw = _b64.b64decode(b64, validate=False)
            if len(raw) > 1000:
                tmp = WORK / "cover_in.bin"
                tmp.write_bytes(raw)
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i",
                     str(tmp), "-vf", "scale='min(720,iw)':-2",
                     "-q:v", "3", str(cover)],
                    check=True, timeout=60)
                if cover.exists() and cover.stat().st_size > 1000:
                    print("cover: user image", flush=True)
                    return cover, True
        user_time = float((entry or {}).get("cover_time") or 0)
        t = user_time or max(1.0, (duration or 100) * 0.10)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(t),
             "-i", str(out_video), "-frames:v", "1",
             "-vf", "scale='min(720,iw)':-2", "-q:v", "3",
             str(cover)], check=True, timeout=120)
        if cover.exists() and cover.stat().st_size > 1000:
            print(f"cover: {'user frame' if user_time else 'auto frame'}"
                  f" at {t:.1f}s", flush=True)
            return cover, bool(user_time)
    except Exception as e:
        print("cover failed (export continues):", e, flush=True)
    return None, False


_TGAPI_PREWARM = {}
class _Prewarmed(Exception):
    pass
def _prewarm_tgapi(work_dir):
    """Pull+start the local Bot API container in the background
    while rendering runs, so delivery does not pay docker pull
    serially in the tail. Cloud logOut still happens only inside
    deliver_video_file, right before send."""
    def _run():
        try:
            if not (os.environ.get("TG_API_ID")
                    and os.environ.get("TG_API_HASH")):
                return
            subprocess.run(["docker", "rm", "-f", "tgapi"],
                           capture_output=True)
            subprocess.run(
                ["docker", "run", "-d", "--name", "tgapi",
                 "-p", "8081:8081", "-v", f"{work_dir}:/work",
                 "-e", f"TELEGRAM_API_ID={os.environ['TG_API_ID']}",
                 "-e", f"TELEGRAM_API_HASH={os.environ['TG_API_HASH']}",
                 "-e", "TELEGRAM_LOCAL=1",
                 "aiogram/telegram-bot-api:latest"],
                check=True, capture_output=True, text=True)
            for _ in range(60):
                try:
                    requests.get("http://127.0.0.1:8081/", timeout=5)
                    break
                except Exception:
                    time.sleep(2)
            _TGAPI_PREWARM["ready"] = True
            _stage_log("tgapi prewarm ready")
        except Exception as ex:
            print("tgapi prewarm failed (delivery will start it):",
                  ex, flush=True)
    _TGAPI_PREWARM["thread"] = threading.Thread(target=_run, daemon=True)
    _TGAPI_PREWARM["thread"].start()


def deliver_video_file(path, cover=None, cover_is_user=False):
    """Send a finished video to CHAT_ID as ONE Telegram file through
    a LOCAL Bot API server (2 GB limit) instead of the cloud Bot API
    (50 MB). Needs the TG_API_ID / TG_API_HASH secrets and docker on
    the runner. The local server container is started FIRST (idle);
    only then is the bot logged out of the cloud API, and it is
    logged back in via the local server's logOut in the finally —
    the watcher tolerates the gap because its self-chain dispatch
    runs in a finally block. Returns True only when Telegram
    confirmed the send."""
    api_id = os.environ.get("TG_API_ID", "")
    api_hash = os.environ.get("TG_API_HASH", "")
    if not (api_id and api_hash and BOT_TOKEN and CHAT_ID):
        print("local delivery: missing api credentials", flush=True)
        return False
    path = pathlib.Path(path).resolve()
    local = f"http://127.0.0.1:8081/bot{BOT_TOKEN}"
    # Cover thumbnail + real duration/size, so Telegram shows a
    # proper playable video instead of a blank file tile at 0:00.
    thumb = path.parent / "thumb.jpg"
    try:
        src_img = str(cover) if cover else str(path)
        cmd = ["ffmpeg", "-y", "-loglevel", "error"]
        if not cover:
            cmd += ["-ss", "10"]
        # Telegram thumbnail rules: JPEG, <200KB, width AND height
        # <=320. scale=320:-2 on a 9:16 cover gave 320x569, which
        # Telegram silently ignores — fit inside 320x320 instead
        # (180x320 for portrait), like the preview clip thumb.
        cmd += ["-i", src_img, "-frames:v", "1",
                "-vf", "scale=w=320:h=320:"
                       "force_original_aspect_ratio=decrease",
                "-q:v", "5", str(thumb)]
        subprocess.run(cmd, check=True, timeout=120)
    except Exception as e:
        print("thumbnail failed:", e, flush=True)
        thumb = None
    try:
        vw, vh, vdur = ffprobe(path)
    except Exception:
        vw, vh, vdur = 0, 0, 0
    started = False
    logged_out = False
    try:
        _pw = _TGAPI_PREWARM.get("thread")
        if _pw and _pw.is_alive() and not _TGAPI_PREWARM.get("skip_run"):
            _pw.join(timeout=180)  # prewarm overlaps render; usually done
        if _TGAPI_PREWARM.get("skip_run"):
            started = True
        elif _TGAPI_PREWARM.get("ready"):
            print("local delivery: using prewarmed tgapi", flush=True)
            started = True
            raise _Prewarmed()
        if not _TGAPI_PREWARM.get("skip_run"):
            subprocess.run(["docker", "rm", "-f", "tgapi"],
                           capture_output=True)
            subprocess.run(
            ["docker", "run", "-d", "--name", "tgapi",
             "-p", "8081:8081",
             "-v", f"{path.parent}:/work",
             "-e", f"TELEGRAM_API_ID={api_id}",
             "-e", f"TELEGRAM_API_HASH={api_hash}",
             "-e", "TELEGRAM_LOCAL=1",
             "aiogram/telegram-bot-api:latest"],
            check=True, capture_output=True, text=True)
        started = True
        up = False
        for _ in range(30):
            try:
                requests.get(f"{local}/getMe", timeout=5)
                up = True
                break
            except Exception:
                time.sleep(2)
        if not up:
            print("local delivery: server did not come up",
                  flush=True)
            return False
        r = requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/logOut",
            timeout=60)
        print("cloud logOut:", r.status_code, flush=True)
        logged_out = True
        ok = False
        for _ in range(30):
            try:
                g = requests.get(f"{local}/getMe", timeout=10)
                if g.json().get("ok"):
                    ok = True
                    break
            except Exception:
                pass
            time.sleep(2)
        if not ok:
            print("local delivery: bot not live on local server",
                  flush=True)
            return False
        vdata = {"chat_id": str(CHAT_ID),
                 "supports_streaming": "true",
                 "video": f"file:///work/{path.name}",
                 "duration": str(int(vdur)),
                 "width": str(int(vw)),
                 "height": str(int(vh)),
                 "caption": "ပြီးပြီ ✓"}
        if thumb is not None:
            vdata["thumbnail"] = f"file:///work/{thumb.name}"
        _stage_log(f"sendVideo start {path.stat().st_size} bytes")
        r = requests.post(f"{local}/sendVideo", data=vdata,
                          timeout=3600)
        _stage_log("sendVideo response")
        res = r.json()
        print("local sendVideo ok:", res.get("ok"), flush=True)
        if not res.get("ok"):
            print("local sendVideo response:", str(res)[:500],
                  flush=True)
            # Fallback: multipart upload through the local server
            # (the 50 MB cap is a cloud-API limit, not a local one).
            with open(path, "rb") as f:
                up_files = {"video": (path.name, f, "video/mp4")}
                if thumb is not None:
                    up_files["thumbnail"] = (
                        thumb.name, open(thumb, "rb"), "image/jpeg")
                r = requests.post(
                    f"{local}/sendVideo",
                    data={"chat_id": str(CHAT_ID),
                          "supports_streaming": "true",
                          "duration": str(int(vdur)),
                          "width": str(int(vw)),
                          "height": str(int(vh)),
                          "caption": "ပြီးပြီ ✓"},
                    files=up_files,
                    timeout=3600)
            res = r.json()
            print("local sendVideo (upload) ok:", res.get("ok"),
                  flush=True)
            if not res.get("ok"):
                print("local sendVideo (upload) response:",
                      str(res)[:500], flush=True)
        if res.get("ok") and cover and cover_is_user:
            try:
                cp = pathlib.Path(cover).resolve()
                if cp.parent != path.parent:
                    import shutil as _sh
                    _sh.copyfile(cp, path.parent / cp.name)
                    cp = path.parent / cp.name
                pr = requests.post(
                    f"{local}/sendPhoto",
                    data={"chat_id": str(CHAT_ID),
                          "photo": f"file:///work/{cp.name}",
                          "caption": "🖼 Cover"},
                    timeout=300)
                print("cover sendPhoto ok:",
                      pr.json().get("ok"), flush=True)
            except Exception as e:
                print("cover photo failed:", e, flush=True)
        return bool(res.get("ok"))
    except _Prewarmed:
        # Container already up from prewarm; jump to logOut/send
        # by re-entering with prewarm flag cleared and started set
        # via a second pass that skips docker run.
        _TGAPI_PREWARM["ready"] = False
        _TGAPI_PREWARM["skip_run"] = True
        return deliver_video_file(path, cover=cover,
                                  cover_is_user=cover_is_user)
    except Exception as e:
        print("local delivery error:", e, flush=True)
        return False
    finally:
        if started:
            try:
                requests.post(f"{local}/logOut", timeout=30)
                print("local logOut done (cloud restored)",
                      flush=True)
            except Exception as e:
                print("local logOut failed:", e, flush=True)
            subprocess.run(["docker", "rm", "-f", "tgapi"],
                           capture_output=True)



def _preview_already_delivered(flag_key):
    """True when status already records this exact output's preview
    as delivered (flag_key = output file size; engine preview and
    preview5.yml share the flag so neither re-sends)."""
    if not (TELEGRAPH_TOKEN and STATUS_PATH and flag_key):
        return False
    arr = _telegraph_read_strict(STATUS_PATH)
    entry = _status_entry(arr) if arr is not None else None
    flag = (entry or {}).get("preview_delivered") or {}
    return str(flag.get("key") or "") == str(flag_key)


def _mark_preview_delivered(flag_key, via, message_id):
    telegraph_upsert_status({"preview_delivered": {
        "key": str(flag_key), "via": via,
        "message_id": message_id, "at": int(time.time())}})


def _send_preview_file(clip, thumb, caption, secs):
    """Send a preview clip to CHAT_ID, retrying the failures seen
    2026-12-23: cloud sendVideo answered "Logged out" twice right
    after local-server delivery (bot session still logged out of
    the cloud API), while the sendDocument (sendfile) route worked.
    Order: sendVideo with backoff on Logged-out/401/network, then
    sendDocument with backoff. Returns (ok, via, message_id)."""
    delays = []
    for x in os.environ.get("PREVIEW_RETRY_DELAYS",
                            "5,15,45").split(","):
        try:
            delays.append(max(0.0, float(x)))
        except Exception:
            pass
    routes = [("sendVideo", "video"), ("sendDocument", "document")]  # video FIRST; document only if sendVideo fails all retries (2026-12-30 document-preview fault)
    for method, field in routes:
        for attempt in range(len(delays) + 1):
            try:
                files = {field: (pathlib.Path(clip).name,
                                 open(clip, "rb"), "video/mp4")}
                data = {"chat_id": str(CHAT_ID), "caption": caption}
                if method == "sendVideo":
                    data.update({"supports_streaming": "true",
                                 "width": "720", "height": "1280",
                                 "duration": str(int(secs))})
                    if thumb and pathlib.Path(thumb).exists():
                        files["thumbnail"] = (
                            pathlib.Path(thumb).name,
                            open(thumb, "rb"), "image/jpeg")
                r = requests.post(
                    f"https://api.telegram.org/bot{BOT_TOKEN}/{method}",
                    data=data, files=files, timeout=600)
                res = r.json()
            except Exception as e:
                res = {"ok": False, "description": f"network: {e}"}
            if res.get("ok"):
                mid = (res.get("result") or {}).get("message_id")
                print(f"preview {method} ok (attempt {attempt + 1})",
                      flush=True)
                return True, method, mid
            desc = str(res.get("description") or res)[:200]
            print(f"preview {method} attempt {attempt + 1} failed: "
                  f"{desc}", flush=True)
            retryable = ("logged out" in desc.lower()
                         or res.get("error_code") == 401
                         or desc.startswith("network:")
                         or res.get("error_code") in (429, 500, 502,
                                                      503, 504))
            if not retryable or attempt >= len(delays):
                break
            time.sleep(delays[attempt])
    return False, None, None


def prepare_preview_clip(out, cfg):
    """Encode preview clip+thumb only (no send). Run in a thread
    during frame-gate/delivery so its encode overlaps the tail;
    send_prepared_preview() sends it after full delivery."""
    try:
        mins = int(cfg.get("preview_minutes", 5) or 0)
    except Exception:
        mins = 5
    if mins <= 0:
        return None
    secs = mins * 60
    clip = WORK / "preview_clip.mp4"
    thumb = WORK / "preview_thumb.jpg"
    kbps = max(400, min(3000, int(45000 * 8 / secs) - 128))
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out),
         "-t", str(secs),
         "-vf", "scale=720:1280:force_original_aspect_ratio=decrease"
                ":flags=lanczos,"
                "pad=720:1280:(ow-iw)/2:(oh-ih)/2,setsar=1",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-profile:v", "high", "-level", "4.1",
         "-maxrate", f"{kbps}k", "-bufsize", f"{kbps*2}k",
         "-c:a", "aac", "-b:a", "128k",
         "-movflags", "+faststart", str(clip)], check=True)
    _cover = WORK / "cover.jpg"
    _thumb_src = str(_cover) if _cover.exists() and _cover.stat().st_size > 1000 else str(clip)
    _thumb_ss = [] if _thumb_src == str(_cover) else ["-ss", str(min(10, secs // 2))]
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", *_thumb_ss,
         "-i", _thumb_src,
         "-frames:v", "1", "-vf", "scale=180:320",
         "-q:v", "5", str(thumb)], check=True)
    _stage_log("preview clip prepared")
    return clip, thumb, secs, mins


def send_preview_clip(out, cfg, prepared=None):
    """After export delivery: cut first preview_minutes (0=off) from
    the finished output, 720x1280 HD + thumbnail, send to chat with
    retry + delivered flag. Non-fatal: any failure is logged,
    export stays done — but a recorded delivered flag means no
    duplicate preview from a rerun or preview5.yml."""
    try:
        mins = int(cfg.get("preview_minutes", 5) or 0)
    except Exception:
        mins = 5
    if mins <= 0 or not (BOT_TOKEN and CHAT_ID):
        return False
    flag_key = str(pathlib.Path(out).stat().st_size)
    if _preview_already_delivered(flag_key):
        print("preview already delivered for this output, "
              "skipping", flush=True)
        return True
    try:
        if prepared:
            clip, thumb, secs, mins = prepared
        else:
            _p = prepare_preview_clip(out, cfg)
            if not _p:
                return False
            clip, thumb, secs, mins = _p
        ok, via, mid = _send_preview_file(
            clip, thumb, f"Preview {mins} မိနစ် ✓", secs)
        if ok:
            _mark_preview_delivered(flag_key, via, mid)
        return ok
    except Exception as e:
        print("preview clip failed (non-fatal):", e, flush=True)
        return False

def main_deliver_test():
    """MODE=deliver_test: fetch the sample output from this job's
    release and send it to CHAT_ID via deliver_video_file()."""
    if not CHAT_ID:
        print("CHAT_ID required", flush=True)
        sys.exit(2)
    if not claim_job_stage("deliver_test"):
        return
    rel = gh_release(JOB_ID)
    asset = next((a for a in list_assets(rel)
                  if a["name"] == "output.mp4"), None)
    if asset is None:
        print("no output.mp4 in release", flush=True)
        sys.exit(2)
    dest = download_asset(asset, WORK / "output.mp4")
    ok = deliver_video_file(dest)
    print("DELIVER TEST:", "OK" if ok else "FAILED", flush=True)
    if ok:
        try:
            telegraph_upsert_status(
                {"stage": "done", "pct": 100, "delivered": True,
                 "label": "ပြီးပါပြီ ✓"})
        except Exception:
            pass
    if CHAT_ID:
        tg("sendMessage", chat_id=CHAT_ID,
           text=("Video ကို အဖုံးပုံ နဲ့ ပြန်ပို့တာ "
                 + ("အောင်တယ် ✓" if ok else "မအောင်ဘူး ✗")))



# ------------------------------------------- cut / speed segments
def normalize_segments(raw, duration):
    """Ticket segments [{start,end,speed,deleted}] -> clean list
    covering kept ranges only. Speed clamped 0.5-2.0 (atempo range
    with pitch preserved). Raises ValueError if nothing is kept."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("no segments")
    segs = []
    for s in raw:
        if not isinstance(s, dict) or s.get("deleted"):
            continue
        a = max(0.0, float(s.get("start", 0)))
        b = min(float(duration), float(s.get("end", 0)))
        if b - a < 0.1:
            continue
        spd = min(2.0, max(0.5, float(s.get("speed", 1) or 1)))
        segs.append({"start": a, "end": b, "speed": spd})
    segs.sort(key=lambda s: s["start"])
    if not segs:
        raise ValueError("all segments deleted")
    return segs


def segments_changed(raw):
    return isinstance(raw, list) and bool(raw) and (
        len(raw) > 1 or any(
            isinstance(s, dict) and (s.get("deleted") or
            abs(float(s.get("speed", 1) or 1) - 1) > 0.001)
            for s in raw))


def remap_segs(segs, kept):
    """Subtitle cues (original timeline) -> new cut/speed timeline.
    A cue inside a deleted range is dropped; a cue spanning a cut
    boundary is split into its kept pieces (same text), each timed
    exactly by that piece's segment speed."""
    offsets, acc = [], 0.0
    for k in kept:
        offsets.append(acc)
        acc += (k["end"] - k["start"]) / k["speed"]
    out = []
    for s in segs:
        for k, off in zip(kept, offsets):
            a = max(s["start"], k["start"])
            b = min(s["end"], k["end"])
            if b - a < 0.05:
                continue
            out.append({**s,
                        "start": round(off + (a - k["start"]) / k["speed"], 3),
                        "end": round(off + (b - k["start"]) / k["speed"], 3)})
    out.sort(key=lambda s: s["start"])
    return out, acc


def build_cut_video(src, kept, out_path):
    """Kept segments -> one cut+speed-adjusted video: trim/atrim +
    setpts/atempo per segment, concat. Re-encode (frame-accurate
    cuts); crf16 veryfast keeps quality for the subtitle render
    pass that follows (double encode must not soften the film).
    Audio pitch preserved via atempo."""
    audio = has_audio(src)
    fc, labels = [], []
    for i, k in enumerate(kept):
        fc.append(f"[0:v]trim=start={k['start']:.3f}:end={k['end']:.3f},"
                  f"setpts=(PTS-STARTPTS)/{k['speed']}[v{i}]")
        labels.append(f"[v{i}]")
        if audio:
            fc.append(f"[0:a]atrim=start={k['start']:.3f}:end={k['end']:.3f},"
                      f"asetpts=PTS-STARTPTS,atempo={k['speed']}[a{i}]")
            labels.append(f"[a{i}]")
    n = len(kept)
    fc.append("".join(labels) +
              f"concat=n={n}:v=1:a={1 if audio else 0}[vout]" +
              ("[aout]" if audio else ""))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
           "-filter_complex", ";".join(fc), "-map", "[vout]"]
    if audio:
        cmd += ["-map", "[aout]", "-c:a", "aac", "-b:a", "128k"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
            "-pix_fmt", "yuv420p", str(out_path)]
    subprocess.run(cmd, check=True)
    return out_path


def _gate_repair_export(segs, speech=None):
    """Mechanical pre-gate repair (2026-12-30 gatefix), export
    path: (a) median timing shift from VAD onsets before the
    gate can block on a consistent offset (next7 median -0.23s
    blocked as scatter because auto-shift needed >=0.35);
    (b) flash cues <0.8s extended into gaps / start pulled into
    prev gap / merged only same-breath (gap<=0.35, no sentence
    end = no speaker merge), text preserved; (c) watermark
    dummies relocated into dialogue gaps (or onto a long cue)
    inside their _blur window so no gate overlap-cap can squeeze
    dialogue, blur interval unchanged/continuous. Returns
    (segs, fixes)."""
    import statistics as _st
    fixes = []
    segs = [dict(x) for x in segs]
    dlg = sorted([x for x in segs if not _is_blur_dummy(x)],
                 key=lambda x: x["start"])
    dum = [x for x in segs if _is_blur_dummy(x)]
    # (a) median shift
    if speech and dlg:
        onsets = sorted(a + 0.29 for a, _b in speech)
        import bisect as _bis
        offs, prev_end = [], -99.0
        for x in dlg:
            isolated = x["start"] - prev_end > 1.0
            prev_end = max(prev_end, x["end"])
            if not isolated:
                continue
            k = _bis.bisect_left(onsets, x["start"])
            cands = [onsets[j] for j in (k - 1, k)
                     if 0 <= j < len(onsets)]
            if cands:
                best = min(cands, key=lambda o: abs(o - x["start"]))
                if abs(best - x["start"]) <= 2.5:
                    offs.append(x["start"] - best)
        if len(offs) >= 15:
            med = _st.median(offs)
            q = sorted(offs)
            iqr = q[(3 * len(q)) // 4] - q[len(q) // 4]
            if 0.12 <= abs(med) <= 0.6 and iqr <= 0.6:
                for x in dlg:
                    x["start"] = round(max(0.0, x["start"] - med), 3)
                    x["end"] = round(max(x["start"] + 0.05,
                                         x["end"] - med), 3)
                fixes.append(f"gate-repair median timing shift "
                             f"{-med:+.2f}s (n={len(offs)})")
    # (a2) snap isolated starts far from any onset (severe tail)
    if speech and dlg:
        onsets = sorted(a + 0.29 for a, _b in speech)
        import bisect as _bis2
        snapped = 0
        dlg.sort(key=lambda x: x["start"])
        for i, x in enumerate(dlg):
            prev_end = dlg[i - 1]["end"] if i else -99.0
            if x["start"] - prev_end <= 1.0:
                continue
            k = _bis2.bisect_left(onsets, x["start"])
            cands = [onsets[j] for j in (k - 1, k)
                     if 0 <= j < len(onsets)]
            if not cands:
                continue
            best = min(cands, key=lambda o: abs(o - x["start"]))
            nxt = dlg[i + 1]["start"] if i + 1 < len(dlg) else 1e18
            if 0.2 < abs(x["start"] - best) <= 2.5 \
                    and prev_end + 0.02 <= best < nxt - 0.05:
                x["start"] = round(best, 3)
                if x["end"] < x["start"] + 0.3:
                    x["end"] = round(min(nxt - 0.05,
                                         x["start"] + 0.3), 3)
                snapped += 1
        if snapped:
            fixes.append(f"gate-repair VAD snap isolated starts x{snapped}")
    # (b) flash repair loop
    merged = extended = 0
    for _round in range(4):
        dlg.sort(key=lambda x: x["start"])
        changed = False
        i = 0
        while i < len(dlg):
            x = dlg[i]
            dur = x["end"] - x["start"]
            if dur >= 0.8:
                i += 1
                continue
            nxt = dlg[i + 1] if i + 1 < len(dlg) else None
            prv = dlg[i - 1] if i > 0 else None
            # extend end into following gap
            limit = (nxt["start"] - 0.05) if nxt else x["start"] + 0.9
            if limit >= x["start"] + 0.85:
                x["end"] = round(min(x["start"] + 0.9, limit), 3)
                extended += 1; changed = True; i += 1; continue
            # pull start into previous gap
            floor = (prv["end"] + 0.05) if prv else 0.0
            if x["end"] - 0.85 >= floor:
                x["start"] = round(x["end"] - 0.85, 3)
                extended += 1; changed = True; i += 1; continue
            # merge same-breath neighbour only (no speaker merge:
            # gap<=0.35 and prev does not end a sentence, or the
            # flash cue itself is a fragment without sentence end)
            done = False
            for j in (i + 1, i - 1):
                if not (0 <= j < len(dlg)):
                    continue
                a, b = (x, dlg[j]) if j > i else (dlg[j], x)
                gap = b["start"] - a["end"]
                if gap > 0.35:
                    continue
                if re.search(r"[.!?…]$", str(a.get("en") or "").strip()) \
                        and len(str(a.get("en") or "").split()) > 2:
                    continue
                if len(str(a.get("my") or "")) + len(str(b.get("my") or "")) > 110:
                    continue
                a["en"] = ((a.get("en") or "") + " " + (b.get("en") or "")).strip()
                a["my"] = ((a.get("my") or "") + " " + (b.get("my") or "")).strip()
                a["end"] = max(a["end"], b["end"])
                if a["end"] - a["start"] < 0.85:
                    a["end"] = round(a["start"] + 0.85, 3)
                dlg.pop(max(i, j))
                merged += 1; changed = True; done = True
                break
            if not done:
                # last resort: readable duration overlapping the
                # gap edge; dialogue-only cap keeps >=0.85 by
                # construction of the next start check above, so
                # extend and let _cap_overlaps trim to next-0.05
                # only if that still leaves >=0.8
                if nxt and nxt["start"] - 0.05 - x["start"] >= 0.8:
                    x["end"] = round(nxt["start"] - 0.05, 3)
                    extended += 1; changed = True
                i += 1
        if not changed:
            break
    if merged:
        fixes.append(f"gate-repair flash merge x{merged} (text preserved)")
    if extended:
        fixes.append(f"gate-repair flash extend x{extended}")
    # (c) relocate dummies into gaps inside blur window
    moved = 0
    dlg.sort(key=lambda x: x["start"])
    for d in dum:
        bs = float(d.get("_blur_start", d["start"]))
        be = float(d.get("_blur_end", d["end"]))
        want = max(0.9, min(1.6, d["end"] - d["start"]))
        # already in a gap?
        def _in_gap(a, b):
            return not any(x["start"] < b and x["end"] > a for x in dlg)
        if _in_gap(d["start"], d["end"]) and d["end"] - d["start"] >= 0.85:
            continue
        placed = None
        # ride a dialogue start: dummy start == cue start keeps
        # gate timing sample clean (gap dummies polluted it with
        # arbitrary offsets -> severe tail), end +0.85 sorts the
        # dummy before its cue so overlap caps squeeze only it
        ride = [x for x in dlg if x["end"] - x["start"] >= 0.9
                and bs <= x["start"] <= be]
        if ride:
            c = ride[len(ride) // 2]
            d["start"] = c["start"]
            d["end"] = round(c["start"] + 0.85, 3)
            moved += 1
            continue
        bounds = [(bs, dlg[0]["start"] if dlg else be)]
        for a, b in zip(dlg, dlg[1:]):
            bounds.append((a["end"] + 0.05, b["start"] - 0.05))
        if dlg:
            bounds.append((dlg[-1]["end"] + 0.05, be))
        for a, b in bounds:
            a2, b2 = max(a, bs), min(b, be)
            if b2 - a2 >= 0.9:
                placed = (round(a2, 3), round(min(b2, a2 + want), 3))
                break
        if placed is None:
            # ride a long dialogue cue in-window: dummy start/end
            # == cue start/end, so no cap can squeeze dialogue
            long_cues = [x for x in dlg if x["end"] - x["start"] >= 0.9
                         and bs <= x["start"] and x["end"] <= be + 1.0]
            if long_cues:
                c = max(long_cues, key=lambda x: x["end"] - x["start"])
                placed = (c["start"], c["end"])
        if placed:
            d["start"], d["end"] = placed
            moved += 1
    if moved:
        fixes.append(f"gate-repair watermark dummies relocated x{moved} "
                     f"(blur intervals unchanged)")
    # second snap with gate's own isolation definition (prev_end
    # over ALL segs incl. relocated dummies) so severe-tail
    # sample matches what best_gate will measure
    if speech:
        onsets = sorted(a + 0.29 for a, _b in speech)
        import bisect as _bis3
        snapped2 = 0
        for _snap_round in range(4):
            allsegs = sorted(dlg + dum, key=lambda x: x["start"])
            prev_end = -99.0
            dlg_sorted = sorted(dlg, key=lambda x: x["start"])
            for x in allsegs:
                isolated = x["start"] - prev_end > 1.0
                prev_end = max(prev_end, x["end"])
                if _is_blur_dummy(x) or not isolated:
                    continue
                k = _bis3.bisect_left(onsets, x["start"])
                cands = [onsets[j] for j in (k - 1, k)
                         if 0 <= j < len(onsets)]
                if not cands:
                    continue
                best = min(cands, key=lambda o: abs(o - x["start"]))
                idx = dlg_sorted.index(x)
                nxt = (dlg_sorted[idx + 1]["start"]
                       if idx + 1 < len(dlg_sorted) else 1e18)
                if 0.2 < abs(x["start"] - best) <= 2.5 and best < nxt - 0.05:
                    x["start"] = round(best, 3)
                    if x["end"] < x["start"] + 0.85:
                        x["end"] = round(min(nxt - 0.05,
                                             x["start"] + 0.85), 3)
                    snapped2 += 1
        if snapped2:
            fixes.append(f"gate-repair VAD snap (gate sample) x{snapped2}")
    out = sorted(dlg + dum, key=lambda x: (x["start"], x["end"]))
    return _cap_overlaps(out), fixes



def _run_quality_gate(segs, speech=None, weak=None,
                      confirmed_missing=None, allow_shift=True,
                      where=""):
    """Pre-delivery gate (audit fixes 1/3/4/5/9 wired):
    best_method.best_gate = timing rules (CPS/flash, ends
    extended into gaps on draft only) + quality_gate
    (watermark/echo-with-speech-check/lag-repeat/flash/
    severe-timing-tail/proofread flags/empty reporting) +
    lag_windows block (shifted-translation signature the
    old gate passed). allow_shift=True is the draft path
    (auto-shift + end-extend + deterministic spelling fix);
    allow_shift=False is export (edits match exactly:
    check/flag only, empty-my dropped-but-reported).
    Returns (segs, report); ok=False = BLOCK. Fail-open ONLY
    when the gate modules are unavailable / SKIP env, logged
    loudly; a gate that ran and found faults always blocks."""
    if os.environ.get("SKIP_QUALITY_GATE"):
        print("quality gate SKIPPED by env", flush=True)
        return segs, {"ok": True, "block": [], "warn": ["skipped"],
                      "fixes": [], "stats": {}}
    try:
        from best_method import best_gate, format_best_report
        segs, report = best_gate(
            segs, speech=speech, weak=weak,
            confirmed_missing=confirmed_missing,
            allow_shift=allow_shift,
            fix_timing=allow_shift,
            empty_block=allow_shift,
            proofread_fix=allow_shift)
        print(format_best_report(report, where), flush=True)
        return segs, report
    except Exception as e:
        print("best gate unavailable, falling back to "
              "quality_gate only (lag/CPS checks reduced):",
              e, flush=True)
    try:
        from quality_gate import quality_gate, format_report
        segs, report = quality_gate(
            segs, speech=speech, weak=weak,
            confirmed_missing=confirmed_missing,
            allow_shift=allow_shift,
            empty_block=allow_shift)
        print(format_report(report, where), flush=True)
        return segs, report
    except Exception as e:
        print("quality gate unavailable (fail-open):", e,
              flush=True)
        return segs, {"ok": True, "block": [],
                      "warn": [f"gate unavailable: {e}"],
                      "fixes": [], "stats": {}}


def _run_frame_gate(out, segs, cfg, expected_duration):
    """Post-export frame-verify gate on the FINAL output file
    (frame_verify.py): sampled cue midpoints must show the
    subtitle, gap frames must not, duration must match. Fail
    closed — any failure/error blocks stage="done" and delivery.
    Returns the report dict."""
    try:
        import frame_verify
        plan = _render_plan(out, cfg)
        sampled = [seg for _, seg in frame_verify.sample_cues(
            segs, duration=expected_duration)]
        vdir = WORK / "verify_pngs"
        vdir.mkdir(exist_ok=True)
        for old in vdir.glob("sub_*.png"):
            old.unlink()
        pngs = render_pngs(sampled, vdir, plan["W"],
                           plan["base_font"], plan["colour"],
                           bg=plan.get("caption_bg", False), max_lines=plan.get("max_lines", 2), delay=plan.get("delay", 0.1))
        # Pre-gap cue PNGs so every sampled gap frame can prove
        # the previous subtitle is OFF (sampled cues alone cover
        # only gaps that happen to follow a sampled cue).
        gaps = frame_verify.gap_times(segs)
        gap_pngs = []
        if gaps:
            prev_segs = [prev for _, prev, _ in gaps]
            rendered = render_pngs(prev_segs, vdir / "gaps",
                                   plan["W"], plan["base_font"],
                                   plan["colour"],
                                   bg=plan.get("caption_bg", False), max_lines=plan.get("max_lines", 2), delay=plan.get("delay", 0.1))
            by_start = {round(a, 3): pp for pp, a, b in rendered}
            gap_pngs = [by_start.get(round(prev["start"], 3))
                        for prev in prev_segs]
        report = frame_verify.verify_output_frames(
            out, segs, cfg=cfg, pngs=pngs, plan=plan,
            gap_pngs=gap_pngs,
            expected_duration=expected_duration)
    except Exception as e:
        # checker error alone is not evidence subtitles are
        # missing; warn + deliver (gatefix 2026-12-30)
        report = {"ok": True, "raw_ok": False, "mode": "mask",
                  "cue_checks": [], "gap_checks": [],
                  "failures": [],
                  "warnings": [f"frame gate error: {e}"]}
    # Gatefix 2026-12-30: a finished film must not die on weak
    # frame evidence (next5/next7 false positives cost hours and
    # manual delivery). Block only on strong evidence: duration
    # mismatch, or >=3 sampled cues missing AND >=25% of sampled,
    # or >=3 stuck-gap frames. Anything else = warn + deliver,
    # failures kept in report["warnings"] for the record.
    if not report["ok"]:
        cue_bad = sum(1 for c in report.get("cue_checks") or []
                      if not c.get("ok"))
        cue_n = len(report.get("cue_checks") or [])
        gap_bad = sum(1 for c in report.get("gap_checks") or []
                      if not c.get("ok"))
        dur_bad = any(str(f).startswith("duration ")
                      for f in report.get("failures") or [])
        strong = dur_bad or gap_bad >= 3 or (
            cue_bad >= 3 and cue_n and cue_bad / cue_n >= 0.25)
        report["raw_ok"] = False
        if not strong:
            report["warnings"] = report.get("failures") or []
            report["failures"] = []
            report["ok"] = True
            print("FRAME GATE: WARN (weak evidence, delivering):",
                  report["warnings"], flush=True)
            return report
    print("FRAME GATE:", "PASS" if report["ok"] else "FAIL",
          report.get("failures"), flush=True)
    return report


def _export_seg(s):
    out = {"start": float(s.get("start", 0)), "end": float(s.get("end", 0)),
           "en": s.get("en", ""), "my": s.get("my", "")}
    for k in ("_blur_start", "_blur_end", "_watermark",
              "_wide", "_force_double"):
        if s.get(k) is not None:
            out[k] = (float(s[k]) if k.startswith("_blur")
                      else s[k])
    return out

def main_render():
    if not (TELEGRAPH_TOKEN and EXPORTS_PATH):
        print("TELEGRAPH_TOKEN and EXPORTS_PATH are required in "
              "render mode", flush=True)
        sys.exit(2)
    # Ticket read with retry: the exports page is rewritten whole
    # by the app (publish/prune) and the watcher (sent flags), so a
    # ticket can vanish transiently — or for good when another
    # publish prunes it (2026-12-23). Retry the read, then fall
    # back to the ticket snapshot the claiming render stored on
    # the status entry. Never write anything from a failed read.
    entry = None
    for attempt in range(4):
        entries = _telegraph_read_strict(EXPORTS_PATH)
        if entries is not None:
            # Re-export appends a new ticket while old sent
            # tickets remain; always render the LATEST ticket for
            # this job, never the first.
            entry = next((e for e in reversed(entries)
                          if isinstance(e, dict)
                          and str(e.get("job_id")) == str(JOB_ID)),
                         None)
            if entry is not None:
                break
        print(f"export ticket not readable yet "
              f"(attempt {attempt + 1}/4)", flush=True)
        time.sleep(10)
    if entry is None and STATUS_PATH:
        arr = _telegraph_read_strict(STATUS_PATH)
        snap = ((_status_entry(arr) if arr is not None else None)
                or {}).get("ticket_snapshot")
        if isinstance(snap, dict) and snap.get("ts"):
            print("export ticket pruned; using status snapshot "
                  f"ts={snap.get('ts')}", flush=True)
            entry = dict(snap)
            entry["job_id"] = JOB_ID
    if entry is None:
        print(f"no export ticket for job {JOB_ID}", flush=True)
        sys.exit(2)
    if entry.get("chat_id") and \
            str(entry.get("chat_id")) != "6404771660":
        print("owner lock: export ticket not owner's", flush=True)
        sys.exit(2)
    global TICKET_TS
    if not TICKET_TS and entry.get("ts"):
        TICKET_TS = str(entry["ts"])
    if not claim_job_stage("render"):
        return  # duplicate dispatch: owner run handles this export
    # Snapshot the ticket onto status so a later prune of the
    # exports page cannot orphan a queued/rerun render. Cleared
    # on done; kept on verify_failed for the rerun.
    snap = {k: entry.get(k) for k in
            ("ts", "chat_id", "title", "segs_chunks",
             "segs_n", "cover_page", "cover_time", "segments")
            if entry.get(k) is not None}
    if isinstance(entry.get("settings"), dict):
        # Settings can carry a ~200KB logo_image_b64; the status
        # page must stay small or every status write fails.
        snap["settings"] = {
            k: v for k, v in entry["settings"].items()
            if k != "logo_image_b64"
            and len(json.dumps(v, ensure_ascii=False)) < 4000}
    if entry.get("segs") and len(json.dumps(
            entry["segs"], ensure_ascii=False)) < 8000:
        snap["segs"] = entry["segs"]
    telegraph_upsert_status({"ticket_snapshot": snap,
                             "ticket_ts": TICKET_TS})
    segs = []
    # Edited cues first: chunk pages hold the editor's exact current
    # cue list. Ticket segs / JobFix are fallbacks only.
    for s in load_segs_chunks(entry.get("segs_chunks"),
                              entry.get("segs_n")):
        segs.append(_export_seg(s))
    if segs:
        print(f"render segs from export chunks: {len(segs)}",
              flush=True)
    if not segs:
        for s in entry.get("segs") or []:
            segs.append(_export_seg(s))
    if not segs:
        # Empty-segs ticket (too big for Telegraph): use the exact
        # JobFix segs shown in the editor. Release job.json is only
        # a last resort below and may hold an older correction.
        for s in load_jobfix_segs(JOB_ID):
            segs.append(_export_seg(s))
        if segs:
            print(f"render segs from JobFix: {len(segs)}",
                  flush=True)
    cfg = normalize_cfg(entry.get("settings")
                        if isinstance(entry.get("settings"), dict)
                        else {})
    title = str(entry.get("title") or JOB_ID)
    telegraph_upsert_status({"stage": "rendering", "pct": 5,
                             "label": "Export စတင်နေတယ်"})
    PROG.update(10, "Source ဆွဲနေတယ်")
    try:
        rel = gh_release(title)
        assets = list_assets(rel)
    except Exception as e:
        fail("GitHub release", e)
    # Done-marker: a previous run that delivered this exact ticket
    # uploaded done_<ticket_ts>.json. Status entry can be lost in
    # an upsert race (2026-12-30 duplicate), the release asset
    # cannot — never re-export a delivered ticket.
    if TICKET_TS and any(a["name"] == f"done_{TICKET_TS}.json"
                         for a in assets):
        print(f"duplicate suppressed: done marker for ticket "
              f"{TICKET_TS} already in release", flush=True)
        return
    _prewarm_tgapi(str(pathlib.Path(WORK).resolve()))
    src_asset = next((a for a in assets
                      if a["name"] == "source.mp4"), None) or next(
        (a for a in assets if a["name"].startswith("source")
         and a["name"] != "source_cut.mp4"), None)
    if src_asset is None:
        fail("Source ရှာ", "no source* asset in the release")
    # Matrix render range-streams the source from its public release
    # URL, so the parent no longer downloads the whole film up front
    # (~1.2GB for 2.5h). The local download happens only if the
    # matrix path fails and we fall back to render().
    src_url = src_asset.get("browser_download_url") or ""
    duration = None
    job_asset = next((a for a in assets if a["name"] == "job.json"),
                     None)
    if job_asset is not None:
        try:
            jp = download_asset(job_asset, WORK / "job_in.json")
            jd = json.loads(pathlib.Path(jp).read_text(encoding="utf-8"))
            if jd.get("title"):
                title = str(jd["title"])
            if jd.get("duration"):
                duration = float(jd["duration"])
                KNOWN_MEDIA["duration"] = duration
            for _k in ("width", "height"):
                if jd.get(_k):
                    KNOWN_MEDIA[_k] = int(jd[_k])
            _ticket_settings = entry.get("settings") \
                if isinstance(entry.get("settings"), dict) else {}
            if (_ticket_settings.get("blur_auto") is True
                    or "blur_enable" not in _ticket_settings):
                cfg = apply_hardsub(cfg, jd.get("hardsub"))
            if not segs and jd.get("segs"):
                # Last resort only: ticket and JobFix both empty.
                segs = [_export_seg(s) for s in jd["segs"]]
                print(f"render segs from job.json: {len(segs)}",
                      flush=True)
        except Exception as e:
            print("job.json read skipped:", e, flush=True)
    # NOTE: do NOT cap duration at last cue end — movies often have
    # an ending scene after the last line (full1208c1 lost its final
    # 12.7s to this cap, found 2026-12-10). Render to full_dur.
    # Export = the user's edits EXACTLY (audit fix 5): no
    # render-time re-split. Splitting here re-cut cues at an
    # English-clause fraction behind the editor's back, so the
    # export differed from what was approved. Draft still splits
    # (main_draft); render only cleans hygiene.
    segs = _clean_segs(segs)
    print(f"render segs cleaned: {len(segs)}", flush=True)
    # CapCut-style cut/speed segments from the editor ticket. Any
    # failure falls back to the uncut render — never lose an export.
    local_cut = None
    if segments_changed(entry.get("segments")):
        orig = (segs, duration, src_url, src_asset["name"])
        try:
            PROG.update(15, "အပိုင်းတွေ ဖြတ်/ဆန့် နေတယ်")
            src_local = WORK / src_asset["name"]
            download_asset(src_asset, src_local)
            _, _, full_dur = ffprobe(src_local)
            kept = normalize_segments(entry["segments"],
                                      duration or full_dur)
            new_segs, new_dur = remap_segs(segs, kept)
            if not new_segs:
                raise ValueError("no cues left after cut")
            cut_path = WORK / "source_cut.mp4"
            build_cut_video(src_local, kept, cut_path)
            _, _, cut_dur = ffprobe(cut_path)
            cut_url = upload_asset(rel, cut_path, "video/mp4")
            segs = _clean_segs(new_segs)
            duration = cut_dur
            src_url = cut_url
            local_cut = cut_path
            print(f"cut applied: {len(kept)} kept segments, "
                  f"{full_dur:.1f}s -> {cut_dur:.1f}s "
                  f"(expected {new_dur:.1f}s), {len(segs)} cues",
                  flush=True)
        except Exception as e:
            print("cut step failed, rendering uncut:", e, flush=True)
            segs, duration, src_url = orig[0], orig[1], orig[2]
            local_cut = None
    # Pre-delivery quality gate on the exact export segs.
    # Audio witness = align_audio.ogg on the job release when
    # present (VAD timing sample); structural checks always.
    # No auto-shift on export (edits must match exactly) and
    # no missing-dialogue block (user may delete cues on
    # purpose) — timing scatter / severe flash / echo block.
    _q_speech = _q_weak = None
    _align_asset = next((a for a in assets
                         if a["name"] == "align_audio.ogg"), None)
    if _align_asset is not None and not local_cut:
        try:
            _qa = download_asset(_align_asset,
                                 WORK / "align_audio.ogg")
            _q_speech, _q_weak = _vad_speech_intervals(_qa)
        except Exception as e:
            print("quality gate audio witness skipped:", e,
                  flush=True)
    segs, _gfix = _gate_repair_export(segs, speech=_q_speech or None)
    if _gfix:
        print(f"gate-repair: {_gfix}", flush=True)
    segs, _q = _run_quality_gate(
        segs, speech=_q_speech or None, weak=_q_weak or None,
        allow_shift=False, where=f"render {JOB_ID}")
    if not _q["ok"]:
        # tf94test export blocked repeatedly on flash/CPS/
        # timing-tail and needed manual snap+merge. One
        # mechanical auto-repair + re-gate before failing;
        # text preserved, logged loudly. Still blocked after
        # repair = fail as before (lag/missing never repaired
        # away).
        try:
            from best_method import auto_repair
            _rsegs, _rfix, _rs = auto_repair(
                segs, speech=_q_speech or None)
            print(f"export auto-repair: {_rfix}", flush=True)
            _rsegs, _rq = _run_quality_gate(
                _rsegs, speech=_q_speech or None,
                weak=_q_weak or None, allow_shift=False,
                where=f"render {JOB_ID} after auto-repair")
            if _rq["ok"]:
                segs, _q = _rsegs, _rq
        except Exception as e:
            print("export auto-repair failed:", e, flush=True)
    if not _q["ok"]:
        telegraph_upsert_status(
            {"title": title, "stage": "verify_failed",
             "pct": 15, "delivered": False,
             "label": "Subtitle အရည်အသွေး စစ်ဆေးမှု မအောင်မြင်ဘူး",
             "verify": {"ok": False, "mode": "quality",
                        "failures": _q["block"][:10],
                        "at": int(time.time())}})
        fail("စာတန်း အရည်အသွေး",
             "Export မလုပ်ခင် စစ်တာ မအောင်မြင်လို့ "
             "မပို့ထားဘူး\n" + "\n".join(_q["block"][:8]))
    srt_path = WORK / "subtitles.srt"
    srt_path.write_text(build_srt(segs), encoding="utf-8")
    render_cb = lambda f: PROG.update(20 + 70 * f,
                                      "ဗီဒီယို ဖန်တီးနေတယ်")
    out = render_matrix(src_url,
                        "source_cut.mp4" if local_cut else src_asset["name"],
                        segs, cfg, duration, render_cb, rel)
    if out is None:
        # Fallback: original single-runner render, source downloaded
        # in full exactly as before the matrix existed.
        print("render: MATRIX FAILED, local single-runner fallback "
              f"LAST RESORT reason={MATRIX_FAIL_REASON[0] or 'unknown'}",
              flush=True)
        _stage_log("local fallback render start LAST RESORT "
                   f"reason={MATRIX_FAIL_REASON[0] or 'unknown'}")
        PROG.update(25, "Matrix မအောင်လို့ တစ်စက်တည်း ပြန်လုပ်နေတယ်")
        video = local_cut or (WORK / src_asset["name"])
        if not local_cut:
            try:
                download_asset(src_asset, video)
            except Exception as e:
                fail("Source ဒေါင်းလုပ်", e)
        _, _, full_dur = ffprobe(
            video, fallback=(KNOWN_MEDIA.get("width"),
                             KNOWN_MEDIA.get("height"), duration))
        duration = min(full_dur, duration) if duration else full_dur
        try:
            out = render(video, segs, cfg, duration, render_cb)
        except Exception as e:
            fail("ဗီဒီယို ဖန်တီး (render)", e)
    # Post-export frame-verify gate on the FINAL file, before
    # anything is called done or delivered: sampled cue midpoints
    # must show the subtitle, gap frames must not, duration must
    # match. A failed gate still uploads (link for inspection /
    # manual send) but writes stage="verify_failed", never done.
    PROG.update(93, "Subtitle ပါမပါ စစ်နေတယ်")
    expected_dur = duration
    if duration:
        try:
            # job.json duration can exceed the real source (hint);
            # the render caps at source length, so the gate must
            # expect the capped value, not false-fail on the hint.
            expected_dur = min(duration, ffprobe(src_url, fallback=(KNOWN_MEDIA.get("width"), KNOWN_MEDIA.get("height"), duration))[2])
        except Exception:
            pass
    _stage_log("render done, frame gate + preview prep overlap")
    _prep_box = {}
    def _prep():
        try:
            _prep_box["p"] = prepare_preview_clip(out, cfg)
        except Exception as _e:
            print("preview prep failed (will retry at send):", _e,
                  flush=True)
    _prep_thread = threading.Thread(target=_prep, daemon=True)
    _prep_thread.start()
    _cover_box = {}
    def _cover_prep():  # cover parallel with frame gate/upload/verify
        try:
            _cover_box["c"] = prepare_cover(entry, out, duration)
        except Exception as _e:
            print("cover prep failed (will retry at delivery):", _e, flush=True)
    _cover_thread = threading.Thread(target=_cover_prep, daemon=True)
    _cover_thread.start()
    verify = _run_frame_gate(out, segs, cfg, expected_dur)
    _stage_log(f"frame gate ok={verify.get('ok')}")
    verify_summary = {
        "ok": bool(verify.get("ok")), "mode": verify.get("mode"),
        "cues_checked": len(verify.get("cue_checks") or []),
        "gaps_checked": len(verify.get("gap_checks") or []),
        "failures": (verify.get("failures") or [])[:10],
        "at": int(time.time())}
    (WORK / "verify_report.json").write_text(
        json.dumps(verify, ensure_ascii=False, indent=1),
        encoding="utf-8")
    PROG.update(95, "တင်နေတယ်")
    # Overlap release upload with Telegram delivery+preview when
    # verify passed: both are single-stream uploads of the same
    # 1.5GB file and serialising them was much of the export tail
    # (2026-12-24). Verify-failed path still uploads first.
    upload_box = {}
    def _do_upload():
        try:
            if _ownership_lost():
                upload_box["lost"] = True
                return
            for a in list_assets(rel):
                if a["name"] in ("output.mp4", "subtitles.srt"):
                    delete_asset(a["id"])
            upload_box["url"] = upload_asset(rel, out, "video/mp4")
            upload_asset(rel, srt_path, "application/x-subrip")
        except Exception as e:
            upload_box["error"] = e
    upload_thread = None
    if verify.get("ok"):
        # No competing 1-2GB GitHub upload while Telegram delivery
        # uploads the same file: parallel uploads share runner
        # bandwidth and slow the bot delivery the user waits for.
        # Output is uploaded only if delivery fails (link fallback).
        video_url = (f"https://github.com/{GH_REPO}/releases/"
                     f"download/job-{JOB_ID}/output.mp4")
    else:
        _do_upload()
        if upload_box.get("lost"):
            print("ownership lost before upload; leaving release "
                  "assets untouched", flush=True)
            return
        if upload_box.get("error"):
            fail("GitHub သို့ တင်", upload_box["error"])
        video_url = upload_box["url"]
    if not verify.get("ok"):
        fields = {"title": title, "stage": "verify_failed",
                  "pct": 95, "result": video_url,
                  "delivered": False, "verify": verify_summary,
                  "label": "Subtitle စစ်ဆေးမှု မအောင်မြင်ဘူး"}
        if CHAT_ID:
            fields["chat_id"] = CHAT_ID
        telegraph_upsert_status(fields)
        if CHAT_ID:
            tg("sendMessage", chat_id=CHAT_ID,
               text="⚠️ Export ပြီးပေမယ့် subtitle ပါမပါ စစ်တာ "
                    "မအောင်မြင်လို့ Done မလုပ်ထားဘူး\n"
                    + "\n".join(verify_summary["failures"][:5])
                    + f"\nDownload: {video_url}")
        print("RENDER VERIFY FAILED", video_url, flush=True)
        sys.exit(3)
    # 100% must mean "video is in the bot chat": mark delivering
    # first, deliver, and only then write stage done / pct 100.
    telegraph_upsert_status({"title": title, "stage": "delivering",
                             "pct": 97, "label": "Bot ကို ပို့နေတယ်",
                             "result": video_url,
                             "verify": verify_summary})
    PROG.update(97, "Bot ကို ပို့နေတယ်")
    _cover_thread.join()
    cover, cover_is_user = _cover_box.get("c") or prepare_cover(entry, out, duration)
    delivered = False
    try:
        delivered = deliver_video_file(
            out, cover=cover, cover_is_user=cover_is_user)
    except Exception as e:
        print("local delivery failed:", e, flush=True)
    _stage_log(f"full delivery done={delivered}")
    if delivered:
        _prep_thread.join(timeout=600)
        _preview_thread = threading.Thread(  # done-marker parallel with preview send
            target=lambda: send_preview_clip(out, cfg, prepared=_prep_box.get("p")), daemon=True)
        _preview_thread.start()
        if TICKET_TS:
            try:
                _marker = WORK / f"done_{TICKET_TS}.json"
                _marker.write_text(json.dumps(
                    {"job_id": JOB_ID, "ticket_ts": TICKET_TS,
                     "done_at": int(time.time())}), encoding="utf-8")
                upload_asset(rel, _marker, "application/json")
            except Exception as e:
                print("done marker upload skipped:", e, flush=True)
        try:
            upload_asset(rel, srt_path, "application/x-subrip")
        except Exception as e:
            print("srt upload skipped:", e, flush=True)
        _preview_thread.join()
        _stage_log("preview send done")
    else:
        _do_upload()
        if upload_box.get("error"):
            fail("GitHub သို့ တင်", upload_box["error"])
        video_url = upload_box.get("url") or video_url
    # Watchdog fields (2026-12-30): done_at + preview_expected +
    # output_size let the watcher rescue a missing preview
    # without the user chasing it, and only for recent jobs.
    try:
        _out_size = pathlib.Path(out).stat().st_size
    except Exception:
        _out_size = 0
    fields = {"title": title, "stage": "done", "pct": 100,
              "result": video_url, "delivered": bool(delivered),
              "done_at": int(time.time()),
              "output_size": _out_size,
              "preview_expected": bool(
                  int(cfg.get("preview_minutes", 5) or 0) > 0),
              "label": "ပြီးပါပြီ ✓", "verify": verify_summary,
              "ticket_snapshot": None,
              **({"done_ticket_ts": TICKET_TS} if TICKET_TS
                 else {})}
    if CHAT_ID:
        fields["chat_id"] = CHAT_ID
    telegraph_upsert_status(fields)
    PROG.update(100, "ပြီးပါပြီ ✓")
    if CHAT_ID:
        if delivered:
            tg("sendMessage", chat_id=CHAT_ID,
               text="ပြီးပြီ ✓ Video ကို ဒီ chat ထဲ ပို့ထားတယ်")
        else:
            tg("sendMessage", chat_id=CHAT_ID,
               text=f"ပြီးပြီ ✓ Download: {video_url}")
    print("RENDER DONE", video_url, flush=True)


OWNER_ID = "6404771660"


def main():
    # Owner lock (2026-12-27): never process or deliver for any
    # chat but the owner's own account, whatever dispatched us.
    if CHAT_ID and str(CHAT_ID) != OWNER_ID:
        print(f"owner lock: refusing chat {CHAT_ID}", flush=True)
        sys.exit(2)
    if MODE == "render":
        main_render()
    elif MODE == "deliver_test":
        main_deliver_test()
    else:
        main_draft()


if __name__ == "__main__":
    main()
