#!/usr/bin/env python3
"""Telegram watcher — single pass, self-chaining (like the video pipes).

One run: (first time only) set the bot's Mini App menu button +
commands; poll getUpdates once using the cached offset; for every
message containing an http link, reply "လက်ခံပြီး ✓" and dispatch
process.yml for it; save the offset; sleep 50s; dispatch watch.yml
again so the chain never dies. Offset + setup flag live in ./state,
carried between runs by actions/cache.

Env: BOT_TOKEN, GH_TOKEN, GH_REPO. Optional: GH_REF (default main),
TELEGRAPH_TOKEN + EXPORTS_PATH (the editor's export-ticket page; when
set, each pass also dispatches render jobs for unsent tickets).
"""
import hashlib, hmac, html, json, os, pathlib, re, time
import urllib.parse, uuid

import requests

BOT_TOKEN = os.environ["BOT_TOKEN"]
GH_TOKEN = os.environ["GH_TOKEN"]
GH_REPO = os.environ["GH_REPO"]
REF = os.environ.get("GH_REF", "main")
TELEGRAPH_TOKEN = os.environ.get("TELEGRAPH_TOKEN", "")
EXPORTS_PATH = os.environ.get("EXPORTS_PATH", "")
JOBS_PATH = os.environ.get("JOBS_PATH", "")
API = f"https://api.telegram.org/bot{BOT_TOKEN}"
# The ?v= busts Telegram WebView's hard page cache: bump SETUP_VER
# whenever the Mini App page changes materially, and the menu
# button is re-registered with the fresh URL (2026-12-06: his phone
# kept serving the pre-fix page from cache, so the fixed editor
# never reached him until the button URL itself changed).
APP_URL = "https://tuntango79.neocities.org/subtitle/?v=3"
SETUP_VER = "3"
# Owner lock (his decision 2026-12-02): the bot serves ONLY his own
# Telegram account. Messages from anyone else are silently ignored —
# no reply, no job, no quota spent.
# ID corrected 2026-12-05: 6404771660 is his real account (@Tutoriayt),
# proven by the verified WebApp initData of his own in-app job — the
# old value 8067263811 belongs to a different account of his, which is
# why the lock silently ate his own bot-chat messages on 2026-12-02.
OWNER_ID = 6404771660
STATE = pathlib.Path("state")
STATE.mkdir(exist_ok=True)
OFF_FILE = STATE / "offset.txt"
SETUP_FILE = STATE / "setup_done"


def tg(method, **kw):
    # Retried: a transient connection reset must NEVER raise out of
    # here — on 2026-12-03 exactly that killed a run before its
    # self-chain dispatch and the whole watch chain died silently.
    for attempt in range(3):
        try:
            r = requests.post(f"{API}/{method}", json=kw, timeout=30)
            try:
                return r.json()
            except Exception:
                return {"ok": False, "status": r.status_code}
        except Exception as e:
            print(f"tg {method} attempt {attempt + 1} failed: {e}",
                  flush=True)
            time.sleep(3 * (attempt + 1))
    return {"ok": False, "status": 0}


def gh_dispatch(workflow, inputs=None):
    body = {"ref": REF}
    if inputs:
        body["inputs"] = inputs
    for attempt in range(3):
        try:
            r = requests.post(
                f"https://api.github.com/repos/{GH_REPO}/actions/"
                f"workflows/{workflow}/dispatches",
                headers={"Authorization": f"Bearer {GH_TOKEN}",
                         "Accept": "application/vnd.github+json",
                         "User-Agent": "subtitle-watcher"},
                json=body, timeout=60)
            print(f"dispatch {workflow}: HTTP {r.status_code}",
                  flush=True)
            return r.status_code
        except Exception as e:
            print(f"dispatch {workflow} attempt {attempt + 1} "
                  f"failed: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    return 0


def setup_once():
    d = tg("setChatMenuButton",
           menu_button={"type": "web_app", "text": "🎬 Subtitle App",
                        "web_app": {"url": APP_URL}})
    print("setChatMenuButton:", d.get("ok"), flush=True)
    d = tg("setMyCommands",
           commands=[{"command": "start",
                      "description": "Video link ပို့ပြီး စတင်ရန်"},
                     {"command": "help",
                      "description": "အကူအညီ"}])
    print("setMyCommands:", d.get("ok"), flush=True)
    SETUP_FILE.write_text(SETUP_VER)


def _read_tg_page(path):
    r = requests.get(f"https://api.telegra.ph/getPage/{path}",
                     params={"return_content": "true"}, timeout=30)
    d = r.json()
    if not d.get("ok"):
        return None
    text = ""

    def walk(nodes):
        nonlocal text
        for n in nodes or []:
            if isinstance(n, str):
                text += n
            elif isinstance(n, dict):
                walk(n.get("children"))

    walk(d["result"].get("content"))
    return json.loads(html.unescape(text).strip())


def _write_tg_page(path, title, entries):
    content = json.dumps(
        [{"tag": "pre",
          "children": [json.dumps(entries, ensure_ascii=False)]}],
        ensure_ascii=False)
    r = requests.post(
        "https://api.telegra.ph/editPage",
        data={"access_token": TELEGRAPH_TOKEN, "path": path,
              "title": title, "content": content}, timeout=30)
    return r.json().get("ok")


def _verify_init_data(init_data):
    """Verify a Telegram WebApp initData string against our bot
    token; return the user dict when genuine, else None. Only a
    real Telegram client opened through this bot can produce one,
    so a verified job cannot be forged from a web page view."""
    try:
        pairs = dict(urllib.parse.parse_qsl(init_data))
        given = pairs.pop("hash", "")
        if not given:
            return None
        dcs = "\n".join(f"{k}={pairs[k]}" for k in sorted(pairs))
        secret = hmac.new(b"WebAppData", BOT_TOKEN.encode(),
                          hashlib.sha256).digest()
        calc = hmac.new(secret, dcs.encode(),
                        hashlib.sha256).hexdigest()
        if not hmac.compare_digest(calc, given):
            return None
        return json.loads(pairs.get("user") or "{}")
    except Exception:
        return None


def poll_jobs():
    """Dispatch a draft job for every unsent job request the Mini
    App wrote to the JOBS_PATH Telegraph page (his 2026-12-02 ask:
    start work from inside the app, no bot-chat pasting). Only
    requests with a verified Telegram initData are honoured, so
    the Gemini quota cannot be burned by a forged page entry."""
    if not (TELEGRAPH_TOKEN and JOBS_PATH):
        return
    try:
        entries = _read_tg_page(JOBS_PATH)
        if not isinstance(entries, list):
            return
        changed = False
        for e in entries:
            if isinstance(e, dict) and not e.get("sent"):
                user = _verify_init_data(e.get("init") or "")
                url = (e.get("url") or "").strip()
                if user and re.match(r"https?://\S+$", url):
                    print("job from user:", user.get("id"),
                          user.get("username"), url[:60], flush=True)
                    # Mini App supplies job_id so it can poll that
                    # project's % from the moment it is submitted.
                    jid = str(e.get("job_id") or "")
                    if not re.fullmatch(r"[A-Za-z0-9_-]{4,32}", jid):
                        jid = uuid.uuid4().hex[:10]
                    gh_dispatch("process.yml",
                                {"src_url": url,
                                 "chat_id": str(user.get("id")),
                                 "message_id": "",
                                 "job_id": jid,
                                 "mode": "draft"})
                else:
                    print("job rejected (unverified or bad url)",
                          flush=True)
                e["sent"] = True
                changed = True
        if changed:
            print("jobs page write-back:",
                  _write_tg_page(JOBS_PATH, "Subtitle-Jobs-12-02",
                                 entries), flush=True)
    except Exception as e:
        print("jobs poll skipped:", e, flush=True)


def poll_exports():
    """Dispatch a render job for every unsent export ticket on the
    EXPORTS_PATH Telegraph page, then mark them sent and write the
    page back. Any failure is swallowed — polling must never kill
    the watch loop."""
    if not (TELEGRAPH_TOKEN and EXPORTS_PATH):
        return
    try:
        r = requests.get(
            f"https://api.telegra.ph/getPage/{EXPORTS_PATH}",
            params={"return_content": "true"}, timeout=30)
        d = r.json()
        if not d.get("ok"):
            print("exports getPage not ok", flush=True)
            return
        text = ""

        def walk(nodes):
            nonlocal text
            for n in nodes or []:
                if isinstance(n, str):
                    text += n
                elif isinstance(n, dict):
                    walk(n.get("children"))

        walk(d["result"].get("content"))
        entries = json.loads(html.unescape(text).strip())
        if not isinstance(entries, list):
            return
        changed = False
        for e in entries:
            if isinstance(e, dict) and not e.get("sent"):
                # Owner lock: render only the owner's own tickets
                # (an empty chat_id is the owner's browser fallback).
                if str(e.get("chat_id") or "") not in ("",
                                                       str(OWNER_ID)):
                    e["sent"] = True
                    changed = True
                    continue
                gh_dispatch("process.yml",
                            {"job_id": str(e.get("job_id", "")),
                             "chat_id": str(e.get("chat_id") or ""),
                             "message_id": "", "src_url": "",
                             "mode": "render"})
                e["sent"] = True
                changed = True
        if changed:
            content = json.dumps(
                [{"tag": "pre",
                  "children": [json.dumps(entries,
                                          ensure_ascii=False)]}],
                ensure_ascii=False)
            r = requests.post(
                "https://api.telegra.ph/editPage",
                data={"access_token": TELEGRAPH_TOKEN,
                      "path": EXPORTS_PATH,
                      "title": "Subtitle-Exports-12-01",
                      "content": content}, timeout=30)
            print("exports page write-back:", r.json().get("ok"),
                  flush=True)
    except Exception as e:
        print("exports poll skipped:", e, flush=True)


def main():
    processed = 0
    try:
        # DEBUG (2026-12-02): print which bot this token actually is.
        # Everything lives INSIDE this try so the self-chain dispatch
        # in finally runs no matter what fails above it.
        me = tg("getMe")
        print("getMe:", (me.get("result") or {}).get("username"),
              (me.get("result") or {}).get("id"), flush=True)
        if (not SETUP_FILE.exists()
                or SETUP_FILE.read_text().strip() != SETUP_VER):
            setup_once()
        offset = 0
        if OFF_FILE.exists():
            try:
                offset = int(OFF_FILE.read_text().strip() or 0)
            except ValueError:
                offset = 0
        wh = tg("getWebhookInfo")
        pending = (wh.get("result") or {}).get("pending_update_count")
        print("offset=", offset, "pending=", pending, flush=True)
        r = requests.get(f"{API}/getUpdates",
                         params={"offset": offset, "timeout": 5,
                                 "allowed_updates": '["message"]'},
                         timeout=30)
        data = r.json()
        if not data.get("ok"):
            print("getUpdates not ok:", data, flush=True)
        if not data.get("result") and pending:
            # Self-heal: updates are waiting but the stored offset
            # skips past them (poisoned bookmark) — refetch from 0.
            print("offset skips pending updates; refetching from 0",
                  flush=True)
            r = requests.get(f"{API}/getUpdates",
                             params={"offset": 0, "timeout": 5,
                                     "allowed_updates": '["message"]'},
                             timeout=30)
            data = r.json()
        for upd in data.get("result", []):
            offset = upd["update_id"] + 1
            msg = upd.get("message") or {}
            # DEBUG (2026-12-02): log every sender so a wrong OWNER_ID
            # can be diagnosed from the run log.
            print("update: from_id=", (msg.get("from") or {}).get("id"),
                  "chat_id=", (msg.get("chat") or {}).get("id"),
                  "text=", (msg.get("text") or "")[:60], flush=True)
            # Owner lock: silently ignore everyone but the owner.
            if (msg.get("from") or {}).get("id") != OWNER_ID:
                continue
            # Video/document sent to the bot = a source film (e.g.
            # forwarded without forward tag from a private channel).
            # Hand its file_id to checkvd.yml, which downloads it via
            # a local Bot API server and submits a draft job. Without
            # this the update was silently consumed and the file_id
            # lost (2026-12-17).
            vid = msg.get("video") or msg.get("document")
            if vid and (msg.get("video") or str(
                    vid.get("mime_type") or "").startswith("video")):
                chat = (msg.get("chat") or {}).get("id")
                tg("sendMessage", chat_id=chat,
                   text="လက်ခံပြီး ✓ လုပ်နေပါတယ်…",
                   reply_to_message_id=msg.get("message_id"))
                gh_dispatch("checkvd.yml",
                            {"file_id": vid.get("file_id", ""),
                             "file_unique_id":
                                 vid.get("file_unique_id", ""),
                             "src_label": "telegram-video-"
                                 + str(vid.get("file_unique_id", "")),
                             "title": (msg.get("caption") or "")[:80]})
                processed += 1
                continue
            text = msg.get("text") or msg.get("caption") or ""
            m = re.search(r"https?://\S+", text)
            chat = (msg.get("chat") or {}).get("id")
            if not m or chat is None:
                continue
            url = m.group(0).rstrip(").,]>\"'")
            rep = tg("sendMessage", chat_id=chat,
                     text="လက်ခံပြီး ✓ လုပ်နေပါတယ်…",
                     reply_to_message_id=msg.get("message_id"))
            mid = (rep.get("result") or {}).get("message_id", "")
            job_id = uuid.uuid4().hex[:10]
            gh_dispatch("process.yml",
                        {"src_url": url, "chat_id": str(chat),
                         "message_id": str(mid), "job_id": job_id,
                         "mode": "draft"})
            processed += 1
        OFF_FILE.write_text(str(offset))
        poll_jobs()
        poll_exports()
    finally:
        print(f"processed {processed} job(s); self-chaining…",
              flush=True)
        time.sleep(50)
        gh_dispatch("watch.yml")


if __name__ == "__main__":
    main()
