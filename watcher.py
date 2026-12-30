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
# Status page (already passed by watch.yml): checked BEFORE every
# dispatch so a ticket a live/finished run already owns is never
# dispatched twice (2026-12-23 duplicate draft/export runs).
STATUS_PATH = os.environ.get("STATUS_PATH", "")
CLAIM_STALE_S = 300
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
    """Page JSON, or None on ANY failure. Write-back callers must
    treat None as "do not write": writing a stale/empty snapshot
    over the exports/jobs page is how tickets got pruned by an
    unrelated publish (2026-12-23)."""
    try:
        r = requests.get(f"https://api.telegra.ph/getPage/{path}",
                         params={"return_content": "true"},
                         timeout=30)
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
    except Exception as e:
        print("telegraph page read failed:", path, e, flush=True)
        return None


# ------------------------------------------- duplicate-dispatch guard
def _load_status():
    """{job_id: status entry}, {} when no status store configured,
    None when configured but unreadable (caller skips dispatch
    this pass rather than risk a duplicate; next pass retries)."""
    if not (TELEGRAPH_TOKEN and STATUS_PATH):
        return {}
    arr = _read_tg_page(STATUS_PATH)
    if not isinstance(arr, list):
        return None
    return {str(e.get("id")): e for e in arr
            if isinstance(e, dict) and e.get("id") is not None}


def _dispatch_blocked(status, job_id, mode, ticket_ts, now=None):
    """Reason not to dispatch, or None. Mirrors engine claim:
    same ticket already terminal, or a live run owns this
    job+stage for THIS ticket. A newer ticket is never blocked
    (workflow concurrency queues it behind the running one)."""
    entry = (status or {}).get(str(job_id))
    if not entry:
        return None
    ts = str(ticket_ts or "")
    if ts and mode == "render" and entry.get("stage") == "done" \
            and str(entry.get("done_ticket_ts") or "") == ts:
        return "export ticket already done"
    if ts and mode == "render" and entry.get("stage") == "done" \
            and entry.get("delivered"):
        try:
            if int(ts) <= int(float(entry.get("done_at") or 0)) * 1000:
                return "job already done+delivered"
        except Exception:
            pass
    if ts and mode == "draft" \
            and entry.get("stage") in ("draft", "done") \
            and str(entry.get("draft_ticket_ts") or "") == ts:
        return "draft ticket already done"
    try:
        fresh = (now or time.time()) - float(
            entry.get("heartbeat_at") or 0) < CLAIM_STALE_S
    except Exception:
        fresh = False
    if fresh and entry.get("owner_stage") == mode \
            and entry.get("owner_run"):
        owner_ts = str(entry.get("ticket_ts") or "")
        if not ts or not owner_ts or owner_ts == ts:
            return f"live run {entry.get('owner_run')} owns {mode}"
    return None


def _ticket_key(e):
    return (str(e.get("job_id") or ""), str(e.get("ts") or ""))


def _merge_sent(latest, sent_keys):
    """Mark sent on the LATEST page entries only; entries added
    since our snapshot (app publish) are preserved untouched."""
    out = []
    for e in latest or []:
        if isinstance(e, dict) and _ticket_key(e) in sent_keys:
            e = {**e, "sent": True}
        out.append(e)
    return out


def _write_back_merged(path, title, sent_keys):
    """Read-merge-retry write-back of sent flags. Never writes a
    stale snapshot: re-reads the page, merges only our sent flags
    onto it, writes, verifies. Returns True when verified."""
    if not sent_keys:
        return True
    for attempt in range(3):
        latest = _read_tg_page(path)
        if not isinstance(latest, list):
            time.sleep(2 + attempt * 3)
            continue
        if not _write_tg_page(path, title,
                              _merge_sent(latest, sent_keys)):
            time.sleep(2 + attempt * 3)
            continue
        check = _read_tg_page(path)
        if isinstance(check, list) and all(
                e.get("sent") for e in check
                if isinstance(e, dict)
                and _ticket_key(e) in sent_keys):
            return True
        print("write-back clobbered, re-merging", path,
              f"(attempt {attempt + 1})", flush=True)
        time.sleep(1 + attempt * 2)
    print("write-back FAILED after retries:", path, flush=True)
    return False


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


def _mark_dispatching(path, title, key):
    """Write dispatching_at for one ticket BEFORE dispatching it,
    verified by readback. Returns False when the mark could not
    be verified — caller must not dispatch (duplicate risk)."""
    for attempt in range(3):
        latest = _read_tg_page(path)
        if not isinstance(latest, list):
            time.sleep(2 + attempt * 3); continue
        now = time.time()
        out = [{**e, "dispatching_at": now}
               if isinstance(e, dict) and _ticket_key(e) == key
               else e for e in latest]
        if not _write_tg_page(path, title, out):
            time.sleep(2 + attempt * 3); continue
        check = _read_tg_page(path)
        if isinstance(check, list) and any(
                isinstance(e, dict) and _ticket_key(e) == key
                and e.get("dispatching_at") for e in check):
            return True
        time.sleep(1 + attempt * 2)
    return False


def poll_jobs():
    """Dispatch a draft job for every unsent job request the Mini
    App wrote to the JOBS_PATH Telegraph page (his 2026-12-02 ask:
    start work from inside the app, no bot-chat pasting). Only
    requests with a verified Telegram initData are honoured, so
    the Gemini quota cannot be burned by a forged page entry.
    A ticket is marked sent ONLY when its dispatch succeeded or
    the status page proves a run already owns/finished it."""
    if not (TELEGRAPH_TOKEN and JOBS_PATH):
        return
    try:
        entries = _read_tg_page(JOBS_PATH)
        if not isinstance(entries, list):
            return
        status = _load_status()
        if status is None:
            print("jobs poll skipped: status unreadable, "
                  "not risking duplicate dispatch", flush=True)
            return
        sent_keys = set()
        for e in entries:
            if not (isinstance(e, dict) and not e.get("sent")):
                continue
            # A previous pass marked this ticket dispatching and
            # may have dispatched it before its sent write-back
            # landed (2026-12-30: two process runs 81s apart).
            # Never dispatch again while that mark is fresh.
            try:
                if time.time() - float(e.get("dispatching_at") or 0) < 7200:
                    continue
            except Exception:
                pass
            user = _verify_init_data(e.get("init") or "")
            url = (e.get("url") or "").strip()
            if not (user and user.get("id") == OWNER_ID and re.match(r"https?://\S+$", url)):
                print("job rejected (unverified or bad url)",
                      flush=True)
                sent_keys.add(_ticket_key(e))  # poison: drop it
                continue
            jid = str(e.get("job_id") or "")
            if not re.fullmatch(r"[A-Za-z0-9_-]{4,32}", jid):
                jid = uuid.uuid4().hex[:10]
            blocked = _dispatch_blocked(status, jid, "draft",
                                         e.get("ts"))
            if blocked:
                print(f"job {jid} dispatch suppressed: {blocked}",
                      flush=True)
                sent_keys.add(_ticket_key(e))
                continue
            print("job from user:", user.get("id"),
                  user.get("username"), url[:60], flush=True)
            if not _mark_dispatching(JOBS_PATH,
                                     "Subtitle-Jobs-12-02",
                                     _ticket_key(e)):
                print(f"job {jid} dispatching mark failed; "
                      "skipping dispatch", flush=True)
                continue
            code = gh_dispatch(
                "process.yml",
                {"src_url": url, "chat_id": str(user.get("id")),
                 "message_id": "", "job_id": jid, "mode": "draft",
                 "ticket_ts": str(e.get("ts") or "")})
            if code in (200, 204):
                sent_keys.add(_ticket_key(e))
            else:
                print(f"job {jid} dispatch HTTP {code}; ticket "
                      "left unsent for next pass", flush=True)
        if sent_keys:
            print("jobs page write-back:",
                  _write_back_merged(JOBS_PATH,
                                     "Subtitle-Jobs-12-02",
                                     sent_keys), flush=True)
    except Exception as e:
        print("jobs poll skipped:", e, flush=True)

def poll_exports():
    """Dispatch a render job for every unsent export ticket on the
    EXPORTS_PATH Telegraph page. Sent flags are written back with
    read-merge-retry (never a stale snapshot), a ticket is marked
    sent only on dispatch success or proven ownership, and the
    status page is checked before dispatch so the same ticket is
    never rendered twice. Any failure is swallowed — polling must
    never kill the watch loop."""
    if not (TELEGRAPH_TOKEN and EXPORTS_PATH):
        return
    try:
        entries = _read_tg_page(EXPORTS_PATH)
        if not isinstance(entries, list):
            print("exports page unreadable; skipping pass",
                  flush=True)
            return
        status = _load_status()
        if status is None:
            print("exports poll skipped: status unreadable, "
                  "not risking duplicate dispatch", flush=True)
            return
        sent_keys = set()
        for e in entries:
            if not (isinstance(e, dict) and not e.get("sent")):
                continue
            # A previous pass marked this ticket dispatching and
            # may have dispatched it before its sent write-back
            # landed (2026-12-30: two process runs 81s apart).
            # Never dispatch again while that mark is fresh.
            try:
                if time.time() - float(e.get("dispatching_at") or 0) < 7200:
                    continue
            except Exception:
                pass
            # Owner lock: render only the owner's own tickets
            # (an empty chat_id is the owner's browser fallback).
            if (e.get("init") and ((_verify_init_data(e.get("init") or "") or {}).get("id") != OWNER_ID)) or (not e.get("init") and str(e.get("chat_id") or "") !=
                                                   str(OWNER_ID)):
                sent_keys.add(_ticket_key(e))
                continue
            jid = str(e.get("job_id", ""))
            blocked = _dispatch_blocked(status, jid, "render",
                                         e.get("ts"))
            if blocked:
                print(f"export {jid} dispatch suppressed: "
                      f"{blocked}", flush=True)
                sent_keys.add(_ticket_key(e))
                continue
            if not _mark_dispatching(EXPORTS_PATH,
                                     "Subtitle-Exports-12-01",
                                     _ticket_key(e)):
                print(f"export {jid} dispatching mark failed; "
                      "skipping dispatch", flush=True)
                continue
            code = gh_dispatch(
                "process.yml",
                {"job_id": jid,
                 "chat_id": str(OWNER_ID),
                 "message_id": "", "src_url": "",
                 "mode": "render",
                 "ticket_ts": str(e.get("ts") or "")})
            if code in (200, 204):
                sent_keys.add(_ticket_key(e))
            else:
                print(f"export {jid} dispatch HTTP {code}; "
                      "ticket left unsent for next pass",
                      flush=True)
        if sent_keys:
            print("exports page write-back:",
                  _write_back_merged(EXPORTS_PATH,
                                     "Subtitle-Exports-12-01",
                                     sent_keys), flush=True)
    except Exception as e:
        print("exports poll skipped:", e, flush=True)

# ------------------------------------------- watchdog (2026-12-30)
# Yesterday a render ticket stalled at 10% for ~45 min and nobody
# restarted it; a second manual ticket then caused a duplicate
# wait of 84 min. The watcher now rescues, exactly once per
# ticket, with the SAME ticket_ts so the engine claim/terminal
# guard makes a double-send impossible:
#  * stalled run: non-terminal stage, heartbeat 10 min..6 h old,
#    owner_stage draft/render, ticket known -> redispatch once.
#  * missing preview: done+delivered, preview expected, no
#    preview_delivered message_id, finished <6 h ago -> dispatch
#    preview5.yml (its delivered flag suppresses duplicates).
# The 6 h window stops ancient jobs from being resurrected.
WATCHDOG_STALE_S = 600
WATCHDOG_WINDOW_S = 6 * 3600


def _watchdog_action(entry, now=None):
    """Pure decision: ("redispatch", mode, ticket_ts) |
    ("preview", job_id, None) | None."""
    if not isinstance(entry, dict) or not entry.get("id"):
        return None
    now = now or time.time()
    stage = str(entry.get("stage") or "")
    if stage == "done":
        if not entry.get("delivered"):
            return None
        if entry.get("preview_expected") is False:
            return None
        flag = entry.get("preview_delivered") or {}
        if flag.get("message_id"):
            return None
        done_at = float(entry.get("done_at")
                        or (entry.get("verify") or {}).get("at") or 0)
        if not done_at or now - done_at < WATCHDOG_STALE_S \
                or now - done_at > WATCHDOG_WINDOW_S:
            return None
        rescue = entry.get("preview_rescue") or {}
        if int(rescue.get("count") or 0) >= 2:
            return None
        if now - float(rescue.get("at") or 0) < 1800:
            return None
        return ("preview", str(entry["id"]), None)
    if stage in ("failed", "verify_failed", "draft"):
        return None
    mode = str(entry.get("owner_stage") or "")
    ticket = str(entry.get("ticket_ts") or "")
    if mode not in ("draft", "render") or not ticket:
        return None
    try:
        age = now - float(entry.get("heartbeat_at") or 0)
    except Exception:
        return None
    if age < WATCHDOG_STALE_S or age > WATCHDOG_WINDOW_S:
        return None
    wd = entry.get("watchdog") or {}
    if str(wd.get("ticket") or "") == ticket \
            and int(wd.get("count") or 0) >= 1:
        return None
    return ("redispatch", mode, ticket)


def _status_mark(job_id, fields):
    """Merge fields into one status entry, read-merge-retry,
    never writing a stale snapshot over other jobs."""
    for attempt in range(3):
        latest = _read_tg_page(STATUS_PATH)
        if not isinstance(latest, list):
            time.sleep(2 + attempt * 3)
            continue
        out, found = [], False
        for e in latest:
            if isinstance(e, dict) \
                    and str(e.get("id")) == str(job_id) and not found:
                e = {**e, **fields}
                found = True
            out.append(e)
        if not found:
            return False
        if _write_tg_page(STATUS_PATH, "Subtitle Status", out):
            return True
        time.sleep(2 + attempt * 3)
    return False


def _ticket_url(job_id, ticket_ts):
    """Source URL for a draft ticket from the jobs page."""
    if not JOBS_PATH:
        return ""
    entries = _read_tg_page(JOBS_PATH)
    for e in entries or []:
        if isinstance(e, dict) \
                and str(e.get("job_id") or "") == str(job_id) \
                and str(e.get("ts") or "") == str(ticket_ts):
            return (e.get("url") or "").strip()
    return ""


def poll_watchdog():
    if not (TELEGRAPH_TOKEN and STATUS_PATH):
        return
    try:
        status = _load_status()
        if not status:
            return
        now = time.time()
        for job_id, entry in status.items():
            action = _watchdog_action(entry, now)
            if not action:
                continue
            kind, a, ticket = action
            if kind == "preview":
                rescue = entry.get("preview_rescue") or {}
                # Mark BEFORE dispatch: a crash after dispatch
                # must not re-send every pass. preview5's own
                # delivered flag is the second lock.
                if not _status_mark(job_id, {"preview_rescue": {
                        "count": int(rescue.get("count") or 0) + 1,
                        "at": int(now)}}):
                    continue
                code = gh_dispatch("preview5.yml",
                                   {"job_id": job_id,
                                    "force_preview": ""})
                print(f"watchdog preview rescue {job_id}: "
                      f"HTTP {code}", flush=True)
            else:
                mode = a
                inputs = {"job_id": job_id,
                          "chat_id": str(OWNER_ID),
                          "message_id": "", "src_url": "",
                          "mode": mode, "ticket_ts": ticket}
                if mode == "draft":
                    inputs["src_url"] = _ticket_url(job_id, ticket)
                    if not inputs["src_url"]:
                        print(f"watchdog {job_id}: draft ticket "
                              "url not found, not redispatching",
                              flush=True)
                        continue
                if not _status_mark(job_id, {"watchdog": {
                        "ticket": ticket, "count": 1,
                        "at": int(now)}}):
                    continue
                code = gh_dispatch("process.yml", inputs)
                print(f"watchdog redispatch {job_id} {mode} "
                      f"ticket {ticket}: HTTP {code}", flush=True)
    except Exception as e:
        print("watchdog skipped:", e, flush=True)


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
            # Deterministic job id from the update: if this update
            # is redelivered (offset save lost), it maps to the
            # SAME job and the status/claim guard suppresses the
            # duplicate instead of spawning a second draft.
            job_id = f"tg{upd['update_id']}"
            status = _load_status()
            existing = (status or {}).get(job_id) if status else None
            if existing and existing.get("stage") not in (
                    "failed", "verify_failed"):
                print(f"update {upd['update_id']} already job "
                      f"{job_id} stage={existing.get('stage')}; "
                      "duplicate suppressed", flush=True)
                continue
            rep = tg("sendMessage", chat_id=chat,
                     text="လက်ခံပြီး ✓ လုပ်နေပါတယ်…",
                     reply_to_message_id=msg.get("message_id"))
            mid = (rep.get("result") or {}).get("message_id", "")
            gh_dispatch("process.yml",
                        {"src_url": url, "chat_id": str(chat),
                         "message_id": str(mid), "job_id": job_id,
                         "mode": "draft",
                         "ticket_ts": str(upd["update_id"])})
            processed += 1
        OFF_FILE.write_text(str(offset))
        poll_jobs()
        poll_exports()
        poll_watchdog()
    finally:
        print(f"processed {processed} job(s); self-chaining…",
              flush=True)
        time.sleep(50)
        gh_dispatch("watch.yml")


if __name__ == "__main__":
    main()
