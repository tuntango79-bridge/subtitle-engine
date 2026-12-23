#!/usr/bin/env python3
"""preview5: cut the first 5 minutes of a job's output.mp4 and send
it to the subtitle bot, with the same retry + delivered-flag logic
as the engine's post-export preview (engine._send_preview_file).

2026-12-23 failures this fixes: cloud sendVideo answered
"Logged out" twice (bot session logged out of the cloud API by a
local-server delivery) and the workflow simply failed; a manual
rerun could also re-send a preview that had already arrived.
Now: sendVideo retries with backoff, falls back to sendDocument
(the sendfile route that worked), and the status page's
preview_delivered flag (key = output.mp4 size, shared with the
engine) suppresses duplicates unless FORCE_PREVIEW=1.

Env: BOT_TOKEN, JOB_ID, CHAT_ID, TELEGRAPH_TOKEN, STATUS_PATH,
GH_REPO (default tuntango79-bridge/subtitle-engine), FORCE_PREVIEW.
"""
import os, pathlib, subprocess, sys

os.environ.setdefault("MODE", "preview5")
JOB_ID = (os.environ.get("JOB_ID") or "").strip()
CHAT_ID = (os.environ.get("CHAT_ID") or "6404771660").strip()
os.environ["CHAT_ID"] = CHAT_ID
GH_REPO = os.environ.get("GH_REPO",
                         "tuntango79-bridge/subtitle-engine")

import requests  # noqa: E402
import engine  # noqa: E402  (claim/preview helpers; no claim taken)


def main():
    if not JOB_ID:
        print("JOB_ID required", flush=True)
        return 2
    url = (f"https://github.com/{GH_REPO}/releases/download/"
           f"job-{JOB_ID}/output.mp4")
    # Flag key = output size, same key the engine records, so a
    # preview already delivered by the export run is not re-sent.
    flag_key = ""
    try:
        r = requests.head(url, allow_redirects=True, timeout=60)
        flag_key = str(r.headers.get("Content-Length") or "")
    except Exception as e:
        print("output HEAD failed:", e, flush=True)
    if flag_key and not os.environ.get("FORCE_PREVIEW") \
            and engine._preview_already_delivered(flag_key):
        print(f"preview already delivered for job {JOB_ID} "
              f"(output size {flag_key}); skipping. "
              "FORCE_PREVIEW=1 to re-send.", flush=True)
        return 0
    clip = pathlib.Path(f"preview5-{JOB_ID}.mp4")
    thumb = pathlib.Path(f"thumb-{JOB_ID}.jpg")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-t", "300",
         "-i", url,
         "-vf", "scale=720:1280:force_original_aspect_ratio=decrease"
                ":flags=lanczos,"
                "pad=720:1280:(ow-iw)/2:(oh-ih)/2,setsar=1",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-profile:v", "high", "-level", "4.1",
         "-maxrate", "1072k", "-bufsize", "2144k",
         "-c:a", "aac", "-b:a", "128k",
         "-movflags", "+faststart", str(clip)], check=True)
    print("clip bytes:", clip.stat().st_size, flush=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", "10",
         "-i", str(clip), "-frames:v", "1",
         "-vf", "scale=180:320", "-q:v", "5", str(thumb)],
        check=True)
    try:
        _, _, dur = engine.ffprobe(clip)
    except Exception:
        dur = 300
    ok, via, mid = engine._send_preview_file(
        clip, thumb, "Preview ၅ မိနစ် ✓", dur)
    if not ok:
        print("preview send FAILED after retries", flush=True)
        return 1
    if flag_key:
        engine._mark_preview_delivered(flag_key, via, mid)
    print(f"DONE via {via}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
