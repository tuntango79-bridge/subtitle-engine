#!/usr/bin/env python3
"""5-minute VIDEO-context translation test (one Gemini request).

Takes an existing job's preview chunk (300 s each) + its draft cues,
sends clip + numbered English cues in ONE generateContent request on
the approved model family, and writes a comparison file:
EN | old MY (draft) | new MY (video-context).

Env: JOB_ID (default e65f1f8ea4), GH_REPO, GH_TOKEN or GITHUB_TOKEN,
GEMINI_API_KEY[_2,_3], WIN_START (default 300), WIN_LEN (default 300).
Output: video-test-compare.txt (printed to log + uploaded to the job
release) and video-test-summary.json.
"""
import base64
import json
import os
import pathlib
import subprocess
import sys
import time

import requests

import engine  # SYSTEM6, _gemini_call, _parse_numbered, UA, GBASE

JOB_ID = os.environ.get("JOB_ID", "e65f1f8ea4")
GH_REPO = os.environ.get("GH_REPO", "tuntango79-bridge/subtitle-engine")
GH_TOKEN = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN", "")
WIN_START = float(os.environ.get("WIN_START", "300"))
WIN_LEN = float(os.environ.get("WIN_LEN", "300"))
PREVIEW_CHUNK_S = 300

EXTRA_RULES = """

=== VIDEO CONTEXT RULES (this request includes the video clip) ===
WATCH the clip before translating. The numbered lines are the English
dialogue in this exact clip, in order. Use faces, who is speaking to
whom, emotion and the situation to choose meaning, slang and pronouns.
Pronoun rules by speaker -> listener:
- Girl/Woman speaking to a Boy/Man: use နင် or ရှင် (နင် when close,
  teasing or angry; ရှင် when softer/polite). NEVER မင်း.
- Boy/Man speaking to a Girl/Woman: use မင်း. NEVER ရှင်.
- Boy speaking to an older Man: use ခင်ဗျား (respectful). Boy to a
  same-age/younger male friend: မင်း.
- If the speaker or listener is unclear, drop the pronoun entirely.
Song lyrics, background singing, or lines where nobody is actually
speaking (music, moaning, breathing, noise): return exactly "—" for
that number instead of a translation.
Return EVERY number exactly once, same order, format 'N. text' (or
'N. —'). Nothing else."""


def release_url(name):
    return (f"https://github.com/{GH_REPO}/releases/download/"
            f"job-{JOB_ID}/{name}")


def fetch_cues():
    """Draft cues from release job.json; JobFix fallback."""
    try:
        r = requests.get(release_url("job.json"),
                         headers={"User-Agent": engine.UA}, timeout=120)
        r.raise_for_status()
        d = r.json()
        segs = d.get("segs") or d.get("cues") or []
        if segs:
            print(f"cues from job.json: {len(segs)}", flush=True)
            return segs
    except Exception as e:
        print("job.json fetch failed:", e, flush=True)
    segs = engine.load_jobfix_segs(JOB_ID)
    print(f"cues from JobFix: {len(segs)}", flush=True)
    return segs


def make_clip():
    """Download the preview chunk covering the window, trim + shrink."""
    chunk = int(WIN_START // PREVIEW_CHUNK_S)
    offset = WIN_START - chunk * PREVIEW_CHUNK_S
    src = pathlib.Path(f"preview_{chunk}.mp4")
    if not src.exists():
        print(f"downloading {src} ...", flush=True)
        with requests.get(release_url(src.name), stream=True,
                          headers={"User-Agent": engine.UA},
                          timeout=600) as r:
            r.raise_for_status()
            with open(src, "wb") as f:
                for part in r.iter_content(1 << 20):
                    f.write(part)
    clip = pathlib.Path("clip.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-ss", str(offset), "-i", str(src), "-t", str(WIN_LEN),
           "-vf", "scale=480:-2", "-r", "12",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "30",
           "-c:a", "aac", "-b:a", "64k", "-ac", "1",
           "-movflags", "+faststart", str(clip)]
    subprocess.run(cmd, check=True)
    print(f"clip: {clip.stat().st_size/1e6:.1f} MB", flush=True)
    return clip


def upload_asset(path):
    """Upload/replace a release asset on job-<JOB_ID> via GH API."""
    if not GH_TOKEN:
        print("no GH token; skipping asset upload", flush=True)
        return None
    hdr = {"Authorization": f"Bearer {GH_TOKEN}",
           "Accept": "application/vnd.github+json",
           "User-Agent": engine.UA}
    r = requests.get(
        f"https://api.github.com/repos/{GH_REPO}/releases/tags/job-{JOB_ID}",
        headers=hdr, timeout=60)
    r.raise_for_status()
    rel = r.json()
    for a in rel.get("assets", []):
        if a["name"] == path.name:
            requests.delete(a["url"], headers=hdr, timeout=60)
    up = rel["upload_url"].split("{")[0] + f"?name={path.name}"
    r = requests.post(up, headers={**hdr,
                                   "Content-Type": "text/plain; charset=utf-8"},
                      data=path.read_bytes(), timeout=300)
    r.raise_for_status()
    url = r.json().get("browser_download_url")
    print("uploaded:", url, flush=True)
    return url


def main():
    segs = fetch_cues()
    win = [s for s in segs
           if WIN_START <= float(s.get("start", 0)) < WIN_START + WIN_LEN]
    win.sort(key=lambda s: float(s["start"]))
    if not win:
        print("no cues in window", flush=True)
        sys.exit(1)
    print(f"window {WIN_START:.0f}-{WIN_START+WIN_LEN:.0f}s: "
          f"{len(win)} cues", flush=True)

    clip = make_clip()
    b64 = base64.b64encode(clip.read_bytes()).decode()
    lines = "\n".join(
        f"{i+1}. [{float(s['start'])-WIN_START:.0f}s] {s.get('en','')}"
        for i, s in enumerate(win))
    user = ("Watch the clip, then translate each numbered line. "
            "Output ONLY the numbered Burmese lines, same numbers, "
            "nothing else.\n\n" + lines)
    system_text = engine.SYSTEM6 + EXTRA_RULES

    def body(with_meta):
        part = {"inlineData": {"mimeType": "video/mp4", "data": b64}}
        if with_meta:
            part["videoMetadata"] = {"fps": 0.5}
        return {"system_instruction": {"parts": [{"text": system_text}]},
                "contents": [{"parts": [part, {"text": user}]}],
                "generationConfig": {"temperature": 0.3,
                                     "maxOutputTokens": 64000}}

    model = engine._GEMINI_MODELS[0]
    t0 = time.time()
    refusal = None
    try:
        d = engine._gemini_call(model, body(True))
    except Exception as e:
        print("call with videoMetadata failed, retrying plain:", e,
              flush=True)
        d = engine._gemini_call(model, body(False))
    latency = time.time() - t0

    fb = d.get("promptFeedback") or {}
    if fb.get("blockReason"):
        refusal = f"promptFeedback:{fb['blockReason']}"
    cands = d.get("candidates") or []
    text = ""
    if cands:
        finish = cands[0].get("finishReason")
        if finish and finish not in ("STOP", "MAX_TOKENS"):
            refusal = f"finishReason:{finish}"
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts)
    got = engine._parse_numbered(text)
    usage = d.get("usageMetadata") or {}

    rows, empty = [], 0
    for i, s in enumerate(win):
        new = got.get(i + 1, "")
        if new.strip() in ("—", "-", "–"):
            empty += 1
            new = "— (song/no dialogue)"
        rows.append(
            f"{i+1}. [{float(s['start']):.0f}s]\n"
            f"EN:  {s.get('en','')}\n"
            f"OLD: {s.get('my','')}\n"
            f"NEW: {new or '(missing)'}\n")
    summary = {
        "job_id": JOB_ID, "window": [WIN_START, WIN_START + WIN_LEN],
        "model": model, "refusal": refusal,
        "latency_s": round(latency, 1),
        "cues_sent": len(win), "cues_returned": len(got),
        "empty_song_lines": empty,
        "usage": usage,
    }
    out = pathlib.Path("video-test-compare.txt")
    out.write_text(
        f"VIDEO-CONTEXT TRANSLATION TEST  job={JOB_ID}  "
        f"window={WIN_START:.0f}-{WIN_START+WIN_LEN:.0f}s  model={model}\n"
        f"refusal={refusal}  latency={latency:.0f}s  "
        f"cues sent={len(win)} returned={len(got)} "
        f"empty(song)={empty}\n"
        f"usage={json.dumps(usage)}\n\n" + "\n".join(rows),
        encoding="utf-8")
    pathlib.Path("video-test-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print("=" * 60, flush=True)
    print(out.read_text(encoding="utf-8"), flush=True)
    upload_asset(out)
    upload_asset(pathlib.Path("video-test-summary.json"))


if __name__ == "__main__":
    main()
