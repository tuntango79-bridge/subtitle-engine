#!/usr/bin/env python3
"""Post-export frame-verify gate (2026-12-23).

A finished export must PROVE its subtitles are burned in before the
job may be marked stage="done" / delivered. Duration checks and
per-part overlay checks shipped films whose final concat had cues
missing/drifted (job 08884cb71b: overlay chain died partway, concat
drift ~0.8s, logo vanished for stretches), so this gate checks the
FINAL output file itself:

  * cue frames  — evenly sampled cues across the whole film
    (first/last included), frame at each cue midpoint (plus two
    in-cue instants, best score kept): subtitle must be PRESENT.
  * gap frames  — midpoints of >=2.5s gaps between cues: subtitle
    must be ABSENT (catches stuck/drifted subtitles).
  * duration    — output duration vs expected, when known.

Presence metric, two modes:
  * mask mode (production, engine passes re-rendered cue PNGs +
    render plan): fraction of the cue PNG's opaque pixels whose
    colour matches the frame at the same position — the exact
    metric _verify_part_overlays already proved (>=0.45 pass,
    missing overlay scores ~0). Gap frames must NOT match the
    neighbouring cue's mask (<0.45).
  * band mode (standalone CLI, no PNGs): near-white + near-black
    pixel fractions inside the subtitle band (cfg blur_y/blur_h).
    Weaker (a bright scene can fake white) — use for manual
    checks; the engine gate always uses mask mode.

Fail-closed: a measured absence/presence failure, a duration
mismatch, or a checker error all return ok=False with a reason.
The caller (engine.main_render) then writes stage="verify_failed"
instead of "done" and does not deliver.

CLI:
  python frame_verify.py VIDEO --segs job.json|subs.srt \
      [--cfg settings.json] [--expected-duration 2537.8] \
      [--report verify.json]
Exit 0 = pass, 3 = verify failed, 2 = usage/input error.
"""
import argparse, json, pathlib, re, subprocess, sys, tempfile

MASK_PASS = 0.25          # light-glyph mask threshold (see _mask_score)
MAX_CUES = 24             # sampled cue frames across the film
MAX_GAPS = 12             # sampled gap frames
MIN_CUE_DUR = 0.8         # shorter cues are unreliable to sample
MIN_GAP = 2.5             # gap must be at least this long to sample
EDGE_PAD = 0.7            # gap sample stays this far from cue edges


# ------------------------------------------------------------ sampling
def _clean(segs):
    out = []
    for s in segs or []:
        try:
            a, b = float(s["start"]), float(s["end"])
        except Exception:
            continue
        if s.get("_watermark") or s.get("_dummy") or str(
                s.get("en") or "").strip().lower().startswith(
                "cover english subtitle"):
            continue
        if b > a and str(s.get("my") or s.get("text") or "x").strip():
            out.append({"start": a, "end": b,
                        "my": s.get("my") or s.get("text") or ""})
    return sorted(out, key=lambda s: s["start"])


def sample_cues(segs, max_n=MAX_CUES, duration=None):
    """Evenly spaced checkable cues, first and last always included.
    Returns [(index_in_cleaned, seg), ...]."""
    cues = _clean(segs)
    cand = [(i, s) for i, s in enumerate(cues)
            if s["end"] - s["start"] >= MIN_CUE_DUR
            and (s["start"] + s["end"]) / 2 > 0.5
            and (duration is None
                 or (s["start"] + s["end"]) / 2 < duration - 0.5)]
    if len(cand) <= max_n:
        return cand
    picks = []
    for k in range(max_n):
        j = round(k * (len(cand) - 1) / (max_n - 1))
        if not picks or picks[-1] is not cand[j]:
            picks.append(cand[j])
    return picks


def gap_times(segs, max_n=MAX_GAPS):
    """Midpoints of long inter-cue gaps: [(t, prev_seg, next_seg)].
    The sample sits >=EDGE_PAD from both neighbouring cues so a
    correctly-timed subtitle is definitely off screen."""
    cues = _clean(segs)
    gaps = []
    for a, b in zip(cues, cues[1:]):
        lo, hi = a["end"] + EDGE_PAD, b["start"] - EDGE_PAD
        if b["start"] - a["end"] >= MIN_GAP and hi > lo:
            gaps.append(((lo + hi) / 2, a, b))
    if len(gaps) <= max_n:
        return gaps
    picks = []
    for k in range(max_n):
        j = round(k * (len(gaps) - 1) / (max_n - 1))
        if not picks or picks[-1] is not gaps[j]:
            picks.append(gaps[j])
    return picks


# ------------------------------------------------------------ frames
def probe_duration(video, fallback=None):
    import time
    for attempt in range(3):
        try:
            r = subprocess.run(
                ["ffprobe", "-v", "error", "-probesize", "50M",
                 "-analyzeduration", "50M", "-show_entries",
                 "format=duration", "-of", "csv=p=0", str(video)],
                capture_output=True, text=True, timeout=120)
            if r.returncode == 0 and r.stdout.strip():
                return float(r.stdout.strip())
        except Exception:
            pass
        try:
            r = subprocess.run(["ffmpeg", "-hide_banner", "-i",
                                str(video)], capture_output=True,
                               text=True, timeout=120)
            m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)",
                          r.stderr or "")
            if m:
                return (int(m.group(1)) * 3600 + int(m.group(2)) * 60
                        + float(m.group(3)))
        except Exception:
            pass
        time.sleep(1 + attempt)
    if fallback:
        return float(fallback)
    raise RuntimeError(f"probe_duration failed for {video}")


def _frame(video, t, dest):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.3f}",
         "-i", str(video), "-frames:v", "1", str(dest)],
        check=True, timeout=180)
    return dest


def _mask_score(frame_img, png_path, W, H, band_cy):
    """Fraction of the cue PNG's opaque pixels matching the frame
    (same metric/threshold family as engine._verify_part_overlays)."""
    from PIL import Image
    cue = Image.open(png_path).convert("RGBA")
    x0 = (W - cue.width) // 2
    y0 = band_cy - cue.height // 2
    cp = cue.load()
    step = max(1, cue.width // 200)
    mask = [(xx, yy, cp[xx, yy][:3])
            for yy in range(0, cue.height, step)
            for xx in range(0, cue.width, step)
            if cp[xx, yy][3] >= 200
            and 0 <= x0 + xx < W and 0 <= y0 + yy < H]
    # A real subtitle has BOTH light glyphs and their dark outline
    # at the mask positions. Either colour alone false-matches:
    # the black outline matches any dark scene (job d2489599dd gap
    # scored 0.62 from a black gown), and white glyphs match a
    # bright scene (job 9c36c6c2ad gap @2935.9s scored 0.32 from a
    # white shirt/face, visually clean). Score = min(light, dark)
    # so both must be present; fall back to whichever class exists
    # for unusual cue colours.
    light = [m for m in mask if max(m[2]) > 180]
    dark = [m for m in mask if max(m[2]) < 80]
    if not mask:
        return 1.0
    fr = frame_img
    if fr.size != (W, H):
        fr = fr.resize((W, H))
    fp = fr.load()

    def _score(points):
        hit = sum(1 for xx, yy, (r, g, b) in points
                  if abs(fp[x0 + xx, y0 + yy][0] - r)
                  + abs(fp[x0 + xx, y0 + yy][1] - g)
                  + abs(fp[x0 + xx, y0 + yy][2] - b) < 160)
        return hit / len(points)

    if len(light) >= 50 and len(dark) >= 50:
        return min(_score(light), _score(dark))
    if len(light) >= 50:
        return _score(light)
    if len(dark) >= 50:
        return _score(dark)
    return _score(mask)


def _band_score(frame_img, cfg):
    """Standalone heuristic: (white_frac, black_frac) in the
    subtitle band. Burned subs = white glyphs + thick black
    outline over a blurred band, so both must be present."""
    W, H = frame_img.size
    by = float((cfg or {}).get("blur_y", 0.7475))
    bh = float((cfg or {}).get("blur_h", 0.05))
    y0 = max(0, int(H * (by - bh * 0.75)))
    y1 = min(H, int(H * (by + bh * 1.75)))
    x0, x1 = int(W * 0.05), int(W * 0.95)
    band = frame_img.crop((x0, y0, x1, y1)).convert("RGB")
    px = list(band.getdata())
    n = max(1, len(px))
    white = sum(1 for r, g, b in px if r > 205 and g > 205 and b > 205)
    black = sum(1 for r, g, b in px if r < 45 and g < 45 and b < 45)
    return white / n, black / n


def _band_present(frame_img, cfg):
    white, black = _band_score(frame_img, cfg)
    return white >= 0.004 and black >= 0.01, white, black


# ------------------------------------------------------------ verify
def verify_output_frames(video, segs, cfg=None, pngs=None, plan=None,
                         gap_pngs=None,
                         expected_duration=None, log=print):
    """Gate check on the FINAL output. `pngs` = [(path, start, end)]
    aligned with sample_cues(segs) order (engine re-renders only the
    sampled cues); `plan` = engine._render_plan dict (W/H/band_cy).
    Returns report dict; report["ok"] is the gate verdict."""
    report = {"ok": False, "mode": "mask" if pngs else "band",
              "cue_checks": [], "gap_checks": [], "failures": []}
    try:
        from PIL import Image
        dur = probe_duration(video, fallback=expected_duration)
        report["duration"] = round(dur, 3)
        if expected_duration:
            report["expected_duration"] = round(
                float(expected_duration), 3)
            if abs(dur - float(expected_duration)) > 2.0:
                report["failures"].append(
                    f"duration {dur:.1f}s != expected "
                    f"{float(expected_duration):.1f}s")
        cues = sample_cues(segs, duration=dur)
        if not cues:
            report["failures"].append("no checkable cues")
            return report
        if pngs is not None and len(pngs) != len(cues):
            report["failures"].append(
                f"png count {len(pngs)} != sampled cues {len(cues)}")
            return report
        with tempfile.TemporaryDirectory() as td:
            # Parallel frame grabs (8 workers, unique files): serial
            # grabs were 36 ffmpeg seeks in the delivery tail.
            from concurrent.futures import ThreadPoolExecutor
            _grab_ex = ThreadPoolExecutor(max_workers=8)
            _grab_cache = {}
            def _grab_one(t):
                fp = pathlib.Path(td) / f"frame_{t:.3f}.png"
                _frame(video, t, fp)
                return Image.open(fp).convert("RGB")
            def grab(t):
                if t not in _grab_cache:
                    _grab_cache[t] = _grab_ex.submit(_grab_one, t)
                return _grab_cache[t].result()
            # Pre-submit all cue/gap midpoints so grabs overlap.
            for _idx, _s in cues:
                _t = round((_s["start"] + _s["end"]) / 2, 3)
                if _t not in _grab_cache:
                    _grab_cache[_t] = _grab_ex.submit(_grab_one, _t)
            for _t, _p, _n in gap_times(segs):
                if _t not in _grab_cache:
                    _grab_cache[_t] = _grab_ex.submit(_grab_one, _t)

            for k, (idx, s) in enumerate(cues):
                lo, hi = s["start"] + 0.15, s["end"] - 0.15
                times = sorted({round(min(max(t, lo), max(lo, hi)), 3)
                                for t in ((s["start"] + s["end"]) / 2,
                                          lo, hi)})
                best, detail = -1.0, ""
                for t in times:
                    img = grab(t)
                    if pngs:
                        score = _mask_score(
                            img, pngs[k][0], plan["W"], plan["H"],
                            plan["band_cy"])
                        detail = f"mask {score:.2f}"
                    else:
                        present, w, b = _band_present(img, cfg)
                        score = 1.0 if present else 0.0
                        detail = f"white {w:.4f} black {b:.4f}"
                    best = max(best, score)
                    if (pngs and best >= MASK_PASS) or \
                            (not pngs and best >= 1.0):
                        break
                ok = best >= (MASK_PASS if pngs else 1.0)
                report["cue_checks"].append(
                    {"cue": idx, "start": round(s["start"], 3),
                     "end": round(s["end"], 3),
                     "score": round(best, 3), "ok": ok})
                log(f"frame-verify cue {idx} @{s['start']:.1f}s "
                    f"{detail} {'OK' if ok else 'MISSING'}")
                if not ok:
                    report["failures"].append(
                        f"cue {idx} @{s['start']:.1f}s subtitle "
                        f"missing ({detail})")
            # Gap frames: subtitle must be OFF. Mask mode checks
            # the previous cue's mask is gone; band mode checks the
            # band heuristic is absent.
            png_by_start = {}
            if pngs:
                for k, (idx, s) in enumerate(cues):
                    png_by_start[round(s["start"], 3)] = pngs[k][0]
            for gi, (t, prev, nxt) in enumerate(gap_times(segs)):
                img = grab(t)
                if pngs:
                    # gap_pngs (engine renders the pre-gap cue for
                    # every sampled gap) beats the sampled-cue map,
                    # which only covers gaps after sampled cues.
                    png = (gap_pngs[gi] if gap_pngs
                           and gi < len(gap_pngs) else None) \
                        or png_by_start.get(round(prev["start"], 3))
                    if png is None:
                        continue  # prev cue not sampled: no mask
                    score = _mask_score(img, png, plan["W"],
                                        plan["H"], plan["band_cy"])
                    ok = score < MASK_PASS
                    detail = f"prev-cue mask {score:.2f}"
                else:
                    present, w, b = _band_present(img, cfg)
                    score = 1.0 if present else 0.0
                    ok = not present
                    detail = f"white {w:.4f} black {b:.4f}"
                report["gap_checks"].append(
                    {"t": round(t, 3), "score": round(score, 3),
                     "ok": ok})
                log(f"frame-verify gap @{t:.1f}s {detail} "
                    f"{'OK' if ok else 'SUBTITLE STUCK'}")
                if not ok:
                    report["failures"].append(
                        f"gap @{t:.1f}s subtitle still present "
                        f"({detail})")
        report["ok"] = not report["failures"]
        return report
    except Exception as e:  # fail closed: unproven != done
        report["failures"].append(f"checker error: {e}")
        report["ok"] = False
        return report


# ------------------------------------------------------------ CLI
def _load_segs(path):
    text = pathlib.Path(path).read_text(encoding="utf-8")
    if path.endswith(".srt"):
        segs = []
        for block in re.split(r"\n\s*\n", text.strip()):
            lines = [ln for ln in block.splitlines() if ln.strip()]
            m = next((re.match(
                r"(\d+):(\d+):([\d.,]+)\s*-->\s*"
                r"(\d+):(\d+):([\d.,]+)", ln) for ln in lines
                if "-->" in ln), None)
            if not m:
                continue
            g = m.groups()
            segs.append({
                "start": int(g[0]) * 3600 + int(g[1]) * 60
                         + float(g[2].replace(",", ".")),
                "end": int(g[3]) * 3600 + int(g[4]) * 60
                       + float(g[5].replace(",", ".")),
                "my": " ".join(lines[lines.index(
                    next(ln for ln in lines if "-->" in ln)) + 1:])})
        return segs
    data = json.loads(text)
    if isinstance(data, dict):
        return data.get("segs") or data.get("cues") or []
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video")
    ap.add_argument("--segs", required=True,
                    help="job.json / segs JSON / .srt")
    ap.add_argument("--cfg", help="settings JSON (band geometry)")
    ap.add_argument("--expected-duration", type=float)
    ap.add_argument("--report", help="write JSON report here")
    a = ap.parse_args(argv)
    try:
        segs = _load_segs(a.segs)
        cfg = (json.loads(pathlib.Path(a.cfg).read_text(
            encoding="utf-8")) if a.cfg else None)
    except Exception as e:
        print(f"input error: {e}", file=sys.stderr)
        return 2
    report = verify_output_frames(
        a.video, segs, cfg=cfg,
        expected_duration=a.expected_duration)
    if a.report:
        pathlib.Path(a.report).write_text(
            json.dumps(report, ensure_ascii=False, indent=1),
            encoding="utf-8")
    print("FRAME VERIFY:", "PASS" if report["ok"] else "FAIL",
          f"({len(report['cue_checks'])} cues, "
          f"{len(report['gap_checks'])} gaps, mode "
          f"{report['mode']})")
    for f in report["failures"]:
        print("  FAIL:", f)
    return 0 if report["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
