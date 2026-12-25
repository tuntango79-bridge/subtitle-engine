#!/usr/bin/env python3
"""Best timing hierarchy (2026-12-25, timing_all_angles/REPORT.md).

Order: source SRT/VTT (sync-verified, locked) > English hardsub
temporal intervals > per-chunk forced alignment (MFA wide-beam if
the `mfa` binary exists, else MMS-FA/WhisperX/ASR aligned words
supplied by caller) > VAD witness snap (isolated cues only).

Invariants, every path:
- cue count and en/my text are NEVER changed (meaning is never
  forced/guessed here; translation owns meaning, timing owns times)
- unmatched cues keep their current timing (no offset double-shift)
- starts monotonic, ends never overlap the next cue
- a path is only chosen when its measured coverage passes; else
  fall through to the next witness instead of shipping a guess
"""
import copy
import re
import statistics

# ---------------------------------------------------------------- text
_NUM_WORDS = ("zero one two three four five six seven eight nine ten "
              "eleven twelve thirteen fourteen fifteen sixteen "
              "seventeen eighteen nineteen").split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()


def _num_to_words(n):
    n = int(n)
    if n < 20:
        return _NUM_WORDS[n]
    if n < 100:
        return _TENS[n // 10 - 2] + (" " + _NUM_WORDS[n % 10]
                                     if n % 10 else "")
    if n < 1000:
        return (_NUM_WORDS[n // 100] + " hundred" +
                (" " + _num_to_words(n % 100) if n % 100 else ""))
    if n < 10000:
        return (_num_to_words(n // 1000) + " thousand" +
                (" " + _num_to_words(n % 1000) if n % 1000 else ""))
    return " ".join(_NUM_WORDS[int(d)] for d in str(n))


def normalize_for_align(text):
    """Transcript form forced aligners can pronounce: digits ->
    words (MFA/MMS drop digits otherwise), punctuation stripped,
    names kept as-is (G2P/OOV handling is the aligner's job)."""
    t = re.sub(r"\d[\d,]*", lambda m: _num_to_words(
        m.group(0).replace(",", "")), text or "")
    t = re.sub(r"[^A-Za-z' ]", " ", t)
    return " ".join(t.split()).lower()


def _toks(text):
    return [t for t in (re.sub(r"[^a-z0-9']", "", x.lower())
                        for x in normalize_for_align(text).split()) if t]


def _assert_text_kept(before, after):
    if len(before) != len(after):
        raise ValueError(f"cue count {len(before)}->{len(after)}")
    for a, b in zip(before, after):
        if a.get("en") != b.get("en") or a.get("my") != b.get("my"):
            raise ValueError("text changed by timing path")


def _finish(segs, duration=None):
    """Monotonic starts, readable floor, no overlap into next cue."""
    for i in range(1, len(segs)):
        if segs[i]["start"] < segs[i - 1]["start"] + 0.05:
            segs[i]["start"] = round(segs[i - 1]["start"] + 0.05, 3)
    for i, c in enumerate(segs):
        nxt = segs[i + 1]["start"] if i + 1 < len(segs) else (
            duration or c["end"] + 1.0)
        c["end"] = round(min(max(c["end"], c["start"] + 0.4),
                             max(c["start"] + 0.4, nxt - 0.03)), 3)
        c["start"] = round(float(c["start"]), 3)
    return segs


# ------------------------------------------------------- 1. source SRT
def parse_vtt(text):
    cues = []
    pat = re.compile(
        r"(?:(\d+):)?(\d\d):(\d\d)[.,](\d{1,3})\s*-->\s*"
        r"(?:(\d+):)?(\d\d):(\d\d)[.,](\d{1,3})[^\n]*\n"
        r"(.*?)(?=\n\s*\n|\Z)", re.S)
    for m in pat.finditer(text or ""):
        g = m.groups()
        t0 = (int(g[0] or 0) * 3600 + int(g[1]) * 60 + int(g[2])
              + int(g[3].ljust(3, "0")) / 1000)
        t1 = (int(g[4] or 0) * 3600 + int(g[5]) * 60 + int(g[6])
              + int(g[7].ljust(3, "0")) / 1000)
        body = " ".join(re.sub(r"<[^>]+>", "", g[8]).split())
        if body and t1 > t0:
            cues.append({"start": round(t0, 3), "end": round(t1, 3),
                         "text": body})
    return sorted(cues, key=lambda c: c["start"])


def verify_source_sync(cues, witness_onsets, duration=None):
    """Verify embedded/external cue timing against speech onsets
    (raw, unpadded). Returns (decision, stats): decision is
    'lock' (use as-is), 'shift' (consistent large offset, apply
    -median), or 'reject' (drift / no agreement -> ASR path).
    Editorial SRT may lead speech slightly and VAD onsets lag soft
    onsets, so small medians are locked, never 'corrected'."""
    stats = {"n_cues": len(cues or []), "n_witness": 0}
    if not cues or not witness_onsets:
        return "lock", {**stats, "reason": "no witness; lock source"}
    onsets = sorted(float(x) for x in witness_onsets)
    deltas = []          # (cue_start, cue_start - nearest onset)
    j = 0
    for c in cues:
        while j + 1 < len(onsets) and abs(onsets[j + 1] - c["start"]) \
                <= abs(onsets[j] - c["start"]):
            j += 1
        d = c["start"] - onsets[j]
        if abs(d) <= 2.5:
            deltas.append((c["start"], d))
    stats["n_witness"] = len(deltas)
    if len(deltas) < max(10, 0.3 * len(cues)):
        return "reject", {**stats, "reason": "witness agreement low"}
    ds = [d for _t, d in deltas]
    med = statistics.median(ds)
    q = statistics.quantiles(ds, n=4) if len(ds) >= 4 else [med, med, med]
    # drift: median delta in first vs last third of the film
    span = duration or max(t for t, _d in deltas) or 1.0
    thirds = [[d for t, d in deltas if lo <= t < hi]
              for lo, hi in ((0, span / 3), (span / 3, 2 * span / 3),
                             (2 * span / 3, span + 1))]
    tmed = [statistics.median(x) if x else None for x in thirds]
    drift = (tmed[2] - tmed[0]) if tmed[0] is not None and \
        tmed[2] is not None else 0.0
    within = sum(1 for d in ds if abs(d - med) <= 0.35) / len(ds)
    stats.update({"median_delta": round(med, 3),
                  "iqr": round(q[2] - q[0], 3),
                  "third_medians": [None if x is None else round(x, 3)
                                    for x in tmed],
                  "drift_s": round(drift, 3),
                  "within_0_35_of_median": round(within, 3)})
    if abs(drift) > 0.6:
        return "reject", {**stats, "reason": "timing drift (wrong cut?)"}
    if within < 0.5:
        return "reject", {**stats, "reason": "no consistent offset"}
    if abs(med) > 0.6 and (q[2] - q[0]) <= 0.5:
        return "shift", {**stats, "shift_by": round(-med, 3),
                         "reason": "consistent large offset"}
    return "lock", {**stats, "reason": "sync verified"}


def shift_cues(cues, by):
    out = []
    for c in cues:
        c = dict(c)
        c["start"] = round(max(0.0, c["start"] + by), 3)
        c["end"] = round(max(c["start"] + 0.05, c["end"] + by), 3)
        out.append(c)
    return out


# ------------------------------------------------- 2. hardsub temporal
def hardsub_intervals(presence, diffs, fps, min_dur=0.35,
                      merge_gap=0.12, change_thr=None):
    """Caption on/off intervals from per-frame band analysis.
    presence[i]: text-like pixels present in subtitle band.
    diffs[i]: band frame-diff score vs previous frame; a spike
    while presence stays on = caption changed with no gap, split.
    Frame-accurate to 1/fps. Returns [{start,end}]."""
    if not presence or fps <= 0:
        return []
    if change_thr is None and diffs:
        s = sorted(diffs)
        change_thr = max(0.08, s[int(0.98 * (len(s) - 1))] * 0.6)
    ivs, start = [], None
    for i, on in enumerate(presence):
        if on and start is None:
            start = i
        elif on and start is not None and i > start and diffs \
                and i < len(diffs) and diffs[i] >= change_thr:
            ivs.append((start / fps, i / fps))
            start = i
        elif not on and start is not None:
            ivs.append((start / fps, i / fps))
            start = None
    if start is not None:
        ivs.append((start / fps, len(presence) / fps))
    merged = []
    for a, b in ivs:
        if merged and 0.001 < a - merged[-1][1] < merge_gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [{"start": round(a, 3), "end": round(b, 3)}
            for a, b in merged if b - a >= min_dur]


def band_frame_scores(frames):
    """frames: iterable of 2-D grayscale arrays (subtitle band crop,
    small). Returns (presence, diffs): presence = fraction of
    high-contrast text-like pixels above a floor; diff = mean
    absolute frame difference normalised to 0..1. Pure numpy."""
    import numpy as np
    presence, diffs, prev = [], [], None
    for f in frames:
        a = np.asarray(f, dtype=np.float32)
        if a.max() > 1.5:
            a = a / 255.0
        # text = bright glyphs on darker scene or dark outline:
        # use local contrast proxy = pixels far from band median
        med = np.median(a)
        frac = float(np.mean(np.abs(a - med) > 0.35))
        presence.append(0.004 <= frac <= 0.45)
        diffs.append(0.0 if prev is None else
                     float(np.mean(np.abs(a - prev))))
        prev = a
    return presence, diffs


def assign_hardsub_timing(segs, intervals, ocr_texts=None, fps=25,
                          max_dist=1.5):
    """Cue timing = matched English hardsub interval. Text kept
    verbatim; OCR disagreement only flags (ASR text wins, hardsub
    timing wins). Blur window stored ±1 frame around the English
    interval. Returns (segs, stats)."""
    out = copy.deepcopy(segs)
    used, matched, disagreed = set(), 0, 0
    for i, c in enumerate(out):
        best, best_score = None, None
        for k, iv in enumerate(intervals):
            if k in used:
                continue
            overlap = max(0.0, min(c["end"], iv["end"])
                          - max(c["start"], iv["start"]))
            dist = abs(iv["start"] - c["start"])
            if overlap <= 0 and dist > max_dist:
                continue
            score = (overlap, -dist)
            if best_score is None or score > best_score:
                best, best_score = k, score
        if best is None:
            continue
        used.add(best)
        iv = intervals[best]
        c["start"], c["end"] = iv["start"], iv["end"]
        c["_blur_start"] = round(max(0.0, iv["start"] - 1.0 / fps), 3)
        c["_blur_end"] = round(iv["end"] + 1.0 / fps, 3)
        matched += 1
        if ocr_texts and best < len(ocr_texts) and ocr_texts[best]:
            a, b = set(_toks(c.get("en"))), set(_toks(ocr_texts[best]))
            if a and b and len(a & b) / max(1, len(a)) < 0.3:
                disagreed += 1
                c["_ocr_disagree"] = True
    out = _finish(out)
    _assert_text_kept(segs, out)
    return out, {"matched": matched, "n": len(out),
                 "coverage": round(matched / max(1, len(out)), 3),
                 "ocr_disagreed": disagreed,
                 "intervals": len(intervals)}


# ------------------------------------------- 3. forced alignment path
def chunk_plan(duration, speech=(), chunk_s=90.0, search_s=10.0):
    """90s chunks, boundaries snapped to the middle of a speech
    gap near each multiple (never cut through speech if a gap is
    nearby). Forced alignment runs per chunk: whole-film align
    has a catastrophic drift tail (MFA/WhisperX evidence)."""
    if duration <= chunk_s:
        return [(0.0, float(duration))]
    gaps = []
    iv = sorted(speech or [])
    for (_a, b), (c, _d) in zip(iv, iv[1:]):
        if c > b:
            gaps.append((b, c))
    bounds, t = [0.0], chunk_s
    while t < duration - chunk_s / 2:
        near = [((a + b) / 2, b - a) for a, b in gaps
                if abs((a + b) / 2 - t) <= search_s]
        bounds.append(max(near)[0] if near else t)
        t += chunk_s
    bounds.append(float(duration))
    return [(round(a, 3), round(b, 3))
            for a, b in zip(bounds, bounds[1:])]


def parse_mfa_textgrid(text):
    """MFA TextGrid -> flat aligned words [{word,start,end}]
    (words tier; empty intervals dropped)."""
    words, in_words = [], False
    cur = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if 'name = "words"' in line:
            in_words = True
            continue
        if in_words and line.startswith("name ="):
            break
        if not in_words:
            continue
        m = re.match(r"(xmin|xmax) = ([\d.]+)", line)
        if m:
            cur[m.group(1)] = float(m.group(2))
        m = re.match(r'text = "(.*)"', line)
        if m and "xmin" in cur and "xmax" in cur:
            if m.group(1).strip():
                words.append({"word": m.group(1).strip(),
                              "start": cur["xmin"], "end": cur["xmax"]})
            cur = {}
    return words


def mfa_align_chunk(wav_path, transcript, workdir, dictionary="english_us_mfa",
                    acoustic="english_us_mfa"):
    """One MFA wide-beam chunk align. Raises if mfa is absent —
    caller falls back to supplied aligned words. Returns words."""
    import pathlib
    import shutil
    import subprocess
    if not shutil.which("mfa"):
        raise RuntimeError("mfa binary not available")
    workdir = pathlib.Path(workdir)
    corpus = workdir / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    shutil.copy(wav_path, corpus / "chunk.wav")
    (corpus / "chunk.lab").write_text(
        normalize_for_align(transcript), encoding="utf-8")
    out = workdir / "aligned"
    subprocess.run(
        ["mfa", "align", "--beam", "100", "--retry_beam", "400",
         "--single_speaker", str(corpus), dictionary, acoustic,
         str(out)], check=True, capture_output=True, text=True,
        timeout=600)
    tg = next(out.rglob("*.TextGrid"))
    return parse_mfa_textgrid(tg.read_text(encoding="utf-8"))


def _flatten_words(words):
    flat = []
    for item in words or []:
        if isinstance(item, (list, tuple)):
            flat.extend(_flatten_words(item))
        elif isinstance(item, dict) and "words" in item:
            flat.extend(_flatten_words(item["words"] or []))
        elif isinstance(item, dict):
            tok = _toks(item.get("word") or item.get("w") or "")
            if tok:
                flat.append({"tok": tok[0],
                             "start": float(item["start"]),
                             "end": float(item["end"])})
    return sorted(flat, key=lambda x: x["start"])


def forced_align_cues(segs, aligned_words, end_pad=0.12,
                      max_anchor_dist=2.5):
    """Cue start = first aligned word, end = last word + pad.
    Sequential token match (repeated words cannot latch far
    away); unmatched cues keep current timing. Text verbatim."""
    words = _flatten_words(aligned_words)
    out = copy.deepcopy(segs)
    matched, wi = 0, 0
    for c in out:
        ct = _toks(c.get("en") or c.get("text"))
        if not ct or not words:
            continue
        best = None
        for j in range(max(0, wi - 5), min(len(words), wi + 400)):
            if words[j]["tok"] != ct[0]:
                continue
            if abs(words[j]["start"] - c["start"]) > max_anchor_dist + 3.5:
                continue
            score = sum(1 for k in range(min(len(ct), 8))
                        if j + k < len(words)
                        and words[j + k]["tok"] == ct[k])
            cand = (score, -abs(words[j]["start"] - c["start"]), j)
            if best is None or cand > best:
                best = cand
        if not best or best[0] < 1:
            continue
        j = best[2]
        if abs(words[j]["start"] - c["start"]) > max_anchor_dist:
            continue
        k = min(len(ct), len(words) - j)
        c["start"] = round(words[j]["start"], 3)
        c["end"] = round(words[j + k - 1]["end"] + end_pad, 3)
        wi = j + max(1, k - 1)
        matched += 1
    out = _finish(out)
    _assert_text_kept(segs, out)
    return out, {"matched": matched, "n": len(out),
                 "coverage": round(matched / max(1, len(out)), 3),
                 "words": len(words)}


# ---------------------------------------------------- 4. VAD witness
def vad_witness_snap(segs, speech, pad=0.1, offset=0.19, window=0.3,
                     isolated_gap=0.4):
    """Snap ISOLATED cue starts to raw speech onset + offset.
    Single pad undo (speech intervals carry `pad`); never the
    +0.19/+0.29 double-count. Continuous cues untouched."""
    out = copy.deepcopy(segs)
    onsets = sorted(a + pad for a, _b in (speech or []))
    snapped = 0
    for i, c in enumerate(out):
        gap = c["start"] - (out[i - 1]["end"] if i else 0.0)
        if gap < isolated_gap or not onsets:
            continue
        best = min(onsets, key=lambda o: abs(o + offset - c["start"]))
        target = best + offset
        lo = (out[i - 1]["end"] + 0.05) if i else 0.0
        if 0.05 < abs(target - c["start"]) <= window \
                and lo <= target <= c["end"] - 0.2:
            c["start"] = round(target, 3)
            snapped += 1
    out = _finish(out)
    _assert_text_kept(segs, out)
    return out, {"snapped": snapped, "n": len(out)}


# ------------------------------------------------------------ hierarchy
def apply_hierarchy(segs, embedded_cues=None, witness_onsets=None,
                    hardsub_ivs=None, ocr_texts=None,
                    aligned_words=None, speech=None, duration=None,
                    hardsub_min_coverage=0.7,
                    forced_min_coverage=0.9):
    """Choose the strongest available timing source.
    Returns (segs, report). Embedded cues are for the caller to
    translate (count may differ); here they only win when segs
    already carry their timing/text, else report says so."""
    report = {"source": "vad_witness", "steps": []}
    if embedded_cues:
        decision, stats = verify_source_sync(
            embedded_cues, witness_onsets or [], duration)
        report["steps"].append({"embedded": decision, **stats})
        if decision in ("lock", "shift"):
            report["source"] = "source_srt"
            report["embedded_decision"] = decision
            if decision == "shift":
                report["embedded_cues"] = shift_cues(
                    embedded_cues, stats["shift_by"])
            return copy.deepcopy(segs), report
    if hardsub_ivs:
        cand, stats = assign_hardsub_timing(segs, hardsub_ivs,
                                            ocr_texts)
        report["steps"].append({"hardsub": stats})
        if stats["coverage"] >= hardsub_min_coverage:
            report["source"] = "hardsub_temporal"
            return cand, report
    if aligned_words:
        cand, stats = forced_align_cues(segs, aligned_words)
        report["steps"].append({"forced_align": stats})
        if stats["coverage"] >= forced_min_coverage:
            # VAD witness only for isolated starts after alignment
            if speech:
                cand, vs = vad_witness_snap(cand, speech)
                report["steps"].append({"vad_witness": vs})
            report["source"] = "forced_align"
            return cand, report
    if speech:
        cand, vs = vad_witness_snap(segs, speech)
        report["steps"].append({"vad_witness": vs})
        return cand, report
    report["source"] = "unchanged"
    return copy.deepcopy(segs), report
