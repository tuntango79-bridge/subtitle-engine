#!/usr/bin/env python3
"""Timing v3 retiming (offline-tested 2026-12-23; wired into
engine.py behind TIMING_V3=1, DEFAULT OFF — see below).

Rule (phone-approved sample, job 08884cb71b first 60s, 'ကိုက်တယ်ခုမှ'):
  isolated cue (gap from previous cue end >= 0.4s):
      start = max(ASR first-word start + 0.18,
                  causal speech-band onset - 0.05)
  continuous cue: start = ASR first-word start + 0.18 (word align only)
  sanity gate rejects a bad ASR anchor when first-word duration > 0.45s,
      next word is zero-duration, or > 1.0s of VAD silence follows the
      anchor before the next speech burst -> fall back to the band onset
      (capped, see options) and flag the cue in the rows report.
  ends: last matched word end + 0.15, minimum duration 0.9s, never
      overlapping the next cue start (0.03s guard).

Speech-band onset: 250-3800 Hz frame energy (25ms win / 10ms hop),
first frame > median(previous 1.6..0.35s) + 8dB sustained 3 frames,
searched in [anchor-0.15, anchor+1.2]. Causal: baseline uses only
audio before the anchor.

Inputs are timeline-consistent: cue starts, ASR word times and the wav
must share one timeline. If ASR ran on a wav whose timeline drifts
against the source (job 0888: full.wav 2535.57s vs source 2537.75s),
pass drift_anchors=[(t_asr, offset), ...] measured for that film;
word times are shifted by the interpolated offset. No anchors are
built in -- they are per-film measurements, not a universal constant.

Known automation gap: a severe gate hit (VAD silence > 1s AND next
word zero-duration) can mean the ASR anchor sits on a noise transient
well before the real line (0888 cue 21 'What the fuck?': ASR 47.60,
band transient 47.87, true start 49.48 from hardsub/formant witness).
Band energy alone cannot separate that transient from speech, so
severe-gate cues are flagged `severe_gate` in rows for a witness
check (hardsub OCR / formant / listen) instead of being silently
trusted. Text is never touched; missing-cue insertion is out of scope.

Engine integration (2026-12-23): engine._maybe_timing_v3() calls
retime_v3() on draft segs + Groq data['words'] + WORK/vad_16k.wav
after Scicom alignment and the VAD snap/drop gate, ONLY when
TIMING_V3=1 (default off; no workflow sets it). TIMING_V3_OFFSET
overrides the offset. WARNING: +0.18 was measured against
faster-whisper base.en first-word bias; production Groq/Scicom
bias is UNMEASURED — measure it on a real film and set
TIMING_V3_OFFSET to that value before enabling in production.
Fail-open: any error / missing module / cue-count change keeps
the current timing.
"""
import argparse
import copy
import json
import re
import wave

import numpy as np

SR = 16000


def _toks(text):
    return [t for t in (re.sub(r"[^a-z0-9']", "", x.lower())
                        for x in (text or "").split()) if t]


def load_wav_16k_mono(path):
    w = wave.open(path)
    if w.getframerate() != SR or w.getnchannels() != 1:
        raise ValueError(f"{path}: need 16kHz mono wav, got "
                         f"{w.getframerate()}Hz x{w.getnchannels()}")
    audio = np.frombuffer(w.readframes(w.getnframes()),
                          dtype=np.int16).astype(np.float32) / 32768.0
    return audio


def band_db(audio):
    """Speech-band (250-3800Hz) energy in dB, 10ms hop."""
    win, hop = 400, 160
    freqs = np.fft.rfftfreq(win, 1 / SR)
    mask = (freqs >= 250) & (freqs <= 3800)
    hann = np.hanning(win)
    out = []
    for s0 in range(0, len(audio) - win, hop * 20000):
        seg = audio[s0:s0 + hop * 20000 + win]
        if len(seg) < win:
            break
        frames = np.lib.stride_tricks.sliding_window_view(seg, win)[::hop]
        spec = np.abs(np.fft.rfft(frames * hann, axis=1)) ** 2
        out.extend((10 * np.log10(spec[:, mask].sum(axis=1) + 1e-12)).tolist())
    return np.array(out)


def band_onset(db, t):
    """First sustained +8dB rise over the causal baseline near t."""
    b0, b1 = int((t - 1.6) * 100), int((t - 0.35) * 100)
    if b1 <= 0:
        b0, b1 = 0, max(1, int(t * 100))
    base = np.median(db[max(b0, 0):max(b1, 1)])
    thr = base + 8
    for i in range(max(int((t - 0.15) * 100), 0),
                   min(int((t + 1.2) * 100), len(db) - 3)):
        if db[i] > thr and db[i + 1] > thr and db[i + 2] > thr:
            return round(i * 0.01, 2)
    return None


def vad_bursts(audio):
    """Silero VAD bursts via faster-whisper's bundled ONNX, or []."""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except ImportError:
        return []
    ts = get_speech_timestamps(
        audio, VadOptions(threshold=0.5, min_speech_duration_ms=250,
                          min_silence_duration_ms=300, speech_pad_ms=0))
    return [(x["start"] / SR, x["end"] / SR) for x in ts]


def _drift_fn(anchors):
    if not anchors:
        return lambda t: t
    pts = sorted(anchors)

    def shift(t):
        if t <= pts[0][0]:
            return t + pts[0][1]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if t <= x1:
                return t + y0 + (y1 - y0) * (t - x0) / (x1 - x0)
        return t + pts[-1][1]
    return shift


def flatten_words(asr, drift_anchors=None):
    """Accept faster-whisper segments [{words:[{w,start,end}]}],
    Groq-style [{words:[{word,start,end}]}] or a flat word list."""
    shift = _drift_fn(drift_anchors)
    raw = []
    for item in asr:
        if "words" in item:
            raw.extend(item["words"] or [])
        elif "w" in item or "word" in item:
            raw.append(item)
    words = []
    for wd in raw:
        tok = re.sub(r"[^a-z0-9']", "",
                     (wd.get("w") or wd.get("word") or "").strip().lower())
        if tok:
            words.append({"tok": tok, "start": shift(wd["start"]),
                          "end": shift(wd["end"])})
    words.sort(key=lambda x: x["start"])
    return words


def match_cues(segs, words):
    """Sequential token match: each cue's first/last ASR word.
    Search window keeps a repeated word from latching far away;
    an anchor >1.2s from the cue's current start is rejected later."""
    first = [None] * len(segs)
    last = [None] * len(segs)
    fidx = [None] * len(segs)
    wi = 0
    for ci, c in enumerate(segs):
        ct = _toks(c.get("en") or c.get("text"))
        if not ct:
            continue
        best = None
        for j in range(max(0, wi - 5), min(len(words), wi + 400)):
            if words[j]["tok"] == ct[0] and abs(words[j]["start"] - c["start"]) < 6:
                score = sum(1 for k in range(min(len(ct), 8))
                            if j + k < len(words) and words[j + k]["tok"] == ct[k])
                cand = (score, -abs(words[j]["start"] - c["start"]), j)
                if best is None or cand > best:
                    best = cand
        if best and best[0] >= 1:
            j = best[2]
            k = min(len(ct), len(words) - j)
            fidx[ci] = j
            first[ci] = words[j]
            last[ci] = words[j + k - 1]
            wi = j + max(1, k - 1)
    return first, last, fidx


def retime_v3(segs0, asr, audio, *, drift_anchors=None, bursts=None,
              offset=0.18, band_lead=0.05, isolated_gap=0.4,
              band_cap=None, gate_cap=None, min_dur=0.9,
              end_pad=0.15, vad_end_pad=0.0, mono_step=0.25,
              unmatched_offset=0.0, attach_wt=False):
    """Return (segs, rows). segs0: [{start,end,en,my}...] (text kept
    verbatim). audio: float32 16kHz mono np array on the cue timeline.
    band_cap/gate_cap: cap a band-derived start at anchor+cap (the
    whole-film 0888 run used 0.45; the approved 60s sample was
    uncapped). vad_end_pad: extend ends to VAD burst end+pad
    (whole-film run used 0.12 with min_dur 1.1; sample used 0/0.9).
    """
    if bursts is None:
        bursts = vad_bursts(audio)
    dur = len(audio) / SR
    db = band_db(audio)
    words = flatten_words(asr, drift_anchors)
    cue_first, cue_last, cue_fidx = match_cues(segs0, words)

    def vad_silence_before(t):
        if any(a <= t <= b for a, b in bursts):
            return 0
        nxt = [a for a, _b in bursts if a > t]
        return round(nxt[0] - t, 2) if nxt else None

    segs = copy.deepcopy(segs0)
    rows = []
    for i, c in enumerate(segs):
        gap = segs0[i]["start"] - (segs0[i - 1]["end"] if i else 0)
        isolated = gap >= isolated_gap
        fw = cue_first[i]
        if fw is not None and abs(fw["start"] - segs0[i]["start"]) > 1.2:
            fw = None
        if fw is None:
            # Keep, do NOT add offset: production cues already
            # carry +0.19 (Scicom/VAD); keep+offset double-shifted
            # 36.5% of tf94 cues late (measured 2026-12-25).
            start = segs0[i]["start"] + unmatched_offset
            method, bo, gate, severe = "unmatched keep", None, False, False
            fwd = nxtd = sil = first = None
        else:
            first = fw["start"]
            j = cue_fidx[i]
            fwd = round(fw["end"] - fw["start"], 2)
            nxtd = (round(words[j + 1]["end"] - words[j + 1]["start"], 2)
                    if j + 1 < len(words) else None)
            sil = vad_silence_before(first)
            gate = fwd > 0.45 or nxtd == 0 or (sil is not None and sil > 1.0)
            severe = bool(nxtd == 0 and sil is not None and sil > 1.0)
            bo = band_onset(db, first)
            if gate:
                if severe and bo is not None and abs(bo - segs0[i]["start"]) <= 1.5:
                    start = bo
                    method = "sanity-gate fallback band"
                else:
                    cand = bo if bo is not None else first + offset
                    if gate_cap is not None:
                        cand = min(cand, first + gate_cap)
                    start = max(first + offset, cand)
                    method = "sanity-gate capped band" if gate_cap else \
                        "sanity-gate band"
            elif isolated:
                band_start = (bo - band_lead) if bo is not None else 0
                if band_cap is not None:
                    band_start = min(band_start, first + band_cap)
                start = max(first + offset, band_start)
                method = "isolated max(ASR+offset,band-lead)"
            else:
                start = first + offset
                method = "continuous word+offset"
        c["start"] = round(start, 2)
        rows.append({"i": i, "en": c.get("en") or c.get("text"),
                     "orig_start": segs0[i]["start"],
                     "asr_first": round(first, 2) if first is not None else None,
                     "fwd": fwd, "next_dur": nxtd, "vad_sil": sil,
                     "gate": bool(gate), "severe_gate": bool(severe),
                     "band": bo, "start": c["start"], "method": method,
                     "isolated": isolated})
    for i in range(1, len(segs)):
        if segs[i]["start"] < segs[i - 1]["start"] + mono_step:
            segs[i]["start"] = round(segs[i - 1]["start"] + mono_step, 2)
            rows[i]["method"] += "+mono"
            rows[i]["start"] = segs[i]["start"]
    if attach_wt:
        # Exact split-part timing for _split_long_segs (Scicom _wt
        # equivalent): matched Groq word slice + offset.
        for i, c in enumerate(segs):
            j = cue_fidx[i]
            if j is None:
                continue
            k = min(len(_toks(c.get("en") or c.get("text"))),
                    len(words) - j)
            c["_wt"] = [{"word": words[j + m]["tok"],
                         "start": round(words[j + m]["start"] + offset, 3),
                         "end": round(words[j + m]["end"] + offset, 3)}
                        for m in range(k)]
    for i, c in enumerate(segs):
        nxt = segs[i + 1]["start"] if i + 1 < len(segs) else dur
        last = cue_last[i]["end"] if cue_last[i] else segs0[i]["end"]
        vend = 0
        if vad_end_pad and bursts:
            vend = max([b + vad_end_pad for a, b in bursts
                        if b > c["start"] + 0.1 and a < segs0[i]["end"] + 0.6],
                       default=0)
        c["end"] = round(min(max(last + end_pad, c["start"] + min_dur, vend),
                             nxt - 0.03), 2)
        if c["end"] <= c["start"]:
            c["end"] = round(c["start"] + 0.4, 2)
        rows[i]["end"] = c["end"]
    return segs, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--segs", required=True, help="input cues json [{start,end,en,my}]")
    ap.add_argument("--asr", required=True, help="ASR json with word timestamps")
    ap.add_argument("--wav", required=True, help="16kHz mono wav, cue timeline")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", help="per-cue diagnostic rows json")
    ap.add_argument("--drift-anchors", help='json [[t,offset],...] for ASR words')
    ap.add_argument("--band-cap", type=float)
    ap.add_argument("--gate-cap", type=float)
    ap.add_argument("--min-dur", type=float, default=0.9)
    ap.add_argument("--vad-end-pad", type=float, default=0.0)
    a = ap.parse_args()
    segs0 = json.load(open(a.segs))
    asr = json.load(open(a.asr))
    audio = load_wav_16k_mono(a.wav)
    anchors = json.loads(a.drift_anchors) if a.drift_anchors else None
    segs, rows = retime_v3(segs0, asr, audio, drift_anchors=anchors,
                           band_cap=a.band_cap, gate_cap=a.gate_cap,
                           min_dur=a.min_dur, vad_end_pad=a.vad_end_pad)
    json.dump(segs, open(a.out, "w"), ensure_ascii=False, indent=1)
    if a.rows:
        json.dump(rows, open(a.rows, "w"), ensure_ascii=False, indent=1)
    from collections import Counter
    print(len(segs), "cues;", dict(Counter(r["method"] for r in rows)))
    print("gates", sum(r["gate"] for r in rows),
          "severe", sum(r["severe_gate"] for r in rows),
          "overlaps", sum(segs[i]["start"] < segs[i - 1]["end"] - 0.001
                          for i in range(1, len(segs))))


if __name__ == "__main__":
    main()
