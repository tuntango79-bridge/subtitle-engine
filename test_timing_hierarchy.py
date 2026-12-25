#!/usr/bin/env python3
"""Offline tests: timing_hierarchy (2026-12-25)."""
import sys
sys.path.insert(0, ".")
from timing_hierarchy import (apply_hierarchy, assign_hardsub_timing,
                              band_frame_scores, chunk_plan,
                              forced_align_cues, hardsub_intervals,
                              normalize_for_align, parse_mfa_textgrid,
                              parse_vtt, vad_witness_snap,
                              verify_source_sync)

SEGS = [{"start": 10.2, "end": 12.0, "en": "I have 25 dollars",
         "my": "ငါ့မှာ ၂၅ ဒေါ်လာ ရှိတယ်"},
        {"start": 13.0, "end": 14.5, "en": "Wait for me",
         "my": "ငါ့ကို စောင့်ဦး"},
        {"start": 20.0, "end": 21.0, "en": "Ambiguous line here",
         "my": "အဓိပ္ပါယ် နှစ်မျိုးရတဲ့ စာ"}]

# numbers normalized for aligner, names kept
assert normalize_for_align("I have 25 dollars, Ethan!") == \
    "i have twenty five dollars ethan"
assert normalize_for_align("1000") == "one thousand"

# VTT parse
vtt = parse_vtt("WEBVTT\n\n00:00:01.000 --> 00:00:02.500\nHello <b>there</b>\n\n"
                "00:01:03.250 --> 00:01:05.000\nSecond line\n")
assert vtt[0] == {"start": 1.0, "end": 2.5, "text": "Hello there"}
assert vtt[1]["start"] == 63.25

# source sync: lock small offset, shift large consistent, reject drift
cues = [{"start": 100.0 * i + 10.2, "end": 100.0 * i + 12.0,
         "text": "x"} for i in range(30)]
onsets = [100.0 * i + 10.0 for i in range(30)]
d, s = verify_source_sync(cues, onsets, 3000)
assert d == "lock", (d, s)
cues2 = [dict(c, start=c["start"] + 1.5, end=c["end"] + 1.5)
         for c in cues]
d, s = verify_source_sync(cues2, onsets, 3000)
assert d == "shift" and abs(s["shift_by"] + 1.7) < 0.01, (d, s)
cues3 = [dict(c, start=c["start"] + i * 0.05,
              end=c["end"] + i * 0.05) for i, c in enumerate(cues)]
d, s = verify_source_sync(cues3, onsets, 3000)
assert d == "reject", (d, s)

# hardsub intervals: on/off + change spike split, min dur, merge
presence = [False] * 10 + [True] * 50 + [False] * 25 + [True] * 50
diffs = [0.0] * 135
diffs[35] = 0.5          # caption change inside presence
diffs[10] = diffs[85] = 0.4
ivs = hardsub_intervals(presence, diffs, fps=25, change_thr=0.2)
assert ivs[0] == {"start": 0.4, "end": 1.4}, ivs
assert ivs[1] == {"start": 1.4, "end": 2.4}, ivs
assert ivs[2] == {"start": 3.4, "end": 5.4}, ivs

# band scores on synthetic frames
import numpy as np
blank = np.full((20, 100), 0.2)
text = blank.copy(); text[5:15, 20:80] = 0.95
p, df = band_frame_scores([blank, text, text, blank])
assert p == [False, True, True, False] and df[1] > df[2]

# hardsub assign: timing from interval, text verbatim, blur ±frame
out, st = assign_hardsub_timing(
    SEGS, [{"start": 10.0, "end": 12.1},
           {"start": 13.04, "end": 14.6},
           {"start": 19.96, "end": 21.2}],
    ocr_texts=["totally different words", "Wait for me", None])
assert out[0]["start"] == 10.0 and out[0]["_ocr_disagree"]
assert out[0]["en"] == SEGS[0]["en"] and out[0]["my"] == SEGS[0]["my"]
assert abs(out[0]["_blur_start"] - 9.96) < 0.001
assert st["coverage"] == 1.0 and st["ocr_disagreed"] == 1

# chunk plan snaps to speech gap
plan = chunk_plan(300, speech=[(0, 88), (92, 200), (205, 300)])
assert plan[0] == (0.0, 90.0) and len(plan) == 3, plan
assert chunk_plan(60) == [(0.0, 60.0)]

# MFA TextGrid parse
tg = parse_mfa_textgrid(
    'name = "words"\nintervals [1]:\nxmin = 0.1\nxmax = 0.4\n'
    'text = "hello"\nintervals [2]:\nxmin = 0.4\nxmax = 0.5\n'
    'text = ""\nintervals [3]:\nxmin = 0.5\nxmax = 0.9\n'
    'text = "world"\nname = "phones"\nxmin = 0\nxmax = 1\n'
    'text = "hh"\n')
assert [w["word"] for w in tg] == ["hello", "world"]

# forced align: first/last word, unmatched keep, text verbatim
words = [{"word": w, "start": 10.0 + i * 0.3, "end": 10.25 + i * 0.3}
         for i, w in enumerate(
             ["I", "have", "twenty", "five", "dollars"])]
words += [{"word": w, "start": 13.1 + i * 0.3, "end": 13.35 + i * 0.3}
          for i, w in enumerate(["Wait", "for", "me"])]
out, st = forced_align_cues(SEGS, words)
assert out[0]["start"] == 10.0 and abs(out[0]["end"] - 11.57) < 0.01
assert out[2]["start"] == 20.0          # unmatched kept, no shift
assert st["matched"] == 2
assert [c["my"] for c in out] == [c["my"] for c in SEGS]

# VAD snap: isolated only, single pad undo (+0.19 not +0.29)
segs = [{"start": 10.35, "end": 12.0, "en": "a", "my": "က"},
        {"start": 12.1, "end": 13.0, "en": "b", "my": "ခ"}]
out, st = vad_witness_snap(segs, speech=[(9.9, 12.0)], pad=0.1)
assert abs(out[0]["start"] - 10.19) < 0.001, out
assert out[1]["start"] == 12.1          # continuous untouched

# hierarchy order: embedded lock wins; hardsub beats forced;
# low-coverage hardsub falls through to forced; else VAD
out, rep = apply_hierarchy(SEGS, embedded_cues=cues,
                           witness_onsets=onsets, duration=3000)
assert rep["source"] == "source_srt"
out, rep = apply_hierarchy(
    SEGS, hardsub_ivs=[{"start": 10.0, "end": 12.1},
                       {"start": 13.0, "end": 14.6},
                       {"start": 20.0, "end": 21.2}],
    aligned_words=words)
assert rep["source"] == "hardsub_temporal"
out, rep = apply_hierarchy(
    SEGS, hardsub_ivs=[{"start": 10.0, "end": 12.1}],
    aligned_words=words, forced_min_coverage=0.5)
assert rep["source"] == "forced_align"
out, rep = apply_hierarchy(SEGS, speech=[(9.9, 12.0)])
assert rep["source"] == "vad_witness"
print("test_timing_hierarchy PASS")
