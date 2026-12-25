#!/usr/bin/env python3
"""Timing v3 shadow/replace + snap unification tests (offline)."""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from timing_v3 import retime_v3
from best_method import vad_snap_wide
from quality_gate import timing_sample

SR = 16000
audio = np.zeros(SR * 30, dtype=np.float32)
# speech bursts of noise at 5s and 15s
rng = np.random.default_rng(1)
audio[5 * SR:7 * SR] = rng.normal(0, 0.3, 2 * SR).astype(np.float32)
audio[15 * SR:17 * SR] = rng.normal(0, 0.3, 2 * SR).astype(np.float32)
bursts = [(5.0, 7.0), (15.0, 17.0)]
words = [{"word": "hello", "start": 5.0, "end": 5.4},
         {"word": "world", "start": 5.4, "end": 5.9},
         {"word": "again", "start": 15.0, "end": 15.5}]
segs = [{"start": 5.19, "end": 6.2, "en": "hello world", "my": "ဟယ်လို"},
        {"start": 10.0, "end": 11.0, "en": "unmatched line", "my": "စာ"},
        {"start": 15.19, "end": 16.0, "en": "again", "my": "ထပ်"}]

new, rows = retime_v3(copy.deepcopy(segs), words, audio,
                      bursts=bursts, offset=0.18,
                      band_cap=0.45, gate_cap=0.45,
                      attach_wt=True)
# text/meaning verbatim, count preserved
assert [s["en"] for s in new] == [s["en"] for s in segs]
assert [s["my"] for s in new] == [s["my"] for s in segs]
# unmatched cue keeps start (no double-shift)
assert abs(new[1]["start"] - 10.0) < 0.01, new[1]
assert rows[1]["method"] == "unmatched keep"
# attach_wt exact split timing
assert new[0]["_wt"][0]["word"] == "hello"
assert abs(new[0]["_wt"][0]["start"] - 5.18) < 0.01

# snap unification: padded speech a=raw-0.1 -> target raw+0.19
speech = [(4.9, 7.1)]  # raw onset 5.0
out, n = vad_snap_wide(
    [{"start": 6.5, "end": 8.0, "en": "x", "my": "စာ"}], speech)
assert n == 1 and abs(out[0]["start"] - 5.19) < 0.01, out
# timing_sample: correct cue at raw+0.19 scores ~0
many = [{"start": 5.19 + i * 10, "end": 6.5 + i * 10,
         "en": "x", "my": "စာ"} for i in range(20)]
sp = [(4.9 + i * 10, 7.1 + i * 10) for i in range(20)]
st = timing_sample(many, speech=sp)
assert st and abs(st["median"]) < 0.01, st

# engine shadow purity + replace validation (mock candidate)
os.environ["TIMING_V3"] = "shadow"
import engine
orig = copy.deepcopy(segs)
engine._timing_v3_candidate = lambda s, d, v, attach_wt=False: (
    [dict(x, start=x["start"] + 0.5) for x in s],
    [{"asr_first": 1.0, "gate": False, "severe_gate": False}] * len(s),
    0.18)
assert engine._maybe_timing_v3(segs, {"words": words}, "x") == orig
# replace: matched_frac 1.0 passes
os.environ["TIMING_V3"] = "replace"
os.environ["TIMING_V3_OFFSET"] = "0.09"
assert engine._timing_v3_replace(segs, {"words": words}, "x") is not None
# replace validation failure -> None (fallback align)
engine._timing_v3_candidate = lambda s, d, v, attach_wt=False: (
    [dict(x) for x in s],
    [{"asr_first": None, "gate": False, "severe_gate": False}] * len(s),
    0.09)
assert engine._timing_v3_replace(segs, {"words": words}, "x") is None
# checkpoint tag: shadow == off, replace distinct
os.environ["TIMING_V3"] = "shadow"
assert engine._timing_mode_tag() == "off"
os.environ["TIMING_V3"] = "replace"
assert engine._timing_mode_tag() == "replace:0.09"

print("test_timing_v3_shadow PASS")
