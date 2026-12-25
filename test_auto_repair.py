"""Auto-repair regression (tf94test 2026-12-25): gate must
snap+merge instead of blocking/stopping. Run: python3
test_auto_repair.py"""
import copy, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from best_method import (auto_repair, merge_flash_cps,
                         vad_snap_wide, best_gate)

MY = "ဒါက စမ်းသပ်စာကြောင်း တစ်ကြောင်းပါ"

# flash cue contiguous with next -> merged, text preserved
segs = [
    {"start": 10.0, "end": 10.3, "en": "I don't want this now.",
     "my": MY},
    {"start": 10.35, "end": 12.0, "en": "Go away please.",
     "my": MY},
    {"start": 20.0, "end": 22.0, "en": "A normal line here.",
     "my": MY},
]
out, m = merge_flash_cps(copy.deepcopy(segs))
assert m == 1 and len(out) == 2, (m, out)
assert out[0]["start"] == 10.0 and out[0]["end"] == 12.0
assert "I don't want" in out[0]["en"] and "Go away" in out[0]["en"]
assert out[0]["my"].count(MY) == 2

# isolated flash with no neighbour in 1s -> not merged away
segs2 = [{"start": 10.0, "end": 10.3, "en": "Flash line here.",
          "my": MY},
         {"start": 30.0, "end": 32.0, "en": "Far away line.",
          "my": MY}]
out, m = merge_flash_cps(copy.deepcopy(segs2))
assert m == 0 and len(out) == 2

# wide snap: isolated cue 1.5s early -> raw onset+0.19
# (speech intervals are engine-padded 0.1: raw onset 11.31)
speech = [(11.21, 13.0), (29.9, 32.0)]
segs3 = [{"start": 10.0, "end": 12.5, "en": "Early line.", "my": MY},
         {"start": 30.19, "end": 32.0, "en": "On time.", "my": MY}]
out, n = vad_snap_wide(copy.deepcopy(segs3), speech)
assert n == 1 and abs(out[0]["start"] - 11.5) < 0.01, out
assert out[1]["start"] == 30.19

# non-isolated cue never snapped (continuous dialogue)
segs4 = [{"start": 10.0, "end": 11.0, "en": "First.", "my": MY},
         {"start": 11.05, "end": 12.5, "en": "Second.", "my": MY}]
out, n = vad_snap_wide(copy.deepcopy(segs4), speech)
assert n == 0, out

# snap never crosses next cue
segs5 = [{"start": 10.0, "end": 10.4, "en": "Early.", "my": MY},
         {"start": 10.45, "end": 12.0, "en": "Next.", "my": MY}]
out, n = vad_snap_wide(copy.deepcopy(segs5), [(11.21, 13.0)])
assert out[0]["start"] < out[1]["start"], out

# gate end-to-end: tf94 signature (flash x3 + CPS) passes
# after auto-repair instead of BLOCK
film = []
for i in range(30):
    t = i * 10.0
    film.append({"start": t, "end": t + 2.5,
                 "en": f"Normal dialogue line number {i} here.",
                 "my": MY})
for i in range(3):
    t = 1000.0 + i * 10.0
    film.append({"start": t, "end": t + 0.3,
                 "en": "A flash sentence that is unreadable.",
                 "my": MY + " " + MY})
    film.append({"start": t + 0.35, "end": t + 2.5,
                 "en": "The following reply line here.",
                 "my": MY})
out, rep = best_gate(copy.deepcopy(film), speech=None,
                     allow_shift=True, fix_timing=True)
assert rep["ok"], rep["block"]
assert rep["stats"]["auto_repair"]["merge"] >= 3, rep["stats"]

# export mode (fix_timing=False) does NOT repair: edits exact
out, rep = best_gate(copy.deepcopy(film), speech=None,
                     allow_shift=False, fix_timing=False,
                     empty_block=False)
assert not rep["ok"], "export must still block unrepaired flash"

print("test_auto_repair PASS")
