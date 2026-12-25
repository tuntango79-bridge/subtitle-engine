import json, sys
sys.path.insert(0, '.')
from quality_gate import quality_gate

def seg(s, e, en, my=None):
    return {"start": s, "end": e, "en": en, "my": my or en}

# synthetic: consistent +0.6s late vs VAD onsets -> auto-shift
# engine speech intervals padded 0.1 (raw onset = i*10)
speech = [(i * 10.0 - 0.1, i * 10.0 + 2) for i in range(30)]
segs = [seg(i * 10 + 0.79, i * 10 + 2.5, f"line number {i} here")
        for i in range(30)]
out, rep = quality_gate(segs, speech=speech)
assert rep["ok"] and any("timing shift" in f for f in rep["fixes"]), rep
assert abs(out[0]["start"] - 0.19) < 0.05, out[0]

# synthetic: scatter (353c pattern) -> block, no shift fix
segs = [seg(i * 10 + (0.19 if i % 3 else -0.8),
            i * 10 + 2.5, f"line number {i} here")
        for i in range(30)]
out, rep = quality_gate(segs, speech=speech)
assert not rep["ok"] and any("timing" in b for b in rep["block"]), rep

# synthetic: watermark + echo + flash + missing
segs = [seg(0, 2, "hello there friend"),
        seg(3, 4, "subscribe to my channel",
            "channel ကို subscribe လုပ်ပါ"),
        seg(10, 12, "the quick brown fox jumps"),
        seg(13, 14, "the quick brown fox jumps"),
        seg(20, 20.1, "a very long sentence here now"),
        seg(20.15, 22, "next line follows here")]
out, rep = quality_gate(
    segs, confirmed_missing=[{"start": 30, "end": 32}])
assert not rep["ok"], rep
assert any("watermark drop" in f for f in rep["fixes"]), rep
assert any("echo drop" in f for f in rep["fixes"]), rep
assert any("missing" in b for b in rep["block"]), rep

# real films: originals block, fixed pass (structural; no
# audio witness offline for 9c36/353c)
for d in ("7h2t", "tuck56", "tf94"):
    orig = json.load(open(
        f"/home/hatch/workspace/asrcheck/{d}/draft_segs.json"))
    fixed = json.load(open(
        f"/home/hatch/workspace/asrcheck/{d}/draft_segs_fixed.json"))
    _, r1 = quality_gate(orig)
    _, r2 = quality_gate(fixed)
    assert not r1["ok"], (d, r1)
    if d == "tf94":
        # Audit fix 5: tf94 "fixed" still has severe flash +
        # unreadable CPS cues — now blocks on those only.
        assert not r2["ok"] and all(
            ("flash" in b or "CPS" in b) for b in r2["block"]), (d, r2)
    else:
        assert r2["ok"], (d, r2)
    print(d, "orig BLOCK", r1["block"], "| fixed",
          "PASS" if r2["ok"] else f"BLOCK {r2['block']}",
          r2["warn"])
print("ALL QUALITY GATE TESTS PASS")
