#!/usr/bin/env python3
"""One matrix chunk of Scicom word alignment.

Reads align_input.json + source.mp4 in cwd (fetched by the workflow
from release job-<JOB_ID>), aligns chunk N of 12, writes
align_words_<N>.json. Offset comes from align_input.json so it can
never drift from the engine's perceptual offset.
"""
import json, os, subprocess, sys

import soundfile as sf
from huggingface_hub import snapshot_download

chunk = int(sys.argv[1])
nch = 24
data = json.load(open("align_input.json"))
segs = data["segs"]
offset = float(data.get("offset", 0.19))
nch = int(data.get("nch", nch))
per = (len(segs) + nch - 1) // nch
part = segs[chunk * per:(chunk + 1) * per]
if not part:
    json.dump([], open(f"align_words_{chunk}.json", "w"))
    print(chunk, 0)
    sys.exit(0)
t0 = max(0, part[0]["start"] - 2)
t1 = part[-1]["end"] + 2
subprocess.run(
    ["ffmpeg", "-v", "error", "-y", "-ss", str(t0), "-to", str(t1),
     "-i", "source.mp4", "-vn", "-ac", "1", "-ar", "16000",
     "chunk.wav"], check=True)
path = snapshot_download(
    "Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3-Turbo-Long")
sys.path.insert(0, path)
from align import ForcedAligner
fa = ForcedAligner(path, device="cpu")
audio, _sr = sf.read("chunk.wav")
text = " ".join(s["en"] for s in part)
out = fa.align(audio, text)
res = [{"word": w["word"], "start": w["start"] + t0 + offset,
        "end": w["end"] + t0 + offset} for w in out]
json.dump(res, open(f"align_words_{chunk}.json", "w"))
print(chunk, len(res))
