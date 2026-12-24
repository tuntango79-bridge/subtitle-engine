#!/usr/bin/env python3
"""One matrix chunk of Scicom word alignment.

Reads align_input.json + the media file it names in cwd (fetched by
the workflow from release job-<JOB_ID>): normally align_audio.ogg
(32k mono opus — alignment only needs the voice, and 24 runners
downloading the full source.mp4 was pure waste), falling back to
source.mp4 for older jobs / when the engine could not make the
audio. Aligns chunk N, writes align_words_<N>.json. Offset comes
from align_input.json so it can never drift from the engine's
perceptual offset.
"""
import json, os, subprocess, sys

import soundfile as sf
from huggingface_hub import snapshot_download

chunks = [int(x) for x in sys.argv[1].split(",")]
nch = 24
data = json.load(open("align_input.json"))
segs = data["segs"]
offset = float(data.get("offset", 0.19))
nch = int(data.get("nch", nch))
per = (len(segs) + nch - 1) // nch
path = snapshot_download(
    "Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3-Turbo-Long")
sys.path.insert(0, path)
from align import ForcedAligner
fa = ForcedAligner(path, device="cpu")
for chunk in chunks:
    part = segs[chunk * per:(chunk + 1) * per]
    if not part:
        json.dump([], open(f"align_words_{chunk}.json", "w"))
        print(chunk, 0)
        continue
    t0 = max(0, part[0]["start"] - 2)
    t1 = part[-1]["end"] + 2
    media = data.get("media") or (
        "align_audio.ogg" if os.path.exists("align_audio.ogg")
        else "source.mp4")
    print("align media:", media)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", str(t0), "-to", str(t1),
         "-i", media, "-vn", "-ac", "1", "-ar", "16000",
         "chunk.wav"], check=True)
    audio, _sr = sf.read("chunk.wav")
    text = " ".join(s["en"] for s in part)
    out = fa.align(audio, text)
    res = [{"word": w["word"], "start": w["start"] + t0 + offset,
            "end": w["end"] + t0 + offset} for w in out]
    json.dump(res, open(f"align_words_{chunk}.json", "w"))
    print(chunk, len(res))

