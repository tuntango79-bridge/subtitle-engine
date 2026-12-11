"""Per-line forced alignment: exact speech onset per cue.
Usage: align.py <chunk_index> <n_chunks>  (reads job.json + audio.wav in cwd,
writes align_<chunk>.json {cue_index: [start, end]})"""
import json, re, sys, os
import numpy as np
import torch
import torchaudio
import wave

torch.set_num_threads(4)
chunk, nch = int(sys.argv[1]), int(sys.argv[2])
_w = wave.open("audio.wav")
sr = _w.getframerate()
x = np.frombuffer(_w.readframes(_w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
model = bundle.get_model()
labels = bundle.get_labels()
label_id = {c: i for i, c in enumerate(labels)}
segs = json.load(open("job.json"))["segs"]
dur = len(x) / sr
lo_t, hi_t = dur * chunk / nch, dur * (chunk + 1) / nch
done = {}
WIN = 60.0
for w0 in range(int(lo_t), int(hi_t) + 1, int(WIN)):
    cues = [(i, s) for i, s in enumerate(segs) if w0 <= s["start"] < w0 + WIN]
    if not cues:
        continue
    a = max(0.0, w0 - 3.0)
    b = min(dur, w0 + WIN + 6.0)
    wav = torch.from_numpy(x[int(a * sr):int(b * sr)]).unsqueeze(0)
    with torch.inference_mode():
        emission, _ = model(wav)
    ratio = wav.shape[1] / emission.shape[1] / sr
    for i, s in cues:
        text = re.sub(r"[^A-Z' ]", "", s["en"].upper()).strip()
        text = re.sub(r"\s+", "|", text)
        if not text:
            continue
        # NARROW window: cue start -1.5s .. cue end +1.5s
        f0 = max(0, int((s["start"] - 1.5 - a) / ratio))
        f1 = min(emission.shape[1], int((s["end"] + 1.5 - a) / ratio))
        em = emission[:, f0:f1]
        targets = torch.tensor([[label_id[c] for c in text if c in label_id]])
        if targets.shape[1] == 0 or em.shape[1] < targets.shape[1]:
            continue
        try:
            aligned, scores = torchaudio.functional.forced_align(em, targets, blank=0)
            spans = torchaudio.functional.merge_tokens(aligned[0], scores[0])
        except Exception:
            continue
        ns = a + (f0 + spans[0].start) * ratio
        ne = a + (f0 + spans[-1].end) * ratio
        if abs(ns - s["start"]) < 1.6:
            done[i] = [round(ns, 3), round(ne, 3)]
    print("window", w0, "done", len(done), flush=True)
json.dump(done, open(f"align_{chunk}.json", "w"))
print("FINAL chunk", chunk, len(done), flush=True)
