import json, sys, subprocess
import soundfile as sf
from huggingface_hub import snapshot_download
chunk = int(sys.argv[1]); nch = 6
job = json.load(open("job.json")); segs = job["segs"]
per = (len(segs) + nch - 1) // nch
part = segs[chunk*per:(chunk+1)*per]
t0 = max(0, part[0]["start"] - 2); t1 = part[-1]["end"] + 2
subprocess.run(["ffmpeg","-v","error","-y","-ss",str(t0),"-to",str(t1),"-i","source.mp4","-vn","-ac","1","-ar","16000","chunk.wav"], check=True)
path = snapshot_download("Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3-Turbo-Long")
sys.path.insert(0, path)
from align import ForcedAligner
fa = ForcedAligner(path, device="cpu")
audio, sr = sf.read("chunk.wav")
text = " ".join(s["en"] for s in part)
out = fa.align(audio, text)
# map words back to cues by word count
res = []; idx = 0
for s in part:
    n = len(s["en"].split())
    words = out[idx:idx+n]; idx += n
    if words:
        res.append({"start": words[0]["start"] + t0 + 0.39, "end": words[-1]["end"] + t0 + 0.39})
    else:
        res.append({"start": s["start"], "end": s["end"]})
json.dump(res, open(f"scicom2_{chunk}.json","w"))
print(chunk, len(res), len(out), idx)
