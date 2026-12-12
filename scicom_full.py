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
# align per cue in small windows to avoid drift
res = []
for s in part:
    a = max(0, s["start"] - t0 - 1.5); b = min(len(audio)/sr, s["end"] - t0 + 1.5)
    seg_audio = audio[int(a*sr):int(b*sr)]
    try:
        out = fa.align(seg_audio, s["en"])
        ns = out[0]["start"] + a + t0 + 0.39
        ne = out[-1]["end"] + a + t0 + 0.39
    except Exception as e:
        ns, ne = s["start"], s["end"]
    res.append({"start": ns, "end": ne})
json.dump(res, open(f"scicom_{chunk}.json","w"))
print(chunk, len(res))
