import json, sys, os
import soundfile as sf
from huggingface_hub import snapshot_download
path = snapshot_download("Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3-Turbo-Long")
sys.path.insert(0, path)
from align import ForcedAligner
fa = ForcedAligner(path, device="cpu")
audio, sr = sf.read("sample60.wav")
sel = json.load(open("sample_cues.json"))
text = " ".join(s["en"] for s in sel)
out = fa.align(audio, sr, text) if hasattr(fa, "align") else fa(audio, sr, text)
json.dump(out, open("scicom_out.json", "w"), default=str)
print(out)
