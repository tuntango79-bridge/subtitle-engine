"""Best-method subtitle pipeline pieces (2026-12-25, offline-proven
parts only; NOT deployed by this file alone).

Method, from FastMMSubs-clue research + exactness2 offline tests:
1. Source soft-subtitle track / external SRT present -> its cue
   timing is LOCKED. Only numbered text is translated; timestamps
   never enter the translation prompt, so translation cannot drift
   or renumber-shift timing.
2. No source subtitles -> ASR/align timing (engine's existing path),
   then the same translation + gates.
3. Translation in 5-line numbered batches with read-only context
   lines around the batch, strict parser: exactly 1..N, once, in
   order, non-empty, nothing else. Any violation = retry the whole
   batch; never repair-by-renumbering (the Side Character lag
   signature: one dropped line silently shifted 99/99 lines in a
   100-line batch).
4. Timing rules (starts never move): min duration 1.0s, reading
   speed target 17 chars/s, extend END only into the following
   silence gap (next.start - 0.08). Unfixable flash / >25 cps
   blocks instead of shipping unreadable cues.
5. Gates block delivery: missing (confirmed / empty translation),
   lag (windowed lexicon, exactness2: 21 consecutive flagged
   windows on the real lag block, 0 on all 3 fixed films),
   echo/watermark/flash/timing-scatter (quality_gate.py).

Honest limit: no gate proves zero errors / exact sync. A pass is
"no fault found by these checks". Phone verdict still decides.
Pure stdlib; ffmpeg/ffprobe only in probe/extract helpers.
"""
import collections
import json
import re
import statistics
import subprocess

BATCH_LINES = 5
CONTEXT_LINES = 5
MIN_DUR = 1.0
MAX_CPS = 17.0          # reading-speed target (Netflix adult)
BLOCK_CPS = 25.0        # above this, cue is unreadable -> block
MIN_GAP = 0.08          # 2 frames @25fps between cues
MAX_DUR = 7.0

TEXT_SUB_CODECS = {"subrip", "srt", "ass", "ssa", "mov_text",
                   "webvtt", "text", "microdvd", "mpl2", "sami",
                   "realtext", "stl", "subviewer", "vplayer",
                   "jacosub", "pjs", "aqtitle", "eia_608"}


# ---------------------------------------------------------- SRT/VTT
_TS_RE = re.compile(
    r"(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*-->\s*"
    r"(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})")
_TS_SHORT_RE = re.compile(
    r"(\d{1,3}):(\d{1,2})[,.](\d{1,3})\s*-->\s*"
    r"(\d{1,3}):(\d{1,2})[,.](\d{1,3})")


def _ts(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + \
        int(str(ms).ljust(3, "0")) / 1000.0


def clean_cue_text(text):
    """Strip markup from a source cue; keep the dialogue words."""
    t = re.sub(r"\{\\[^}]*\}", "", text or "")          # ASS overrides
    t = re.sub(r"<[^>]+>", "", t)                       # html/vtt tags
    t = t.replace("\\N", " ").replace("\\n", " ")
    t = re.sub(r"^\s*[-–—]\s*", "", t)                  # dialogue dash
    return re.sub(r"\s+", " ", t).strip()


def parse_subtitle_text(text):
    """Parse SRT or WebVTT text -> [{start,end,text}] sorted,
    markup stripped, empty/non-positive cues dropped. Timing is
    returned exactly as written (locked)."""
    text = (text or "").lstrip("\ufeff")
    cues = []
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n"))
    for block in blocks:
        lines = [ln for ln in block.split("\n") if ln.strip()]
        if not lines or lines[0].strip().upper().startswith(
                ("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue
        start = end = None
        body = []
        for ln in lines:
            m = _TS_RE.search(ln)
            if m:
                g = m.groups()
                start, end = _ts(*g[:4]), _ts(*g[4:])
                continue
            m = _TS_SHORT_RE.search(ln)
            if m and "-->" in ln:
                g = m.groups()
                start = _ts(0, g[0], g[1], g[2])
                end = _ts(0, g[3], g[4], g[5])
                continue
            if start is None and re.fullmatch(r"\d+", ln.strip()):
                continue            # SRT index / VTT cue id number
            if start is None and "-->" not in ln and body == [] \
                    and len(lines) > 1:
                continue            # VTT cue identifier line
            body.append(ln)
        if start is None or end is None or end <= start:
            continue
        txt = clean_cue_text(" ".join(body))
        if txt:
            cues.append({"start": round(start, 3),
                         "end": round(end, 3), "text": txt})
    cues.sort(key=lambda c: (c["start"], c["end"]))
    return cues


def choose_subtitle_stream(streams):
    """Pick the best embedded TEXT subtitle stream from ffprobe
    stream dicts, or None. English first, then default, never
    forced-only / bitmap (pgs/dvdsub cannot be text-extracted)."""
    cands = []
    for s in streams or []:
        if s.get("codec_type") != "subtitle":
            continue
        if (s.get("codec_name") or "").lower() not in TEXT_SUB_CODECS:
            continue
        tags = s.get("tags") or {}
        disp = s.get("disposition") or {}
        lang = (tags.get("language") or "").lower()
        title = (tags.get("title") or "").lower()
        if disp.get("forced") and not disp.get("default"):
            continue
        score = 0
        if lang in ("eng", "en"):
            score += 4
        elif lang in ("", "und"):
            score += 1
        if disp.get("default"):
            score += 2
        if "forced" in title or "sign" in title or "song" in title:
            score -= 3
        if "full" in title or "dialogue" in title:
            score += 1
        cands.append((score, s))
    if not cands:
        return None
    cands.sort(key=lambda x: -x[0])
    return cands[0][1]


def probe_subtitle_streams(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json",
         str(path)], capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        return []
    return json.loads(out.stdout or "{}").get("streams", [])


def extract_source_cues(video, workdir, min_cues=20):
    """Embedded soft-subtitle track -> locked cues, or None.
    Returns (cues, stream_info). Extraction via ffmpeg to SRT so
    ASS/VTT/mov_text all land in one parser."""
    import pathlib
    streams = probe_subtitle_streams(video)
    stream = choose_subtitle_stream(streams)
    if stream is None:
        return None
    sub_index = [s for s in streams
                 if s.get("codec_type") == "subtitle"].index(stream)
    out_path = pathlib.Path(workdir) / "source_subs.srt"
    r = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
         "-map", f"0:s:{sub_index}", "-c:s", "srt", str(out_path)],
        capture_output=True, text=True, timeout=600)
    if r.returncode != 0 or not out_path.exists():
        return None
    cues = parse_subtitle_text(
        out_path.read_text(encoding="utf-8", errors="replace"))
    if len(cues) < min_cues:
        return None
    info = {"codec": stream.get("codec_name"),
            "language": (stream.get("tags") or {}).get("language"),
            "stream_index": stream.get("index"),
            "cues": len(cues)}
    return cues, info


def find_external_srt(workdir, min_cues=20):
    """External .srt/.vtt sitting beside the source -> locked cues."""
    import pathlib
    for p in sorted(pathlib.Path(workdir).glob("*")):
        if p.suffix.lower() in (".srt", ".vtt") and \
                p.name != "source_subs.srt":
            cues = parse_subtitle_text(
                p.read_text(encoding="utf-8", errors="replace"))
            if len(cues) >= min_cues:
                return cues, {"external": p.name, "cues": len(cues)}
    return None


# ------------------------------------------- strict 5-line translate
class StrictParseError(ValueError):
    pass


def strict_parse_numbered(text, n):
    """Exactly lines 1..n, once, in order, non-empty, nothing
    else. Raises StrictParseError on any violation — the caller
    retries the WHOLE batch. Lenient parsing is what let one
    dropped line shift a whole batch (lag) silently."""
    got = {}
    order = []
    for raw in (text or "").splitlines():
        if not raw.strip():
            continue
        m = re.match(r"^\s*(\d+)\s*[.):\-]\s*(.+?)\s*$", raw)
        if not m:
            raise StrictParseError(
                f"unnumbered/extra line: {raw.strip()[:60]!r}")
        num = int(m.group(1))
        if num in got:
            raise StrictParseError(f"duplicate number {num}")
        if not m.group(2).strip():
            raise StrictParseError(f"empty line {num}")
        got[num] = m.group(2).strip()
        order.append(num)
    if order != list(range(1, n + 1)):
        raise StrictParseError(
            f"numbers {order} != 1..{n} (dropped/merged/shifted)")
    return got


def build_translation_prompt(batch, context_before=(),
                             context_after=()):
    """5-line batch prompt. Context is read-only and unnumbered
    so it cannot be confused with lines to translate; no
    timestamps anywhere (timing stays locked outside the prompt)."""
    parts = [
        "Translate ONLY the numbered lines into natural spoken "
        "Burmese. Output ONLY the same numbered Burmese lines, "
        "same numbers, same order, one line each, nothing else. "
        "Never drop, merge, split or renumber a line. Keep each "
        "line short enough to read on screen."]
    if context_before:
        parts.append("Context before (do NOT translate):\n"
                     + "\n".join(context_before))
    parts.append("\n".join(f"{j + 1}. {s}"
                           for j, s in enumerate(batch)))
    if context_after:
        parts.append("Context after (do NOT translate):\n"
                     + "\n".join(context_after))
    return "\n\n".join(parts)


def batch_ranges(n, size=BATCH_LINES):
    return [(i, min(i + size, n)) for i in range(0, n, size)]


# ------------------------------------------------------- timing rules
_COMBINING = re.compile(r"[\u102b-\u103e\u1058-\u1059\u1062-\u1064"
                        r"\u1067-\u106d\u1071-\u1074\u1082-\u108d"
                        r"\u109d\u200c\u200d]")


def my_char_count(text):
    """Readable-character count: combining marks do not add
    reading time, spaces do not either."""
    return len(_COMBINING.sub("", (text or "").replace(" ", "")))


def apply_timing_rules(segs, min_dur=MIN_DUR, max_cps=MAX_CPS,
                       block_cps=BLOCK_CPS, min_gap=MIN_GAP,
                       fix_timing=True):
    """Starts NEVER move (locked/speech onset). End extends only
    into the following gap to reach min_dur / CPS target
    (fix_timing=False at export: ends are the user's edits,
    check-only). Returns (segs, report); flash/CPS blocks are
    AGGREGATE, calibrated on the 3 fixed 2026-12-24 films:
    isolated 0.8-1.0s splits / lone fast cue = warn (fast
    dialogue), severe flash (<0.5s full line) x>=2 or one
    <0.35s, flash<0.8 x>=5, CPS>block_cps x>=2 or any
    CPS>40 = block. Per-cue flooding blocked fixed films."""
    segs = [dict(s) for s in segs]
    segs.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    fixes, block, warn = [], [], []
    extended = 0
    flash_n = severe_n = extreme_n = short_n = long_n = 0
    cps_block_n = cps_fast = 0
    cps_max = 0.0
    flash_examples, cps_examples = [], []
    for i, s in enumerate(segs):
        s["start"] = float(s["start"])
        s["end"] = float(s["end"])
        nxt = float(segs[i + 1]["start"]) if i + 1 < len(segs) \
            else None
        limit = (nxt - min_gap) if nxt is not None \
            else s["start"] + MAX_DUR
        if fix_timing and s["end"] > limit and nxt is not None:
            s["end"] = max(s["start"] + 0.05, round(limit, 3))
        chars = my_char_count(s.get("my") or s.get("en") or "")
        want = s["start"] + max(min_dur, chars / max_cps)
        want = min(want, s["start"] + MAX_DUR)
        if fix_timing and s["end"] < want and limit > s["end"]:
            new_end = round(min(want, limit), 3)
            if new_end > s["end"]:
                extended += 1
                s["end"] = new_end
        dur = s["end"] - s["start"]
        cps = chars / dur if dur > 0 else 999.0
        words = len((s.get("en") or "").split()) or \
            len((s.get("my") or "").split())
        if chars >= 12:
            cps_max = max(cps_max, cps)
            if cps > block_cps:
                cps_block_n += 1
                if len(cps_examples) < 3:
                    cps_examples.append(
                        f"[{s['start']:.1f}s] {cps:.0f}cps "
                        f"{(s.get('en') or '')[:35]!r}")
            elif cps > max_cps:
                cps_fast += 1
        if dur < 0.8:
            flash_n += 1
            if dur < 0.5 and (words >= 3 or chars >= 12):
                severe_n += 1
                if dur < 0.35:
                    extreme_n += 1
                if len(flash_examples) < 3:
                    flash_examples.append(
                        f"[{s['start']:.1f}s] {dur:.2f}s "
                        f"{(s.get('en') or '')[:35]!r}")
        elif dur < min_dur and words >= 3:
            short_n += 1
        if dur > MAX_DUR:
            long_n += 1
    if severe_n >= 2 or extreme_n:
        block.append(f"severe flash cues x{severe_n} (<0.5s "
                     f"full lines, no gap to extend): "
                     + "; ".join(flash_examples))
    elif flash_n >= 5:
        block.append(f"flash cues <0.8s x{flash_n} "
                     f"(unreadable pattern)")
    elif flash_n or short_n:
        warn.append(f"flash/short cues x{flash_n + short_n} "
                    f"(<{min_dur}s contiguous splits)")
    if cps_block_n >= 2 or cps_max > 40:
        block.append(f"unreadable CPS: {cps_block_n} cues "
                     f">{block_cps:.0f} cps, max {cps_max:.0f}: "
                     + "; ".join(cps_examples))
    elif cps_block_n or cps_fast:
        warn.append(f"fast cues: {cps_block_n} "
                    f">{block_cps:.0f} cps, {cps_fast} "
                    f">{max_cps:.0f} cps, max {cps_max:.0f}")
    if long_n:
        warn.append(f"long cues >{MAX_DUR:.0f}s x{long_n}")
    if extended:
        fixes.append(f"timing extend end into gap x{extended} "
                     f"(min {min_dur}s / {max_cps:.0f} cps, "
                     f"starts locked)")
    report = {"fixes": fixes, "block": block, "warn": warn,
              "extended": extended, "flash": flash_n,
              "flash_severe": severe_n,
              "cps_over_block": cps_block_n,
              "cps_max": round(cps_max, 1)}
    return segs, report


# ------------------------------------------------------------ lag gate
_STOP = set("the a an and or but if of to in on at for with is are "
            "was were be been i you he she it we they me him her us "
            "them my your his its our their this that do does did "
            "have has had will would can could should not no yes so "
            "as by from".split())
_SYL = re.compile(r"[က-အ][ျြွှ]*[ာိီုူေဲံ့း္်ာ]*")


def _en_toks(s):
    return [w for w in re.findall(r"[a-z']+", (s or "").lower())
            if w not in _STOP and len(w) > 1]


def _my_toks(s):
    return [t.strip("၊။?!…\"'") for t in (s or "").split()
            if t.strip("၊။?!…\"'")]


def _my_syls(s):
    return _SYL.findall(re.sub(r"[^က-႟]", "", s or ""))


class _Lex:
    """Dice co-occurrence lexicon en-word <-> my-unit, self-trained
    on the film's own cue pairs (exactness2 shipped+self variant:
    0 false windows on 3 fixed films, real lag block caught)."""

    def __init__(self, pairs, myfn):
        self.myfn = myfn
        ce, cm, co = (collections.Counter(), collections.Counter(),
                      collections.Counter())
        for en, my in pairs:
            E, M = set(_en_toks(en)), set(myfn(my))
            ce.update(E)
            cm.update(M)
            for e in E:
                for m in M:
                    co[(e, m)] += 1
        self.best, self.bestm = {}, {}
        for (e, m), c in co.items():
            d = 2 * c / (ce[e] + cm[m])
            if d >= 0.08 and c >= 2:
                self.best.setdefault(e, {})[m] = d
                self.bestm.setdefault(m, {})[e] = d

    def score_sets(self, E, M):
        if not E or not M:
            return 0.0
        Ms, Es = set(M), set(E)
        se = sum(max([self.best.get(e, {}).get(m, 0)
                      for m in Ms] + [0]) for e in E) / len(E)
        sm = sum(max([self.bestm.get(m, {}).get(e, 0)
                      for e in Es] + [0]) for m in M) / len(M)
        return (se + sm) / 2


def lag_windows(segs, window=15, own_max=0.08, gain_min=0.01,
                max_shift=8):
    """Windowed consistent-shift lag detector. Returns list of
    flagged windows {a, own, gain, bestk}; a run of >=5
    consecutive flagged windows is the block signal.
    Thresholds recalibrated 2026-12-25: own_max=0.045 missed
    a synthetic -5-cue/35-cue lag block (1 window) because
    the self-trained lexicon learns the shifted pairs and
    inflates own-score to ~0.05. own_max=0.08 + gain>=0.01:
    0 windows on all 3 fixed films, 18 on tf94 original,
    >=15 on synthetic shifts of 1/2/5 cues over 35 cues."""
    n = len(segs)
    if n < window + max_shift:
        return []
    pairs = [(s.get("en") or "", s.get("my") or "") for s in segs]
    lex_a = _Lex(pairs, _my_syls)
    lex_b = _Lex(pairs, _my_toks)
    en_toks = [_en_toks(s.get("en")) for s in segs]
    my_syl = [_my_syls(s.get("my")) for s in segs]
    my_tok = [_my_toks(s.get("my")) for s in segs]

    def score(i, j):
        # my_i vs en_j
        return (lex_a.score_sets(en_toks[j], my_syl[i]) +
                lex_b.score_sets(en_toks[j], my_tok[i])) / 2

    # M[k][i] = score(my_i, en_{i+k})
    M = {}
    for k in range(-max_shift, max_shift + 1):
        M[k] = [score(i, i + k) if 0 <= i + k < n else None
                for i in range(n)]
    flagged = []
    for a in range(0, n - window + 1):
        own = statistics.mean(M[0][a:a + window])
        if own > own_max:
            continue
        gains = {}
        for k in M:
            if k == 0:
                continue
            vals = [M[k][i] for i in range(a, a + window)
                    if M[k][i] is not None]
            if len(vals) >= window - 2:
                gains[k] = statistics.mean(vals) - own
        if not gains:
            continue
        bk = max(gains, key=gains.get)
        if gains[bk] > gain_min:
            flagged.append({"a": a, "own": round(own, 4),
                            "gain": round(gains[bk], 4),
                            "bestk": bk})
    return flagged


def _consecutive_runs(flagged):
    runs = []
    for w in flagged:
        if runs and w["a"] == runs[-1][-1]["a"] + 1:
            runs[-1].append(w)
        else:
            runs.append([w])
    return runs


# ------------------------------------------------------- auto-repair
# tf94test 2026-12-25: draft gate BLOCKED (severe flash x12,
# CPS x16 max 208, timing tail 58/349 >1s) and the app stopped;
# a human recovered it by VAD-snapping 159+149 starts and
# merging flash/CPS cues 904->868. That repair is mechanical,
# so it now runs INSIDE the gate (draft path) before blocking:
# wide VAD snap of isolated starts + flash/CPS merge, looped
# until stable (snap can create a flash; merge can free an
# isolated start). Offline on tf94 aligned segs: snap 161,
# merge 35, gate PASS, severe tail 58->3. Honest limit: snap
# targets the same VAD onsets the timing sample measures, so
# within-0.2 after snap is partly self-confirming; the speech
# onset itself is real audio evidence, phone still decides.
def vad_snap_wide(segs, speech, window=2.5, onset_offset=0.29):
    """Snap ISOLATED cue starts (prev cue ended >1s earlier,
    same isolation as timing_sample) to the nearest speech
    onset when 0.2<|offset|<=window. Never crosses the
    previous cue end or the next cue start. Ends unchanged
    except a 0.3s floor (merge step then fixes readability).
    Returns (segs, snapped)."""
    if not speech:
        return segs, 0
    # speech padded 0.1 by engine: a+0.29 = raw onset + 0.19,
    # same target as engine._vad_snap_gate (was a+0.19, 0.1 early;
    # tf94 measurement found both snap modes in one film).
    onsets = sorted(a + onset_offset for a, _b in speech)
    import bisect
    segs = sorted((dict(s) for s in segs),
                  key=lambda s: float(s["start"]))
    snapped = 0
    for i, s in enumerate(segs):
        s["start"] = float(s["start"]); s["end"] = float(s["end"])
        prev_end = segs[i - 1]["end"] if i else -99.0
        if s["start"] - prev_end <= 1.0:
            continue
        k = bisect.bisect_left(onsets, s["start"])
        cands = [onsets[j] for j in (k - 1, k)
                 if 0 <= j < len(onsets)]
        if not cands:
            continue
        best = min(cands, key=lambda o: abs(o - s["start"]))
        off = s["start"] - best
        nxt = (float(segs[i + 1]["start"])
               if i + 1 < len(segs) else float("inf"))
        if abs(off) <= 0.2 or abs(off) > window:
            continue
        if best < prev_end + 0.02 or best >= nxt - 0.05:
            continue
        s["start"] = round(best, 3)
        if s["end"] < s["start"] + 0.3:
            s["end"] = round(min(nxt - 0.05, s["start"] + 0.3), 3)
        snapped += 1
    return segs, snapped


def merge_flash_cps(segs, max_chars=110, max_gap=1.0):
    """Merge an unreadable cue (flash <0.8s with real text, or
    CPS>25) with its contiguous neighbour (gap<=1s, next
    preferred). Text is preserved whole (en+my joined), start
    = earlier start, end = later end: no dialogue dropped,
    no start invented. Merged length cap keeps cues readable.
    Returns (segs, merges)."""
    segs = sorted((dict(s) for s in segs),
                  key=lambda s: float(s["start"]))
    merges = 0
    changed = True
    while changed:
        changed = False
        for i, s in enumerate(segs):
            s["start"] = float(s["start"]); s["end"] = float(s["end"])
            dur = s["end"] - s["start"]
            # effective duration after the min-gap end cap in
            # apply_timing_rules (next.start-0.08): a 24.6cps
            # cue became >25cps only after that cap and blocked
            # the old tf94 fixed film.
            if i + 1 < len(segs):
                dur = min(dur, float(segs[i + 1]["start"])
                          - MIN_GAP - s["start"])
            chars = my_char_count(s.get("my") or "")
            cps = chars / dur if dur > 0 else 999.0
            if not ((dur < 0.8 and chars >= 8)
                    or (chars >= 12 and cps > BLOCK_CPS)
                    or (chars >= 12 and dur < 1.3 and cps > 24.0)):
                continue
            j = None
            if i + 1 < len(segs) and \
                    float(segs[i + 1]["start"]) - s["end"] <= max_gap:
                j = i + 1
            elif i > 0 and s["start"] - float(segs[i - 1]["end"]) \
                    <= max_gap:
                j = i - 1
            if j is None:
                continue
            a, b = (s, segs[j]) if j > i else (segs[j], s)
            if my_char_count((a.get("my") or "")
                             + (b.get("my") or "")) > max_chars:
                continue
            m = dict(a)
            m["start"] = float(a["start"])
            m["end"] = max(float(a["end"]), float(b["end"]))
            m["en"] = ((a.get("en") or "") + " "
                       + (b.get("en") or "")).strip()
            m["my"] = ((a.get("my") or "") + " "
                       + (b.get("my") or "")).strip()
            segs = segs[:min(i, j)] + [m] + segs[max(i, j) + 1:]
            merges += 1
            changed = True
            break
    return segs, merges


def auto_repair(segs, speech=None, rounds=3):
    """Snap+merge until stable. Returns (segs, fixes, stats).
    Draft/export-fallback only — never on source-locked timing
    (caller checks) and never rewrites text beyond joining."""
    fixes, tot_snap, tot_merge = [], 0, 0
    for _ in range(rounds):
        segs, n = vad_snap_wide(segs, speech)
        segs, m = merge_flash_cps(segs)
        tot_snap += n; tot_merge += m
        if not n and not m:
            break
    if tot_snap:
        fixes.append(f"auto-repair VAD snap isolated starts "
                     f"x{tot_snap} (window 2.5s)")
    if tot_merge:
        fixes.append(f"auto-repair flash/CPS merge x{tot_merge} "
                     f"(text preserved)")
    return segs, fixes, {"snap": tot_snap, "merge": tot_merge}


# ------------------------------------------------------------- gate
def best_gate(segs, speech=None, weak=None, confirmed_missing=None,
              allow_shift=True, source_locked=False,
              fix_timing=True, empty_block=True,
              proofread_fix=False):
    """Timing rules + quality_gate + lag + empty-translation +
    proofread flags. Returns (segs, report); ok=False = BLOCK.
    Source-locked timing is never shifted. fix_timing=False /
    proofread_fix=False at export so user edits match exactly
    (check + flag only); draft extends ends into gaps and
    applies deterministic spelling fixes."""
    block, warn, fixes = [], [], []
    stats = {}

    empty = [s for s in segs
             if (s.get("en") or "").strip()
             and not (s.get("my") or "").strip()]
    if empty and empty_block:
        block.append(f"missing translation x{len(empty)} "
                     f"(first [{float(empty[0]['start']):.1f}s] "
                     f"{(empty[0].get('en') or '')[:40]!r})")
    stats["empty_translation"] = len(empty)

    if proofread_fix:
        try:
            from quality_gate import proofread_segs
            segs, pr = proofread_segs(segs, fix=True)
            if pr["fixed"]:
                fixes.append(f"proofread spelling fixed "
                             f"x{pr['fixed']} cues")
            stats["proofread_fixed"] = pr["fixed"]
        except Exception as e:
            warn.append(f"proofread fix unavailable: {e}")
    if fix_timing and not source_locked:
        segs, _rf, _rs = auto_repair(segs, speech=speech)
        fixes += _rf
        stats["auto_repair"] = _rs
    segs, trep = apply_timing_rules(segs, fix_timing=fix_timing)
    fixes += trep["fixes"]
    block += trep["block"]
    warn += trep["warn"]
    stats["timing_extended"] = trep["extended"]

    try:
        from quality_gate import quality_gate
        segs, qrep = quality_gate(
            segs, speech=speech, weak=weak,
            confirmed_missing=confirmed_missing,
            allow_shift=allow_shift and not source_locked,
            empty_block=empty_block, check_cps_flash=False)
        fixes += qrep["fixes"]
        block += qrep["block"]
        warn += qrep["warn"]
        stats["quality"] = qrep["stats"]
    except Exception as e:      # gate module missing: fail loud
        block.append(f"quality gate unavailable: {e}")

    flagged = lag_windows(segs)
    runs = _consecutive_runs(flagged)
    stats["lag_flagged_windows"] = len(flagged)
    stats["lag_longest_run"] = max((len(r) for r in runs),
                                   default=0)
    for run in runs:
        a0 = run[0]["a"]
        a1 = run[-1]["a"] + 14
        ks = [w["bestk"] for w in run]
        k_med = statistics.median(ks)
        t0 = segs[a0]["start"] if a0 < len(segs) else 0
        t1 = segs[min(a1, len(segs) - 1)]["end"] if segs else 0
        line = (f"lagged translation: cues {a0}-{a1} "
                f"[{t0:.0f}s-{t1:.0f}s], Burmese matches English "
                f"{k_med:+.0f} cues away, {len(run)} windows — "
                f"retranslate this span")
        if len(run) >= 5:
            block.append(line)
        else:
            warn.append(line)

    # De-duplicate identical block/warn lines, keep order.
    block = list(dict.fromkeys(block))
    warn = list(dict.fromkeys(warn))
    report = {"ok": not block, "block": block, "warn": warn,
              "fixes": fixes, "stats": stats}
    return segs, report


def format_best_report(report, title=""):
    lines = [f"BEST GATE {'PASS' if report['ok'] else 'BLOCK'}"
             + (f" {title}" if title else "")]
    for f in report["fixes"]:
        lines.append(f"  fix: {f}")
    for w in report["warn"][:12]:
        lines.append(f"  warn: {w}")
    for b in report["block"]:
        lines.append(f"  BLOCK: {b}")
    lines.append(f"  stats: {report['stats']}")
    return "\n".join(lines)
