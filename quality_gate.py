"""Pre-delivery subtitle quality gate (2026-12-25).

Why: three films delivered 2026-12-24 (9c36 Demon, 3f0f Clash,
353c Side Character) all had viewer-visible faults that the
existing gates did not catch — frame gate only proved a subtitle
was ON screen, completeness gate only proved dialogue was not
missing. Found on check: flash cues (0.06s full sentences),
echo/duplicate cues, watermark cues ("subscribe to my channel",
"Cctv.mp4"), swapped order, a ~2.5min lagged-translation block
(my repeated while en moved on), and timing systematically
early (353c: only 33% of isolated starts within +/-0.2s of the
VAD onset, commonly 0.7-1.5s early).

This gate runs BEFORE render/delivery on the exact segs that
will be burned in. It auto-fixes what is provably safe and
BLOCKS delivery on what it cannot fix, instead of shipping a
bad film and letting the user find it on his phone.

Checks
------
1. watermark   strong patterns only -> auto-drop cue
2. echo        duplicate en/my near in time -> auto-drop the
               provable copy (flash / no-speech / <=8s apart),
               otherwise count toward block threshold
3. lag-repeat  same my for different en within 180s (the
               lagged-translation signature) -> block if >=3
4. flash       <0.8s: extend into following gap to >=0.9s when
               room; severe flash (<0.5s, real sentence, no
               room) -> block if >=3; contiguous splits warn
5. order       starts out of order / overlaps -> sort + cap;
               swapped-pair signature vs ASR words when given
6. timing      isolated-cue starts vs speech onsets (VAD) or
               ASR first-word times: median / %within0.2 /
               early-late fractions. Consistent shift ->
               auto-shift all cues. Scatter (the 353c case:
               median fine, %within low) cannot be shifted
               away -> block, needs forced-align retime.
7. missing     uncovered speech >0.8s (stage-1 flags) and,
               when the caller passes ASR-confirmed missing
               lines, block unless already auto-filled.
8. templated   many cues at exactly the same duration
               (9c36: 211 cues at 1.10s) -> warn; block only
               with bad timing sample too.

Honest limit: this gate samples timing, it does not prove
every cue exact. A pass means "no fault found by these
checks", never "ကွက်တိကျတယ်". Exact sync still needs the
forced-align/timing-v3 path + phone verdict.

Pure stdlib. SKIP_QUALITY_GATE=1 disables at the call site.

Audit fixes 2026-12-25 (1-5, 9): empty/invalid cues are
reported (never silently filtered), echo drops require a
no-speech witness when one is available, CPS/flash aggregate
blocks, severe timing tail (>2% of sampled starts >1s off,
min 3) blocks even when the median looks fine, and Burmese
proofread flags are reported (deterministic spelling fixes
live in proofread_my_text; the gate itself only flags, so
export edits are never rewritten here).
"""
import re
import statistics
import unicodedata

WATERMARK_RE = re.compile(
    r"(subscribe\s+to|my\s+channel|like\s+and\s+share|"
    r"follow\s+(me|us)\s+on|https?://|www\.|t\.me/|"
    r"\.(mp4|mkv|avi|mov)\b|telegram\s+channel|"
    r"thanks?\s+for\s+watching|see\s+you\s+in\s+the\s+next)",
    re.I)

_FILLER = {"uh", "um", "ah", "oh", "mm", "hmm", "yeah", "yep",
           "ha", "haha", "ooh", "aah"}


# ------------------------------------------------------- proofread
# Deterministic spelling fixes: ONLY unambiguous misspellings
# (audit example သေဌေး for သူဌေး). Spoken variants (အကို,
# ပီးပီ, မသိဖူး) are deliberately NOT rewritten — register is
# the translator's/user's choice; suspicious register is
# flagged below instead of silently "corrected".
_SPELLING_FIXES = [
    ("သေဌေး", "သူဌေး"),
    ("ယောက်ကျား", "ယောက်ျား"),
    ("ယောကျ်ား", "ယောက်ျား"),
    ("မင်ဂလာ", "မင်္ဂလာ"),
    ("အဂ်လိပ်", "အင်္ဂလိပ်"),
    ("သစ်စာ", "သစ္စာ"),
    ("မေတတာ", "မေတ္တာ"),
    ("အဓိပယ်", "အဓိပ္ပာယ်"),
    ("အဓိပါယ်", "အဓိပ္ပာယ်"),
    ("ခွင့်လွတ်ပါ", "ခွင့်လွှတ်ပါ"),
    ("ခွင့်လွတ်နော်", "ခွင့်လွှတ်နော်"),
    ("ဆေးရံုး", "ဆေးရုံ"),
    ("ဦးလေး", "ဦးလေး"),
    ("ပိုက်ဆံ့", "ပိုက်ဆံ"),
    ("ကျေးဇူး်", "ကျေးဇူး"),
    ("ကလေး်", "ကလေး"),
]
_FORMAL_RE = re.compile(
    r"ဖြစ်ပါတယ်|ဖြစ်ပါသည်|ပါသည်|ကျွန်တော်|ကျွန်မ")
# Only duplicated tone/asat marks are provably invalid;
# င့် (ကြောင့်) and ည်း (လည်း) are valid sequences and
# must NOT flag (first version flagged 423-573 cues/film).
_INVALID_MY_RE = re.compile(r"့{2,}|း{2,}|်{2,}")
_LATIN_WORD_RE = re.compile(r"\b[a-z]{3,}\b")


def proofread_my_text(text):
    """Return (fixed_text, flags). Deterministic fixes are
    unambiguous misspellings + NFC + zero-width removal.
    Flags are suspicious-but-not-provable issues for a human/
    second pass: formal written register, invalid Myanmar
    mark sequences, lowercase Latin remnants (names/Sir are
    capitalised and stay), tripled words. Never guesses."""
    t = unicodedata.normalize("NFC", text or "")
    t = t.replace("\u200b", "").replace("\ufeff", "")
    flags = []
    for bad, good in _SPELLING_FIXES:
        if bad in t:
            t = t.replace(bad, good)
            flags.append(f"spelling fixed {bad}->{good}")
    if _FORMAL_RE.search(t):
        flags.append("formal written register "
                     "(ဖြစ်ပါတယ်/ပါသည်/ကျွန်တော်/ကျွန်မ)")
    if _INVALID_MY_RE.search(t):
        flags.append("invalid Myanmar mark sequence")
    latin = _LATIN_WORD_RE.findall(t)
    if latin:
        flags.append(f"lowercase Latin remnant {latin[:3]}")
    words = t.split()
    if any(words[i] == words[i + 1] == words[i + 2]
           for i in range(len(words) - 2)):
        flags.append("tripled word")
    return t, flags


def proofread_segs(segs, fix=False):
    """(segs, {fixed, flagged, examples}). fix=True applies
    deterministic spelling fixes (draft path); fix=False only
    flags (export path — user edits must match exactly)."""
    out, fixed, flagged, examples = [], 0, 0, []
    for s in segs:
        s = dict(s)
        new, flags = proofread_my_text(s.get("my") or "")
        real = [f for f in flags
                if not f.startswith("spelling fixed")]
        if fix and new != (s.get("my") or ""):
            s["my"] = new
            fixed += 1
        elif not fix and new != (s.get("my") or ""):
            real.append("known misspelling present "
                        "(not auto-fixed on export)")
        if real:
            flagged += 1
            if len(examples) < 5:
                examples.append(
                    f"[{float(s.get('start', 0)):.1f}s] "
                    f"{'; '.join(real)}: "
                    f"{(s.get('my') or '')[:50]!r}")
        out.append(s)
    return out, {"fixed": fixed, "flagged": flagged,
                 "examples": examples}


_COMBINING_RE = re.compile(
    r"[\u102b-\u103e\u1058-\u1059\u1062-\u1064"
    r"\u1067-\u106d\u1071-\u1074\u1082-\u108d\u109d"
    r"\u200c\u200d]")


def my_char_count(text):
    """Readable chars: combining marks/spaces add no time."""
    return len(_COMBINING_RE.sub("", (text or "").replace(" ", "")))


def _norm(s):
    return re.sub(r"[^a-z0-9\u1000-\u109f ]", "",
                  (s or "").lower()).split()


def _key(s):
    return " ".join(_norm(s))


def _jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _overlap(a0, a1, ivs):
    tot = 0.0
    for s, e in ivs:
        if e < a0:
            continue
        if s > a1:
            break
        tot += max(0.0, min(a1, e) - max(a0, s))
    return tot


def timing_sample(segs, speech=None, asr_words=None,
                  onset_offset=0.29):
    """Isolated-cue start offsets vs real speech.

    speech: VAD intervals [(s,e)] (padded +0.1 by the engine,
    onset_offset 0.29 = undo 0.1 pad + 0.19 perceptual offset the
    aligner already applies, so a correct cue scores ~0).
    asr_words: [{word,start,end}] — cue en first content word
    matched to the nearest same ASR word within +-4s; offset
    = cue.start - word.start (correct cue ~0..+0.2).
    Returns stats dict or None when too few samples.
    """
    offs = []
    if asr_words:
        by_word = {}
        for w in asr_words:
            t = _key(w.get("word", ""))
            if t and t not in _FILLER:
                by_word.setdefault(t, []).append(float(w["start"]))
        for s in segs:
            toks = [t for t in _norm(s.get("en")) if t not in _FILLER]
            if not toks:
                continue
            cands = by_word.get(toks[0], [])
            if not cands:
                continue
            best = min(cands, key=lambda x: abs(x - s["start"]))
            if abs(best - s["start"]) <= 4.0:
                offs.append(s["start"] - best)
    elif speech:
        onsets = [a + onset_offset for a, _ in speech]
        prev_end = -99.0
        for s in segs:
            isolated = s["start"] - prev_end > 1.0
            prev_end = max(prev_end, s["end"])
            if not isolated or not onsets:
                continue
            best = min(onsets, key=lambda o: abs(o - s["start"]))
            if abs(best - s["start"]) <= 2.5:
                offs.append(s["start"] - best)
    if len(offs) < 15:
        return None
    offs.sort()
    med = statistics.median(offs)
    q1 = offs[len(offs) // 4]
    q3 = offs[(3 * len(offs)) // 4]
    return {
        "n": len(offs),
        "median": round(med, 3),
        "iqr": round(q3 - q1, 3),
        "within_0_2": round(
            sum(1 for o in offs if abs(o) <= 0.2) / len(offs), 3),
        "early_0_3": round(
            sum(1 for o in offs if o < -0.3) / len(offs), 3),
        "late_0_3": round(
            sum(1 for o in offs if o > 0.3) / len(offs), 3),
        "severe_early_1s": sum(1 for o in offs if o < -1.0),
        "severe_late_1s": sum(1 for o in offs if o > 1.0),
        "severe_frac": round(
            sum(1 for o in offs if abs(o) > 1.0) / len(offs), 3),
    }


def uncovered_speech(speech, segs, pad=0.3, minlen=0.8):
    iv = sorted((c["start"] - pad, c["end"] + pad) for c in segs)
    out = []
    for s, e in speech or []:
        parts = [(s, e)]
        for cs, ce in iv:
            if ce < s or cs > e:
                continue
            np_ = []
            for a, b in parts:
                if ce <= a or cs >= b:
                    np_.append((a, b))
                    continue
                if cs > a:
                    np_.append((a, cs))
                if ce < b:
                    np_.append((ce, b))
            parts = np_
        out += [(a, b) for a, b in parts if b - a > minlen]
    return out


def quality_gate(segs, speech=None, weak=None, asr_words=None,
                 confirmed_missing=None, duration=None,
                 allow_shift=True, empty_block=True,
                 check_cps_flash=True):
    """Return (segs_out, report). report['ok'] False = BLOCK
    delivery; report['fixes'] lists auto-fixes applied to
    segs_out; report['block'] / ['warn'] are human lines.
    empty_block=False (export): empty-my cues are dropped but
    REPORTED, never silently; draft blocks on them because a
    translated cue losing its Burmese is missing dialogue.
    check_cps_flash=False when best_gate already ran its
    timing rules (avoids double flash/CPS blocks)."""
    fixes, block, warn = [], [], []
    stats = {"cues_in": len(segs)}
    kept_in, empty_my, invalid = [], [], []
    for s in segs:
        try:
            st, en_ = float(s.get("start", 0)), float(s.get("end", 0))
        except (TypeError, ValueError):
            invalid.append(s)
            continue
        if not (s.get("my") or "").strip():
            empty_my.append(s)
        elif en_ <= st:
            invalid.append(s)
        else:
            kept_in.append(dict(s))
    segs = kept_in
    stats["empty_my"] = len(empty_my)
    stats["invalid_timing"] = len(invalid)
    if empty_my:
        ex = empty_my[0]
        line = (f"empty Burmese x{len(empty_my)} "
                f"(first [{float(ex.get('start', 0)):.1f}s] "
                f"{(ex.get('en') or '')[:50]!r})")
        if empty_block and any((x.get("en") or "").strip()
                               for x in empty_my):
            block.append("missing translation: " + line)
        else:
            warn.append(line + " — dropped, reported")
            fixes.append("empty-my drop reported x"
                         f"{len(empty_my)}")
    if invalid:
        warn.append(f"invalid-timing cues dropped+reported "
                    f"x{len(invalid)}")
        fixes.append(f"invalid-timing drop reported "
                     f"x{len(invalid)}")
    for s in segs:
        s["start"] = float(s["start"])
        s["end"] = float(s["end"])
    segs.sort(key=lambda s: (s["start"], s["end"]))

    # --- 1. watermark cues: provable, drop -------------------
    kept, wm_dropped = [], 0
    for s in segs:
        en, my = s.get("en") or "", s.get("my") or ""
        if WATERMARK_RE.search(en) or WATERMARK_RE.search(my):
            # Viewer sees my: drop only when my itself is the
            # watermark (subscribe/channel) or en is pure
            # watermark with a short title-like my. Real
            # dialogue with a .mp4 token polluting en (all
            # three 2026-12-24 films) keeps the cue, en cleaned.
            stripped = WATERMARK_RE.sub("", en)
            stripped = re.sub(r"\b\S+\.(mp4|mkv|avi|mov)\b",
                              "", stripped).strip(" .")
            my_wm = bool(re.search(
                r"subscribe|channel", my, re.I)) or \
                bool(WATERMARK_RE.search(my))
            # tf94: my itself was the Latin title+"...Mission.mp4"
            # (long, so the old short-my test kept it and CPS
            # blocked at 208). Watermark in my + en stripped to
            # a title = drop regardless of my length.
            _trailing = re.split(
                r"\.(?:mp4|mkv|avi|mov)\b", en, flags=re.I)
            _no_dialogue = len(_trailing) > 1 and \
                not _trailing[-1].strip(" .")
            if my_wm and (len(stripped.split()) <= 2
                          or _no_dialogue):
                wm_dropped += 1
                fixes.append(f"watermark drop [{s['start']:.1f}s] "
                             f"{en[:50]!r}")
                continue
            if re.search(r"subscribe|channel", my, re.I) or \
                    (len(stripped.split()) <= 2
                     and len(my.split()) <= 4):
                wm_dropped += 1
                fixes.append(f"watermark drop [{s['start']:.1f}s] "
                             f"{en[:50]!r}")
                continue
            if stripped != en:
                s["en"] = stripped
                fixes.append(f"watermark en-clean "
                             f"[{s['start']:.1f}s] {en[:50]!r}")
        kept.append(s)
    segs = kept
    stats["watermark_dropped"] = wm_dropped

    # --- 2. echo / duplicate cues ----------------------------
    # Drop a copy only when provable: duplicate within 8s, or
    # the copy is a flash, or it overlaps no weak speech.
    # Real repeated dialogue further apart only warns.
    drop_idx, echo_warn, echo_speech_warn = set(), 0, 0
    for i, s in enumerate(segs):
        if i in drop_idx:
            continue
        en_i, my_i = _norm(s.get("en")), _key(s.get("my"))
        for j in range(i + 1, len(segs)):
            t = segs[j]
            if t["start"] - s["start"] > 30.0:
                break
            if j in drop_idx:
                continue
            en_j = _norm(t.get("en"))
            same_en = en_i and en_j and (
                en_i == en_j or _jaccard(en_i, en_j) >= 0.85)
            same_my = my_i and my_i == _key(t.get("my"))
            if not (same_en or same_my):
                continue
            gap = t["start"] - s["start"]
            flash = (t["end"] - t["start"] < 0.8
                     or s["end"] - s["start"] < 0.8)
            witness = weak or speech
            no_speech = bool(witness) and _overlap(
                t["start"], t["end"], witness) <= 0.02
            # Audit fix 3: a repeat BOTH copies of which sit on
            # real speech is real repeated dialogue, not an
            # echo — never drop it (verified deletion of real
            # repeats). Only a no-speech copy, or (no witness
            # at all) the old close/flash signature, drops.
            both_speech = bool(witness) and not no_speech and \
                _overlap(s["start"], s["end"], witness) > 0.02
            if both_speech:
                # Real repeats: warn only, NEVER block.
                echo_speech_warn += 1
            elif (len(en_i) >= 3 and (gap <= 8.0 or flash)
                    and not witness) or no_speech:
                # keep the longer / speech-overlapping copy
                victim = j
                if (s["end"] - s["start"] < t["end"] - t["start"]
                        and gap <= 8.0):
                    victim = i
                drop_idx.add(victim)
                fixes.append(
                    f"echo drop [{segs[victim]['start']:.1f}s] "
                    f"{(segs[victim].get('en') or '')[:50]!r}")
                if victim == i:
                    break
            elif same_en and same_my and len(en_i) >= 3:
                echo_warn += 1
    if drop_idx:
        segs = [s for i, s in enumerate(segs) if i not in drop_idx]
    stats["echo_dropped"] = len(drop_idx)
    if echo_warn >= 5:
        block.append(f"echo/duplicate cues x{echo_warn} "
                     f"(>30s-apart repeats not auto-dropped)")
    elif echo_warn:
        warn.append(f"possible echo cues x{echo_warn}")
    if echo_speech_warn:
        warn.append(f"repeated dialogue on speech "
                    f"x{echo_speech_warn} (kept)")

    # --- 3. lagged-translation signature ---------------------
    # Same Burmese for clearly different English, close in
    # time: translation lagging the audio (353c 32:51-35:25).
    lag = 0
    for i, s in enumerate(segs):
        for t in segs[i + 1:]:
            if t["start"] - s["start"] > 180.0:
                break
            if len((s.get("my") or "").split()) >= 4 and \
                    _key(s.get("my")) == _key(t.get("my")) and \
                    len(_norm(s.get("en"))) >= 4 and \
                    _jaccard(_norm(s.get("en")),
                             _norm(t.get("en"))) < 0.4:
                lag += 1
                break
    stats["lag_repeat"] = lag
    if lag >= 3:
        block.append(f"lagged translation suspected: same "
                     f"Burmese for different English x{lag}")
    elif lag:
        warn.append(f"repeated Burmese/different English x{lag}")

    # --- 4. flash / CPS (aggregate; audit fix 5) -----------
    # Extension into the following gap is a provable fix.
    # Blocks are aggregate, calibrated on the 3 fixed films
    # (2026-12-24): isolated 0.8-1.0s contiguous splits and a
    # lone fast cue are fast dialogue (warn); severe flash
    # (<0.5s full line) x>=2, flash <0.8s x>=5, CPS>25 x>=2
    # or any CPS>40 is unreadable pattern -> block. A single
    # <0.35s full line also blocks (0.06s sentences, 353c).
    flash = severe = cps_fast = cps_block_n = 0
    cps_max = 0.0
    for i, s in enumerate(segs):
        dur = s["end"] - s["start"]
        chars = my_char_count(s.get("my") or "")
        cps = chars / dur if dur > 0 else 999.0
        if chars >= 12:
            cps_max = max(cps_max, cps)
            if cps > 25:
                cps_block_n += 1
            elif cps > 17:
                cps_fast += 1
        if dur >= 0.8:
            continue
        flash += 1
        nxt = segs[i + 1]["start"] if i + 1 < len(segs) else None
        room = (nxt - 0.04) if nxt is not None else s["start"] + 0.9
        words = len(_norm(s.get("en"))) or len(
            (s.get("my") or "").split())
        if room >= s["start"] + 0.9:
            s["end"] = round(min(room, s["start"] + 1.2), 3)
            fixes.append(f"flash extend [{s['start']:.1f}s] "
                         f"{dur:.2f}->{s['end']-s['start']:.2f}s")
        elif dur < 0.5 and (words >= 4 or chars >= 12):
            severe += 1
            if dur < 0.35:
                stats["flash_extreme"] = \
                    stats.get("flash_extreme", 0) + 1
    stats["flash"] = flash
    stats["flash_severe_unfixable"] = severe
    stats["cps_over_25"] = cps_block_n
    stats["cps_over_17"] = cps_fast
    stats["cps_max"] = round(cps_max, 1)
    if check_cps_flash:
        if severe >= 2 or stats.get("flash_extreme"):
            block.append(
                f"severe flash cues x{severe} (<0.5s full "
                f"lines, no room to extend — retime needed)")
        elif flash >= 5:
            block.append(f"flash cues <0.8s x{flash} "
                         f"(unreadable pattern)")
        elif flash:
            warn.append(f"flash cues <0.8s x{flash} "
                        f"(contiguous splits / short lines)")
        if cps_block_n >= 2 or cps_max > 40:
            block.append(
                f"unreadable CPS: {cps_block_n} cues >25 cps, "
                f"max {cps_max:.0f} cps")
        elif cps_block_n or cps_fast:
            warn.append(f"fast cues: {cps_block_n} >25 cps, "
                        f"{cps_fast} >17 cps, max {cps_max:.0f}")

    # --- 5. overlaps / order ---------------------------------
    overlaps = 0
    for i in range(len(segs) - 1):
        if segs[i]["end"] > segs[i + 1]["start"]:
            overlaps += 1
            segs[i]["end"] = max(segs[i]["start"] + 0.05,
                                 segs[i + 1]["start"] - 0.02)
    if overlaps:
        fixes.append(f"overlap cap x{overlaps}")
    stats["overlaps"] = overlaps

    # --- 6. timing offset sample -----------------------------
    ts = timing_sample(segs, speech=speech, asr_words=asr_words)
    stats["timing"] = ts
    if ts is None:
        warn.append("timing sample unavailable (no VAD/ASR "
                    "witness) — exactness unverified")
    else:
        med, iqr, within = ts["median"], ts["iqr"], ts["within_0_2"]
        # Audit fix 9: severe tail blocks even when median /
        # within-0.2 look fine (j57 passed at 81.2% within
        # while 53/448 starts were >1s off). >2% and >=3.
        severe_n = ts["severe_early_1s"] + ts["severe_late_1s"]
        tail_block = severe_n >= 3 and ts["severe_frac"] > 0.02
        if tail_block and not (abs(med) >= 0.35 and iqr <= 0.35
                               and allow_shift):
            block.append(
                f"severe timing tail: {severe_n}/{ts['n']} "
                f"starts >1s off ({ts['severe_frac']:.1%}, "
                f"early {ts['severe_early_1s']}, late "
                f"{ts['severe_late_1s']}) — retime needed")
        if abs(med) >= 0.35 and iqr <= 0.35 and not allow_shift:
            block.append(
                f"timing consistent shift {med:+.2f}s "
                f"(n={ts['n']}) — not auto-shifted on export "
                f"(edits must match); fix in editor/draft")
        elif abs(med) >= 0.35 and iqr <= 0.35:
            # consistent shift: provable auto-fix
            for s in segs:
                s["start"] = round(max(0.0, s["start"] - med), 3)
                s["end"] = round(max(s["start"] + 0.05,
                                     s["end"] - med), 3)
            fixes.append(f"timing shift {-med:+.2f}s "
                         f"(median offset {med:+.2f}, n={ts['n']})")
            ts2 = timing_sample(segs, speech=speech,
                                asr_words=asr_words)
            stats["timing_after_shift"] = ts2
            if ts2 and ts2["within_0_2"] < 0.5:
                block.append(
                    f"timing scatter after shift: only "
                    f"{ts2['within_0_2']:.0%} starts within "
                    f"+/-0.2s (n={ts2['n']}) — forced-align "
                    f"retime needed, not exact")
            if ts2:
                sn2 = (ts2["severe_early_1s"]
                       + ts2["severe_late_1s"])
                if sn2 >= 3 and ts2["severe_frac"] > 0.02:
                    block.append(
                        f"severe timing tail after shift: "
                        f"{sn2}/{ts2['n']} starts >1s off "
                        f"({ts2['severe_frac']:.1%})")
        elif within < 0.5 or ts["early_0_3"] > 0.25 \
                or ts["late_0_3"] > 0.25:
            block.append(
                f"timing not exact: {within:.0%} starts within "
                f"+/-0.2s, median {med:+.2f}s, early "
                f"{ts['early_0_3']:.0%}, late "
                f"{ts['late_0_3']:.0%} (n={ts['n']}) — "
                f"forced-align retime needed")
        elif within < 0.7:
            warn.append(f"timing sample {within:.0%} within "
                        f"+/-0.2s (n={ts['n']}, median {med:+.2f}s)")

    # --- 7. missing dialogue ---------------------------------
    if confirmed_missing:
        block.append(f"confirmed missing dialogue "
                     f"x{len(confirmed_missing)} not filled")
        stats["confirmed_missing"] = len(confirmed_missing)
    if speech:
        flags = uncovered_speech(speech, segs)
        stats["uncovered_flags"] = len(flags)
        stats["uncovered_s"] = round(
            sum(b - a for a, b in flags), 1)
        if len(flags) >= 5:
            # Warn, not block: at render the user may have
            # deleted cues on purpose; draft completeness
            # gate confirms+blocks real missing dialogue.
            warn.append(f"uncovered speech flags x{len(flags)} "
                        f"({stats['uncovered_s']}s) — stage-2 "
                        f"ASR confirm needed")

    # --- 8. templated durations ------------------------------
    from collections import Counter
    durs = Counter(round(s["end"] - s["start"], 2) for s in segs)
    top_dur, top_n = durs.most_common(1)[0] if durs else (0, 0)
    stats["templated"] = {"dur": top_dur, "n": top_n,
                          "frac": round(top_n / max(1, len(segs)), 3)}
    if top_n / max(1, len(segs)) > 0.15 and top_dur <= 1.2:
        warn.append(f"templated cue durations: {top_n} cues at "
                    f"exactly {top_dur}s — timing suspect")

    # --- 9. proofread flags (flag only, never rewrite) -----
    _pr_segs, pr = proofread_segs(segs, fix=False)
    stats["proofread"] = pr
    if pr["flagged"]:
        warn.append(f"proofread flags x{pr['flagged']} cues: "
                    + " | ".join(pr["examples"][:3]))

    stats["cues_out"] = len(segs)
    report = {"ok": not block, "block": block, "warn": warn,
              "fixes": fixes, "stats": stats}
    return segs, report


def format_report(report, title=""):
    lines = [f"QUALITY GATE {'PASS' if report['ok'] else 'BLOCK'}"
             + (f" {title}" if title else "")]
    for f in report["fixes"]:
        lines.append(f"  fix: {f}")
    for w in report["warn"]:
        lines.append(f"  warn: {w}")
    for b in report["block"]:
        lines.append(f"  BLOCK: {b}")
    lines.append(f"  stats: {report['stats']}")
    return "\n".join(lines)
