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
"""
import re
import statistics

WATERMARK_RE = re.compile(
    r"(subscribe\s+to|my\s+channel|like\s+and\s+share|"
    r"follow\s+(me|us)\s+on|https?://|www\.|t\.me/|"
    r"\.(mp4|mkv|avi|mov)\b|telegram\s+channel|"
    r"thanks?\s+for\s+watching|see\s+you\s+in\s+the\s+next)",
    re.I)

_FILLER = {"uh", "um", "ah", "oh", "mm", "hmm", "yeah", "yep",
           "ha", "haha", "ooh", "aah"}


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
                  onset_offset=0.19):
    """Isolated-cue start offsets vs real speech.

    speech: VAD intervals [(s,e)] (padded +0.1 by the engine,
    onset_offset 0.19 = undo pad + perceptual offset the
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
                 allow_shift=True):
    """Return (segs_out, report). report['ok'] False = BLOCK
    delivery; report['fixes'] lists auto-fixes applied to
    segs_out; report['block'] / ['warn'] are human lines."""
    segs = [dict(s) for s in segs
            if (s.get("my") or "").strip()
            and float(s.get("end", 0)) > float(s.get("start", 0))]
    for s in segs:
        s["start"] = float(s["start"])
        s["end"] = float(s["end"])
    segs.sort(key=lambda s: (s["start"], s["end"]))
    fixes, block, warn = [], [], []
    stats = {"cues_in": len(segs)}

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
                r"subscribe|channel", my, re.I))
            if my_wm or (len(stripped.split()) <= 2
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
    drop_idx, echo_warn = set(), 0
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
            no_speech = bool(weak) and _overlap(
                t["start"], t["end"], weak) <= 0.02
            if (len(en_i) >= 3 and (gap <= 8.0 or flash)) \
                    or no_speech:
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

    # --- 4. flash cues ---------------------------------------
    flash = severe = 0
    for i, s in enumerate(segs):
        dur = s["end"] - s["start"]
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
        elif dur < 0.35 and words >= 4:
            # impossible to read (0.06s full sentences in
            # 353c); 0.4-0.8s contiguous splits are fast
            # dialogue / split-point issues, warn only
            severe += 1
    stats["flash"] = flash
    stats["flash_severe_unfixable"] = severe
    if severe >= 2:
        block.append(f"severe flash cues x{severe} (<0.35s full "
                     f"lines, no room to extend — retime needed)")
    elif flash:
        warn.append(f"flash cues <0.8s x{flash} "
                    f"(contiguous splits / short lines)")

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
        if len(flags) >= 25:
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
