#!/usr/bin/env python3
"""One matrix part of the final render (render-matrix.yml).

Stdlib only — no pip, no fonts, no Pillow on the runner. The parent
engine renders the subtitle PNGs itself (Pillow+raqm) and ships this
part's PNGs + manifest.json as render_bundle_<token>_<part>.zip on
the job release; this script fetches that bundle, renders exactly
one time span [w0, w1), and leaves render_part_<token>_<part>.mp4
in cwd for the workflow to upload.

Source access: ffmpeg input-seeks (-ss w0 -t span BEFORE -i) the
public release-asset URL, HTTP-range-streaming only this span — the
identical seek the local window render performs on the local file,
so subtitle timing / audio sync match the local render by
construction. If streaming fails or the part duration is wrong, the
runner downloads the full source once and re-renders locally; if
that also fails it exits nonzero and the parent falls back to the
single-runner render for the whole film.

The filter chain below MUST stay in sync with engine.render()'s
window command (geometry arrives in the manifest, so only the
filter/encode shape is duplicated here).
"""
import json, os, pathlib, subprocess, sys, urllib.request, zipfile


def _blur_radius(blur_r, crop_h):
    """Safe boxblur radius (sync with engine._blur_radius):
    chroma_radius defaults to luma radius; yuv420p chroma plane
    is crop_h/2, so radius must be < crop_h/4. Strength 70 ->
    radius 28 over a 104px band killed job d2489599dd rc=234."""
    try:
        r = int(round(float(blur_r)))
    except Exception:
        r = 10
    return max(1, min(r, max(1, int(crop_h) // 4 - 1)))





def _one_blur_layer(layers):
    """Collapse blur layers to ONE union layer (audit fix 6, sync
    with engine._blur_layers): legacy bundles carry up to 8
    boxblur branches evaluated every frame. Union geometry +
    merged intervals (gaps <0.35s) = one crop+boxblur+overlay."""
    # Per-cue measured blur boxes arrive as many exact layers
    # (user 2027-01-02: collapsing them to one union layer brought
    # back the big full-width plate). Keep exact layers; only
    # collapse absurd counts from legacy bundles.
    if not layers or len(layers) <= 48:
        return layers
    bx = min(int(l[0]) for l in layers)
    y = min(int(l[1]) for l in layers)
    bw = max(int(l[0]) + int(l[2]) for l in layers) - bx
    h = max(int(l[1]) + int(l[3]) for l in layers) - y
    ivs = sorted((float(a), float(b)) for l in layers
                 for a, b in l[4])
    merged = []
    for s, e in ivs:
        if merged and s - merged[-1][1] < 0.35:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([round(s, 3), round(e, 3)])
    return [[bx, y, bw, h, merged]]


def build_cmd(man, source, png_dir, out):
    """ffmpeg command for one part. `source` is a URL (streamed) or a
    local path (fallback download); seek semantics are identical."""
    plan = man["plan"]
    w0, w1 = float(man["w0"]), float(man["w1"])
    inputs = []
    if str(source).startswith("http"):
        # Survive transient drops mid-span; range seek still applies.
        inputs += ["-reconnect", "1", "-reconnect_streamed", "1",
                   "-reconnect_delay_max", "5"]
    # No input -t: on VOE sources it let video run far past the span
    # while audio stopped at the span (silent/repeated export parts,
    # 2026-12-22). Output -t in cmd below caps both streams.
    inputs += ["-ss", str(w0), "-i", str(source)]
    # Subtitles+logo arrive as ONE 10fps transparent track
    # sequence (pngs/track/f%04d.png) for a single overlay:
    # per-cue overlay chains silently drop cues partway through
    # a part (job 08884cb71b parts 1/11/22/28) and the separate
    # 1fps logo loop silently vanished for whole stretches
    # (92-104s etc.). Logo is baked into the track frames
    # (full-frame canvas). In sync with engine.render.
    track_dir = pathlib.Path(png_dir) / "track"
    concat_track = track_dir / "track.txt"
    track = track_dir / "f%04d.png"
    has_track = track_dir.is_dir()
    if concat_track.exists():
        inputs += ["-f", "concat", "-safe", "0", "-i", str(concat_track)]
    elif has_track:
        inputs += ["-framerate", "10", "-i", str(track)]
    elif man.get("logo"):
        inputs += ["-loop", "1", "-framerate", "1",
                   "-t", str(w1 - w0),
                   "-i", str(pathlib.Path(png_dir) / man["logo"])]
    W, H = plan["W"], plan["H"]
    # Dynamic 9:16 crop from actual decoded size (rotation/SAR-safe;
    # probed cw/ch can exceed the real frame -> exit 234). Must stay
    # in sync with engine.CROP_9_16.
    crop_9_16 = ("crop=w='trunc(min(iw\\,ih*9/16)/2)*2'"
                 ":h='trunc(min(ih\\,iw*16/9)/2)*2'")
    fc = ["[0:v]scale=trunc(iw*sar/2)*2:trunc(ih/2)*2"
          ":flags=lanczos,setsar=1,"
          f"{crop_9_16},"
          f"scale={W}:{H}:flags=lanczos,"
          "setsar=1[v0]"]
    base = "[v0]"
    # Blur = thin cue-timed layers from manifest (engine
    # _blur_layers/_blur_fc; keep in sync). No cue = no blur.
    # Old bundles without blur_layers keep the legacy band.
    if plan["blur"]:
        br = plan.get("blur_r") or 10
        layers = _one_blur_layer(man.get("blur_layers"))
        if layers is None:
            fc.append(f"{base}split[ba][bb]")
            fc.append(f"[bb]crop={plan['bw']}:{plan['bh']}:"
                      f"{plan['bx']}:{plan['by']},"
                      f"boxblur={_blur_radius(br, plan['bh'])}:2[blur]")
            fc.append(f"[ba][blur]overlay={plan['bx']}:{plan['by']}[vb]")
            base = "[vb]"
        elif layers:
            fc.append(f"{base}split={len(layers) + 1}[ba]"
                      + "".join(f"[bb{i}]" for i in range(len(layers))))
            cur = "[ba]"
            for i, (bx, y, bw, h, ivs) in enumerate(layers):
                fc.append(f"[bb{i}]crop={bw}:{h}:{bx}:{y},"
                          f"boxblur={_blur_radius(br, h)}:2[blur{i}]")
                en = "+".join(f"between(t\\,{a}\\,{b})" for a, b in ivs)
                fc.append(f"{cur}[blur{i}]overlay={bx}:{y}:"
                          f"enable='{en}'[vb{i}]")
                cur = f"[vb{i}]"
            base = cur
    band_cy = plan["band_cy"]
    if has_track:
        pos = ("0:0" if man.get("logo_in_track")
               else f"(W-w)/2:{band_cy}-h/2")
        # eof_action=pass (see engine.render): default repeat
        # drops the track/logo at source PTS jumps.
        fc.append(f"{base}[1:v]overlay={pos}:eof_action=pass[vsub]")
        base = "[vsub]"
    elif man.get("logo"):
        fc.append(f"{base}[1:v]overlay="
                  f"{plan.get('logo_x', 0)}:{plan.get('logo_y', 0)}"
                  "[vlogo]")
        base = "[vlogo]"
    vol = float(plan.get("volume", 1.0) or 1.0)
    if plan["audio"] and abs(vol - 1.0) > 0.001:
        fc.append(f"[0:a]volume={vol:.3f}[aout]")
    cmd = (["ffmpeg", "-y", "-loglevel", "error"] + inputs +
           ["-filter_complex", ";".join(fc), "-map", base])
    if plan["audio"]:
        cmd += ["-map",
                "[aout]" if abs(vol - 1.0) > 0.001 else "0:a:0",
                "-c:a", "aac", "-b:a", "128k"]
    # Clear-HD encode, in sync with engine.render(): crf 18 /
    # veryfast, duration-sized maxrate from the plan. Defaults keep
    # old bundles (no CRF/PRESET keys) on the new quality too.
    cmd += ["-t", str(w1 - w0),
            "-c:v", "libx264",
            "-preset", plan.get("PRESET", "veryfast"),
            "-crf", plan.get("CRF", "20"),
            "-profile:v", "high", "-level", "4.1",
            "-maxrate", plan["MAXRATE"],
            "-bufsize", str(int(plan["MAXRATE"][:-1]) * 2) + "k",
            "-pix_fmt", "yuv420p", str(out)]
    return cmd


def probe_duration(path, fallback=None):
    """Robust duration probe: static ffprobe can SIGSEGV
    (job d2489599dd); retry, then parse ffmpeg -i, then fallback."""
    import re, time
    for attempt in range(3):
        try:
            r = subprocess.run(
                ["ffprobe", "-v", "error", "-probesize", "50M",
                 "-analyzeduration", "50M", "-show_entries",
                 "format=duration", "-of", "json", str(path)],
                capture_output=True, text=True, timeout=120)
            if r.returncode == 0:
                return float(json.loads(r.stdout)["format"]["duration"])
            print(f"ffprobe rc={r.returncode} attempt {attempt}",
                  flush=True)
        except Exception as e:
            print("ffprobe error", e, flush=True)
        try:
            r = subprocess.run(["ffmpeg", "-hide_banner", "-i",
                                str(path)], capture_output=True,
                               text=True, timeout=120)
            m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)",
                          r.stderr or "")
            if m:
                return (int(m.group(1)) * 3600 + int(m.group(2)) * 60
                        + float(m.group(3)))
        except Exception:
            pass
        time.sleep(1 + attempt)
    if fallback:
        print(f"probe_duration fallback {fallback}", flush=True)
        return float(fallback)
    raise RuntimeError(f"probe_duration failed for {path}")


def render_part(man, png_dir, out):
    """Render one part; streamed source first, full-download source
    as in-runner fallback. Raises if both fail or duration is off."""
    span = float(man["w1"]) - float(man["w0"])
    # Correctness cap (job 08884cb71b): long single-frame-PNG overlay
    # chains silently stop applying partway through a part — a 300s
    # window with ~116 cues lost overlays from ~155s in with no
    # error. Refuse long spans / dense cue chains so the parent
    # falls back to its 60s-window local render instead of shipping
    # a film with missing subtitles.
    if span > 121.0 or len(man["cues"]) > 90:
        raise RuntimeError(
            f"part span {span:.0f}s / {len(man['cues'])} cues exceeds "
            "overlay-chain cap (61s / 70 cues)")
    sources = [man["src_url"]]
    last_err = None
    for attempt, source in enumerate(sources):
        try:
            r = subprocess.run(build_cmd(man, source, png_dir, out),
                               capture_output=True, text=True)
            if r.returncode != 0:
                # Surface ffmpeg's own reason (rc alone made job
                # d2489599dd's boxblur failure look "unknown").
                raise RuntimeError(
                    f"ffmpeg rc={r.returncode}: "
                    f"{(r.stderr or '').strip()[-800:]}")
            dur = probe_duration(out, fallback=span)
            if abs(dur - span) > max(1.5, span * 0.02):
                raise RuntimeError(
                    f"part duration {dur:.1f}s != span {span:.1f}s")
            print(f"part {man['part']}: {dur:.1f}s via "
                  f"{'stream' if attempt == 0 else 'download'}",
                  flush=True)
            return out
        except Exception as e:
            last_err = e
            print(f"part {man['part']} attempt {attempt} failed: {e}",
                  flush=True)
            if attempt == 0 and str(source).startswith("http"):
                # Streaming failed: download the full source once
                # and render the same span from the local file.
                local = pathlib.Path(man["src_name"])
                print(f"downloading full source {man['src_url']}",
                      flush=True)
                urllib.request.urlretrieve(man["src_url"], local)
                sources.append(str(local))
    raise RuntimeError(f"part {man['part']} failed: {last_err}")


def main():
    part = int(sys.argv[1])
    repo = os.environ["GH_REPO"]
    job_id = os.environ["JOB_ID"]
    token = os.environ["RENDER_TOKEN"]
    base = (f"https://github.com/{repo}/releases/download/"
            f"job-{job_id}")
    bundle = f"render_bundle_{token}_{part}.zip"
    print("fetch", f"{base}/{bundle}", flush=True)
    # Retry with backoff: a slow runner (apt ffmpeg took 14-20min
    # on 2026-12-22) can reach the fetch while the parent is
    # re-uploading this bundle for a retry dispatch; a transient
    # 404 must not kill the part.
    import time, urllib.error
    for attempt in range(6):
        try:
            urllib.request.urlretrieve(f"{base}/{bundle}", bundle)
            break
        except urllib.error.HTTPError as e:
            if e.code != 404 or attempt == 5:
                raise
            print(f"bundle 404, retry {attempt + 1}/5 in 20s",
                  flush=True)
            time.sleep(20)
    work = pathlib.Path(f"render_part_{part}_work")
    work.mkdir(exist_ok=True)
    with zipfile.ZipFile(bundle) as z:
        z.extractall(work)
    man = json.loads((work / "manifest.json").read_text(
        encoding="utf-8"))
    assert int(man["part"]) == part, "bundle/part mismatch"
    out = f"render_part_{token}_{part}.mp4"
    render_part(man, work / "pngs", out)
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
