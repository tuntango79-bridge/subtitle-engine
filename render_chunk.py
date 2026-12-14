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



def _blur_enable_expr(intervals, span, gap=0.3):
    """Auto-blur (duplicate of engine._blur_enable_expr — keep in
    sync): ffmpeg enable expression covering ONLY the given
    cue intervals (relative to window/part start), clamped to
    [0, span], merged across gaps <= gap seconds so the expression
    stays short. Returns None when no cue falls in the window —
    caller then adds NO blur at all (blur exists only to cover
    hardcoded subtitles while our subtitle is on screen)."""
    ivs = []
    for s, e in intervals:
        a, b = max(0.0, float(s)), min(float(span), float(e))
        if b > a:
            ivs.append((a, b))
    if not ivs:
        return None
    ivs.sort()
    merged = [list(ivs[0])]
    for a, b in ivs[1:]:
        if a - merged[-1][1] <= gap:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in merged)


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
    inputs += ["-ss", str(w0), "-t", str(w1 - w0), "-i", str(source)]
    for c in man["cues"]:
        inputs += ["-i", str(pathlib.Path(png_dir) / c["png"])]
    if man.get("logo"):
        inputs += ["-i", str(pathlib.Path(png_dir) / man["logo"])]
    W, H = plan["W"], plan["H"]
    fc = ["[0:v]scale=trunc(iw*sar/2)*2:trunc(ih/2)*2"
          ":flags=lanczos,setsar=1,"
          f"crop={plan['cw']}:{plan['ch']}:{plan['cx']}:{plan['cy']},"
          f"scale={W}:{H}:flags=lanczos,"
          "setsar=1,unsharp=5:5:0.7:5:5:0.0,cas=0.5[v0]"]
    base = "[v0]"
    # Auto-blur: band only while a subtitle cue is on screen in
    # this part; no cues -> no blur chain at all.
    blur_expr = _blur_enable_expr(
        [(c["start"], c["end"]) for c in man["cues"]],
        w1 - w0) if plan["blur"] else None
    if blur_expr:
        fc.append(f"{base}split[ba][bb]")
        br = plan.get("blur_r") or max(1, min(20, plan["bh"] // 4 - 1))
        fc.append(f"[bb]crop={plan['bw']}:{plan['bh']}:"
                  f"{plan['bx']}:{plan['by']},boxblur={br}:2[blur]")
        fc.append(f"[ba][blur]overlay={plan['bx']}:{plan['by']}:"
                  f"enable='{blur_expr}'[vb]")
        base = "[vb]"
    band_cy = plan["band_cy"]
    for j, c in enumerate(man["cues"]):
        out_lbl = f"[s{j}]"
        fc.append(f"{base}[{j + 1}:v]overlay=(W-w)/2:{band_cy}-h/2:"
                  f"enable='between(t,{max(0.0, c['start']):.3f},"
                  f"{c['end']:.3f})'{out_lbl}")
        base = out_lbl
    if man.get("logo"):
        fc.append(f"{base}[{len(man['cues']) + 1}:v]overlay="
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
                "-c:a", "aac", "-b:a", "96k"]
    cmd += ["-c:v", "libx264", "-preset", "superfast", "-crf", "21",
            "-maxrate", plan["MAXRATE"],
            "-bufsize", str(int(plan["MAXRATE"][:-1]) * 2) + "k",
            "-pix_fmt", "yuv420p", str(out)]
    return cmd


def probe_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    return float(json.loads(out)["format"]["duration"])


def render_part(man, png_dir, out):
    """Render one part; streamed source first, full-download source
    as in-runner fallback. Raises if both fail or duration is off."""
    span = float(man["w1"]) - float(man["w0"])
    sources = [man["src_url"]]
    last_err = None
    for attempt, source in enumerate(sources):
        try:
            subprocess.run(build_cmd(man, source, png_dir, out),
                           check=True)
            dur = probe_duration(out)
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
    urllib.request.urlretrieve(f"{base}/{bundle}", bundle)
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
