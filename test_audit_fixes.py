#!/usr/bin/env python3
"""Audit fixes 1-5,9 offline tests (2026-12-25). Mocked
Gemini/ffmpeg; no network, no deploy.
Run: python3 -m unittest test_audit_fixes -v"""
import pathlib
import threading
import unittest
from unittest import mock

import engine
from quality_gate import quality_gate, proofread_my_text
from best_method import best_gate, apply_timing_rules


def reply(text):
    return {"candidates": [{"finishReason": "STOP",
                            "content": {"parts": [{"text": text}]}}]}


class StrictParserTest(unittest.TestCase):
    def test_rejects_lag_signatures(self):
        for bad, n in [("1. a\n3. c", 3), ("1. a\n2. b\n2. x", 2),
                       ("2. b\n1. a", 2), ("1. a\ncont\n2. b", 2),
                       ("1. a\n2. b\n3. c", 2), ("1. a\n2. —", 2)]:
            with self.assertRaises(engine.StrictParseError):
                engine._parse_numbered(bad, n)
        self.assertEqual(
            engine._parse_numbered("1. a\n2. —", 2,
                                   allow_dash=True),
            {1: "a", 2: "—"})

    def test_text_batch_retries_whole_then_succeeds(self):
        calls = [reply("1. က\n3. ဂ"),          # dropped 2
                 reply("1. က\n2. ခ\n3. ဂ")]
        with mock.patch.object(engine, "_gemini_call",
                               side_effect=calls) as call:
            got = engine._translate_batch(
                "m", ["a", "b", "c"], "SYS",
                context_before=["ctx"])
        self.assertEqual(got, {1: "က", 2: "ခ", 3: "ဂ"})
        self.assertEqual(call.call_count, 2)
        body = call.call_args[0][1]
        self.assertIn("do NOT translate",
                      body["contents"][0]["parts"][0]["text"])

    def test_text_batch_size_cap(self):
        with self.assertRaises(ValueError):
            engine._translate_batch("m", ["x"] * 26, "SYS")
        self.assertTrue(20 <= engine.TEXT_BATCH_LINES <= 30)


class SmallBatchTest(unittest.TestCase):
    def test_video_chunks_max_40(self):
        cues = [{"start": float(i * 2), "end": float(i * 2 + 1),
                 "text": f"line {i}"} for i in range(150)]
        chunks = engine._video_chunks(cues, 400)
        self.assertTrue(all(len(c["idxs"]) <= 40
                            for c in chunks))
        self.assertEqual(
            sorted(i for c in chunks for i in c["idxs"]),
            list(range(150)))

    def test_gemini_translate_25_line_batches_and_fp(self):
        lines = [f"line {i}" for i in range(60)]
        sizes = []

        def fake_batch(model, batch, system, start_ki=0,
                       context_before=(), context_after=()):
            sizes.append(len(batch))
            return {j + 1: f"မြန်မာ {batch[j]}"
                    for j in range(len(batch))}

        uploads = []
        with mock.patch.object(engine, "_translate_batch",
                               side_effect=fake_batch), \
             mock.patch.object(engine, "_ckpt_download",
                               return_value={"done": {"0": "STALE"}}), \
             mock.patch.object(
                 engine, "_ckpt_upload",
                 side_effect=lambda r, n, o:
                 uploads.append(o) or True):
            out = engine.gemini_translate(lines, "SYS",
                                          ckpt_rel=object())
        self.assertEqual(sorted(sizes), [10, 25, 25])
        self.assertNotIn("STALE", out)     # legacy ckpt ignored
        self.assertTrue(all(u.get("fp") for u in uploads))


class DashAuditTest(unittest.TestCase):
    def run_chunk(self, text, en):
        cues = [{"start": float(i * 10), "end": float(i * 10 + 2),
                 "text": t} for i, t in enumerate(en)]
        chunk = engine._video_chunks(cues, 100)[0]

        def fake_extract(video, t0, t1, out):
            pathlib.Path(out).write_bytes(b"x")
            return out

        with mock.patch.object(engine, "_extract_clip",
                               fake_extract), \
             mock.patch.object(engine, "_gemini_call",
                               return_value=reply(text)), \
             mock.patch.object(
                 engine, "_translate_batch",
                 return_value={1: "ပြန်ပြင်ထားတာ"}) as tb:
            out = engine._translate_video_chunk(
                "m", 0, chunk, cues, "SYS", "v.mp4", 0,
                engine._RateLimiter(3), threading.Semaphore(4))
        return out, tb

    def test_substantive_dash_repaired_not_dropped(self):
        out, tb = self.run_chunk(
            "1. ဟိုင်း\n2. —",
            ["hello there", "I never said that to you"])
        self.assertEqual(out[1], "ပြန်ပြင်ထားတာ")
        self.assertEqual(tb.call_args[0][1],
                         ["I never said that to you"])

    def test_filler_dash_audited_drop(self):
        out, tb = self.run_chunk("1. ဟိုင်း\n2. —",
                                 ["hello there", "uh huh"])
        self.assertEqual(out[1], "")
        tb.assert_not_called()


class CheckpointFpTest(unittest.TestCase):
    def test_cues_aligned_fp(self):
        cues = [{"start": 0, "end": 2, "text": "hi"}]
        obj = engine._cues_ckpt_obj(cues, 3600)
        self.assertTrue(engine._draft_ckpt_ok(obj, "cues"))
        obj2 = dict(obj, cues=[{"start": 0, "end": 2,
                                "text": "changed"}])
        self.assertFalse(engine._draft_ckpt_ok(obj2, "cues"))
        legacy = {"src_url": engine.SRC_URL, "segs": [{"x": 1}]}
        self.assertFalse(engine._draft_ckpt_ok(legacy, "aligned"))
        segs = [{"start": 0, "end": 2, "en": "hi", "my": "ဟိုင်း"}]
        self.assertTrue(engine._draft_ckpt_ok(
            engine._aligned_ckpt_obj(segs, 3600), "aligned"))

    def test_video_fp_covers_prompt_model_times(self):
        cues = [{"start": 0, "end": 2, "text": "hi"}]
        base = engine._cues_fingerprint(cues, "SYS", "m1")
        self.assertNotEqual(
            base, engine._cues_fingerprint(cues, "SYS2", "m1"))
        self.assertNotEqual(
            base, engine._cues_fingerprint(cues, "SYS", "m2"))
        moved = [{"start": 5, "end": 7, "text": "hi"}]
        self.assertNotEqual(
            base, engine._cues_fingerprint(moved, "SYS", "m1"))


class SilentDropTest(unittest.TestCase):
    def test_core_words_midpoint(self):
        words = [{"word": "edge", "start": 9.8, "end": 10.4},
                 {"word": "in", "start": 10.5, "end": 10.9},
                 {"word": "out", "start": 19.8, "end": 20.4}]
        got = engine._core_words(words, 0, 10, 20)
        self.assertEqual([w["word"] for w in got],
                         ["edge", "in"])  # straddler kept once

    def test_clean_segs_reports_drops(self):
        segs = [{"start": 0, "end": 2, "en": "a", "my": "က"},
                {"start": 0, "end": 2, "en": "a", "my": "က"},
                {"start": 3, "end": 5, "en": "b", "my": ""},
                {"start": 6, "end": 6.02, "en": "c", "my": "ဂ"},
                {"start": 6.03, "end": 8, "en": "d", "my": "ဃ"}]
        out = engine._clean_segs(segs)
        self.assertEqual([s["my"] for s in out], ["က", "ဃ"])

    def test_echo_speech_check(self):
        segs = [{"start": 0, "end": 2,
                 "en": "what brings you here today",
                 "my": "ဘာလာလုပ်တာလဲ"},
                {"start": 3, "end": 5,
                 "en": "what brings you here today",
                 "my": "ဘာလာလုပ်တာလဲ"}]
        out, _ = quality_gate(segs, speech=[(0, 2), (3, 5)],
                              weak=[(0, 2), (3, 5)])
        self.assertEqual(len(out), 2)      # real repeat kept
        out, _ = quality_gate(segs, speech=[(0, 2)],
                              weak=[(0, 2)])
        self.assertEqual(len(out), 1)      # no-speech echo drop

    def test_empty_my_block_vs_reported(self):
        segs = [{"start": 0, "end": 2, "en": "hello friend",
                 "my": ""}]
        _, r = quality_gate(segs)
        self.assertFalse(r["ok"])
        _, r = quality_gate(segs, empty_block=False)
        self.assertTrue(r["ok"])
        self.assertEqual(r["stats"]["empty_my"], 1)


class ProofreadTest(unittest.TestCase):
    def test_deterministic_and_flagged(self):
        fixed, flags = proofread_my_text("သေဌေးက လာတယ်")
        self.assertEqual(fixed, "သူဌေးက လာတယ်")
        _, flags = proofread_my_text("ဒါ ဖြစ်ပါတယ်")
        self.assertTrue(any("formal" in f for f in flags))
        # valid sequences must not flag
        _, flags = proofread_my_text("ကြောင့် လည်း ပဲ")
        self.assertEqual(flags, [])
        # spoken variants untouched
        fixed, _ = proofread_my_text("အကို ပီးပီ")
        self.assertEqual(fixed, "အကို ပီးပီ")


class CpsFlashTailTest(unittest.TestCase):
    def test_cps_flash_aggregate_block(self):
        bad = [{"start": i * 0.35, "end": i * 0.35 + 0.3,
                "en": "a very long sentence spoken here now",
                "my": "အရမ်းရှည်တဲ့စာကြောင်းကြီးတစ်ကြောင်းလုံး"}
               for i in range(3)]
        _, r = apply_timing_rules(bad)
        self.assertTrue(any("flash" in b for b in r["block"]))
        self.assertTrue(any("CPS" in b for b in r["block"]))
        # lone 0.9s split warns, does not block (fixed films)
        ok = [{"start": 0, "end": 0.9, "en": "I am right here",
               "my": "ငါ ဒီမှာပဲ"},
              {"start": 0.95, "end": 3, "en": "next line here",
               "my": "နောက်တစ်ကြောင်း"}]
        _, r = apply_timing_rules(ok)
        self.assertEqual(r["block"], [])

    def test_export_no_timing_fix(self):
        segs = [{"start": 0, "end": 0.3, "en": "wait for me",
                 "my": "စောင့်ပါဦး"},
                {"start": 5, "end": 7, "en": "next", "my": "နောက်"}]
        out, _ = apply_timing_rules(segs, fix_timing=False)
        self.assertEqual(out[0]["end"], 0.3)   # edits untouched
        out, _ = apply_timing_rules(segs, fix_timing=True)
        self.assertGreater(out[0]["end"], 0.3)

    def test_severe_timing_tail_blocks(self):
        speech = [(i * 10.0, i * 10.0 + 2) for i in range(40)]
        segs = [{"start": i * 10 + 0.19 + (1.5 if i % 10 == 0
                                           else 0),
                 "end": i * 10 + 2.5,
                 "en": f"unique line {i} here now",
                 "my": f"စာကြောင်း {i}"} for i in range(40)]
        _, r = quality_gate(segs, speech=speech)
        self.assertFalse(r["ok"])
        self.assertTrue(any("severe timing tail" in b
                            for b in r["block"]), r["block"])


class GateWiringTest(unittest.TestCase):
    def test_run_quality_gate_blocks_lag_and_proofread_fix(self):
        import copy, json
        fixed = json.load(open(
            "/home/hatch/workspace/asrcheck/tuck56/"
            "draft_segs_fixed.json"))
        lagged = copy.deepcopy(fixed)
        for i in range(300, 335):
            lagged[i]["my"] = fixed[i - 5]["my"]
        _, r = engine._run_quality_gate(lagged, where="test")
        self.assertFalse(r["ok"])
        self.assertTrue(any("lagged" in b for b in r["block"]),
                        r["block"])
        segs = [{"start": i * 4.0, "end": i * 4.0 + 2,
                 "en": f"unique dialogue {i} topic{i}",
                 "my": "သေဌေးက လာတယ်" if i == 0
                 else f"စာကြောင်း {i}"} for i in range(30)]
        out, r = engine._run_quality_gate(segs, where="test")
        self.assertIn("သူဌေး", out[0]["my"])   # draft fix
        out, r = engine._run_quality_gate(
            segs, allow_shift=False, where="test")
        self.assertIn("သေဌေး", out[0]["my"])   # export untouched


if __name__ == "__main__":
    unittest.main()
