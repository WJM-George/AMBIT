"""Offline tests for spatial decoding. No model weights or GPU required."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from ambit.geometry import AngleReadout, select_angle
from ambit.spatial import decode_foa
from ambit.time_frequency import steer
from ambit.infer import build_parser
from ambit.audio import InferenceResult, read_foa

RATE = 44100


def source(az, start=0.0, end=1.0):
    pos = dict(azimuth_deg=float(az), elevation_deg=0.0, distance_m=3.0)
    return dict(
        trajectory=dict(type="static", position=pos), activity=dict(onset_sec=start, offset_sec=end)
    )


def waves(angles):
    time = np.arange(RATE) / RATE
    tones = [np.sin(2 * np.pi * f * time) for f in (410, 2730)]
    x = np.zeros((4, RATE))
    for tone, az in zip(tones, angles):
        a = np.deg2rad(az)
        x += np.array([1.0, np.sin(a), 0.0, np.cos(a)])[:, None] * tone
    return (x * 0.15).astype(np.float32), tones


class DecoderTests(unittest.TestCase):
    def test_two_directions(self):
        x, tones = waves([-50, 50])
        p = dict(sources=[source(-50), source(50)])
        q = dict(sources=[source(-25), source(25)])
        b, info = decode_foa(x, p, q)

        def measure(y):
            samples = slice(RATE // 4, -RATE // 4)
            corr = np.stack(tones)[:, samples] @ y[:, samples].T
            return np.rad2deg(np.arctan2(corr[:, 1], corr[:, 3]))

        self.assertLess(max(abs(measure(b) - [-25, 25])), 1.5)
        self.assertGreater(min(abs(measure(x) - [-25, 25])), 15)
        self.assertGreater(info["overlap_frames"], 0)
        self.assertEqual(x[0].tobytes(), b[0].tobytes())

    def test_shared_cli(self):
        for name in ("generate", "edit"):
            args = [name, "--bundle", "x", "--output", "out.wav", "--prompt", "one"]
            if name == "edit":
                args.extend(["--source", "sample.wav"])
            parsed = build_parser().parse_args(args)
            self.assertEqual(parsed.command, name)
            self.assertNotIn("spatial_decoding", vars(parsed))

    def test_paired_output(self):
        x, _ = waves([10])
        p = dict(sources=[source(10)])
        q = dict(sources=[source(30)])
        with tempfile.TemporaryDirectory() as temp:
            for task, src in (("generation", None), ("editing", x)):
                a, m = decode_foa(x, p, q, source=src)
                self.assertEqual(m["method"], "steering")
                self.assertEqual(m["angle_proposal"], q)
                self.assertEqual(m["input_available"], src is not None)
                self.assertEqual(x[0].tobytes(), a[0].tobytes())
                if src is not None:
                    self.assertLess(abs(a - x).max(), 2e-6)
                else:
                    self.assertGreater(abs(a - x).max(), 0.01)
                obj = InferenceResult(a, p, task, "example", 42, m)
                w, j = obj.save(Path(temp) / (task + ".wav"))
                self.assertEqual(json.loads(j.read_text())["spatial_decoder"], m)
                self.assertTrue(np.array_equal(read_foa(w), a))

    def test_boundaries(self):
        x, _ = waves([10, -90])
        p = dict(sources=[source(10, 0, 0.5), source(-90, 0.5, 1)])
        a, m = decode_foa(x, p, p)
        self.assertEqual(m["overlap_frames"], 0)
        self.assertTrue(np.array_equal(a, steer(x, p, p, RATE, spectral=False)[0]))
        q = copy.deepcopy(p)
        q["sources"][0]["activity"]["offset_sec"] = 0.2
        with self.assertRaises(ValueError):
            decode_foa(x, p, q)
        for n in (1, 1023, 1024, 2048, 6501):
            z = np.zeros((4, n), dtype=np.float32)
            p = dict(sources=[source(10), source(-90)])
            y, _ = decode_foa(z, p, p, source=z)
            self.assertTrue(np.array_equal(y, z))

    def test_angle_posterior(self):
        v = np.full(360, -20.0)
        v[[358, 359, 0, 1]] = 2
        self.assertIn(select_angle(v, azimuth=True), (0, 1, 358, 359))
        v[85] = 35
        self.assertEqual(select_angle(v, azimuth=True), 85)
        with self.assertRaises(ValueError):
            select_angle(v[:-1], azimuth=True)
        with self.assertRaises(ValueError):
            select_angle(v * np.nan, azimuth=True)
        import torch
        from types import SimpleNamespace

        c = SimpleNamespace(
            token_to_id={"<azimuth_bin>": 1, "<elevation_bin>": 2},
            azimuth_ids=range(3, 363),
            elevation_ids=range(363, 544),
        )
        a = AngleReadout(c)
        logits = torch.full((544,), -40.0)
        logits[3:6] = torch.tensor([3., 2.9, 2.8])
        prefix = [1]
        a.collect(prefix, list(c.azimuth_ids), logits, 3)
        original = prefix + [3]
        self.assertEqual(a.apply(original), [1, 4])
        self.assertEqual(original, [1, 3])
        with self.assertRaises(RuntimeError):
            a.collect([1], list(c.azimuth_ids), torch.arange(544), 121)


if __name__ == "__main__":
    unittest.main()
