"""CPU checks for the released inference commands and bundled scenes."""

import unittest
from pathlib import Path

import numpy as np
import yaml

from manifold4d import demo, generate
from scripts import export_demo_scene


ROOT = Path(__file__).resolve().parents[1]


class InferenceDefaultsTest(unittest.TestCase):
    def test_cli_defaults(self):
        scene = ["--scene_dir", "scene", "--trajectory", "trajectory.npz"]
        output = ["--checkpoint", "weights", "--output_dir", "out"]
        gen = generate.parse_args(scene + output)
        export = export_demo_scene.parse_args(scene + ["--out_dir", "bundle"])
        bundled = demo.parse_args(["--demo_dir", "bundle"] + output)

        for args in (gen, export, bundled):
            self.assertEqual(args.video_length, 49)
        for args in (gen, export):
            self.assertEqual((args.height, args.width), (384, 672))
            self.assertEqual(args.frame_sampling, "linspace")
            self.assertEqual(generate.fit_dimensions_to_area(
                args.height, args.width, 1080, 1920), (384, 672))
        for args in (gen, bundled):
            self.assertEqual(args.num_steps, 50)
            config = yaml.safe_load((ROOT / args.config).read_text())
            self.assertIsNone(args.guidance_scale)
            self.assertEqual(config["inference"]["guidance_scale"], 5.0)

    def test_bundled_inputs(self):
        for scene in ("snowboard", "woman-phone", "rabbit-basket"):
            with self.subTest(scene=scene):
                sample, text, _, meta = demo.load_demo_sample(ROOT / "assets/demo" / scene)
                self.assertIsNotNone(text)
                self.assertEqual((meta["video_length"], meta["height"], meta["width"]),
                                 (49, 384, 672))
                for key in ("src_video", "render_video"):
                    self.assertEqual(sample[key].shape, (3, 49, 384, 672))
                for key in ("render_mask", "render_motion", "src_motion"):
                    self.assertEqual(sample[key].shape, (1, 49, 384, 672))
                for key in ("src_c2ws", "tgt_c2ws"):
                    self.assertEqual(sample[key].shape, (49, 4, 4))
                ids = generate.select_frame_ids(meta["source_frames_total"], 49,
                                                meta["frame_sampling"], meta["frame_offset"])
                np.testing.assert_array_equal(meta["frame_ids"], ids)
                del sample
