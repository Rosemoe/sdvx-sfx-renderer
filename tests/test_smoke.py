import unittest
from pathlib import Path

import numpy as np

from sfx_renderer import FXEffects
from sfx_renderer.renderer import DEFAULT_CLICK_PATH, DEFAULT_KNOB_PATH, DEFAULT_SHOT_DIR
from vox_parser import parse_vox


class SmokeTests(unittest.TestCase):
    def test_parse_and_render_minimal_chart(self) -> None:
        chart = parse_vox(Path(__file__).with_name("minimal.vox"))
        self.assertEqual(chart.format_version, 12)

        audio = np.full((128, 2), 0.125, dtype=np.float32)
        rendered, events = FXEffects().render_chart(chart, audio)
        np.testing.assert_array_equal(rendered, audio)
        self.assertEqual(events, [])

    def test_audio_resources_exist(self) -> None:
        resources = [DEFAULT_CLICK_PATH, DEFAULT_KNOB_PATH]
        resources.extend(DEFAULT_SHOT_DIR / f"{number}.wav" for number in range(1, 15))
        for path in resources:
            with self.subTest(path=path):
                self.assertTrue(path.is_file())
