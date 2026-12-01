import os
import unittest
from unittest.mock import patch

import numpy as np

from sfx_renderer import FXEffects
from vox_parser.classes.effects import PitchShift


class PitchShiftTests(unittest.TestCase):
    def setUp(self) -> None:
        self.renderer = FXEffects()
        self.effect = PitchShift(mix=100.0, semitones=-3.0)
        self.audio = np.full((128, 2), 0.125, dtype=np.float32)

    def test_uses_librosa_by_default(self) -> None:
        wet = -self.audio
        with patch.dict(os.environ, clear=True):
            with patch.object(self.renderer, "_apply_librosa_pitch_shift", return_value=wet) as librosa:
                rendered = self.renderer._apply_pitch_shift(self.effect, self.audio)

        librosa.assert_called_once_with(self.effect, self.audio, -3.0)
        self.assertIs(rendered, wet)

    def test_builtin_fallback_matches_explicit_selection(self) -> None:
        with patch.object(self.renderer, "_apply_librosa_pitch_shift", return_value=None) as librosa:
            with patch.dict(os.environ, SDVX_PITCH_SHIFT_BACKEND="librosa"):
                fallback = self.renderer._apply_pitch_shift(self.effect, self.audio)
            with patch.dict(os.environ, SDVX_PITCH_SHIFT_BACKEND="builtin"):
                builtin = self.renderer._apply_pitch_shift(self.effect, self.audio)

        librosa.assert_called_once()
        self.assertEqual(builtin.shape, self.audio.shape)
        self.assertTrue(np.isfinite(builtin).all())
        np.testing.assert_array_equal(fallback, builtin)
