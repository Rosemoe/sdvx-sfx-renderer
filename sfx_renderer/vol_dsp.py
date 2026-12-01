"""DSP implementations for VOL laser filters and knob sounds."""
from __future__ import annotations

import math
import os
import sys
from collections.abc import Iterator
from decimal import Decimal

import numpy as np
from scipy import signal

from vox_parser.classes.chart import ChartInfo
from vox_parser.classes.effects import Bitcrush, Effect, HighpassFilter, LowpassFilter
from vox_parser.classes.enums import FILTER_TYPE_PARAM_ASSIGN, EasingType, NoteType, SegmentFlag

from ._directsound import open_param_eq
from .audio import clamp, overlay_audio
from .filters import FilterDSP
from .vol_peaking import get_peak_parameters, get_peak_playback_gain

_clamp = clamp

DEFAULT_LASER_PEAK_DELAY_MS = 80.0
LASER_FILTER_UPDATE_HZ = 60.0
VOL_FILTER_BLOCK_SIZE = 512

class VolDSP(FilterDSP):
    def _render_vol_effects(
        self,
        chart: ChartInfo,
        output: np.ndarray,
        *,
        offset_ms: float,
        laser_peak_delay_ms: float = DEFAULT_LASER_PEAK_DELAY_MS,
    ) -> None:
        if not math.isfinite(laser_peak_delay_ms) or laser_peak_delay_ms < 0:
            raise ValueError("Laser Peak delay must be a finite, nonnegative number.")
        delay_samples = round(laser_peak_delay_ms * self.sample_rate / 1000.0)
        offset_seconds = Decimal(str(offset_ms)) / Decimal(1000)
        # Keep pre-roll positions that a delayed Peak can use after the audio starts.
        history_samples = min(delay_samples, max(0, -round(float(offset_seconds) * self.sample_rate)))
        timeline_length = len(output) + history_samples
        laser_value = np.zeros(timeline_length, dtype=np.float32)
        laser_filter = np.full(timeline_length, -1, dtype=np.int16)

        for note_type, vol_dict in ((NoteType.VOL_L, chart.note_data.vol_l), (NoteType.VOL_R, chart.note_data.vol_r)):
            points = sorted(vol_dict.items())
            for (time_i, vol_i), (time_f, vol_f) in zip(points, points[1:]):
                if SegmentFlag.END in vol_i.point_type or vol_i.filter_index == FILTER_TYPE_PARAM_ASSIGN:
                    continue

                start_time = chart._get_elapsed_time(time_i) + offset_seconds
                end_time = chart._get_elapsed_time(time_f) + offset_seconds
                start_sample = int(round(float(start_time) * self.sample_rate)) + history_samples
                end_sample = int(round(float(end_time) * self.sample_rate)) + history_samples
                if end_sample <= start_sample:
                    continue

                clip_start = max(0, start_sample)
                clip_end = min(timeline_length, end_sample)
                if clip_end <= clip_start:
                    continue

                full_count = end_sample - start_sample
                sample_offset = clip_start - start_sample
                count = clip_end - clip_start
                phase = (np.arange(sample_offset, sample_offset + count, dtype=np.float32) / max(full_count, 1))
                phase = self._apply_laser_easing(phase, vol_i.ease_type)
                lane_curve = float(vol_i.end) + (float(vol_f.start) - float(vol_i.end)) * phase
                value_curve = self._laser_value_for_lane(note_type, lane_curve)

                current = laser_value[clip_start:clip_end]
                update_mask = value_curve > current
                if np.any(update_mask):
                    current[update_mask] = value_curve[update_mask]
                    filter_view = laser_filter[clip_start:clip_end]
                    filter_view[update_mask] = vol_i.filter_index

        active = laser_filter >= 0
        if not np.any(active):
            return

        edges = np.flatnonzero(
            np.r_[True, (active[1:] != active[:-1]) | (laser_filter[1:] != laser_filter[:-1]), True]
        )
        rendered_ranges = 0
        delayed_peaks: list[tuple[slice, np.ndarray]] = []
        for start, end in zip(edges[:-1], edges[1:]):
            if not active[start]:
                continue
            filter_index = int(laser_filter[start])
            filter_effect = self._get_laser_filter(chart, filter_index)
            if delay_samples and filter_effect is None:
                peak_start = start - history_samples + delay_samples
                peak_end = min(len(output), end - history_samples + delay_samples)
                if peak_start < peak_end:
                    delayed_peaks.append((slice(peak_start, peak_end), laser_value[start:start + peak_end - peak_start]))
                continue

            start = max(start, history_samples)
            if start >= end:
                continue
            span = slice(start - history_samples, end - history_samples)
            output[span] = self._apply_laser_filter(
                output[span],
                laser_value[start:end],
                filter_effect,
            )
            rendered_ranges += 1

        # Live Peak EQ also acts on audio already rendered with LPF/HPF/BitCrush.
        for span, values in delayed_peaks:
            output[span] = self._apply_laser_peaking_filter(output[span], values)
            rendered_ranges += 1

        if os.environ.get("SDVX_FX_DEBUG"):
            print(f"VOL laser filter ranges: {rendered_ranges}")

    def _apply_laser_easing(self, phase: np.ndarray, ease_type: EasingType) -> np.ndarray:
        phase = np.clip(phase, 0.0, 1.0)
        if ease_type == EasingType.EASE_IN_SINE:
            return np.sin(phase * np.pi / 2).astype(np.float32)
        if ease_type == EasingType.EASE_OUT_SINE:
            return (np.sin((phase - 1.0) * np.pi / 2) + 1.0).astype(np.float32)
        return phase

    def _laser_value_for_lane(self, note_type: NoteType, lane_curve: np.ndarray) -> np.ndarray:
        if note_type == NoteType.VOL_R:
            return (1.0 - lane_curve).astype(np.float32)
        return lane_curve.astype(np.float32)

    def _get_laser_filter(self, chart: ChartInfo, filter_index: int) -> Effect | None:
        index = filter_index - 1
        if 0 <= index < len(chart.filter_list):
            return chart.filter_list[index]
        return None

    def _apply_laser_filter(
        self,
        segment: np.ndarray,
        values: np.ndarray,
        filter_effect: Effect | None,
    ) -> np.ndarray:
        if isinstance(filter_effect, LowpassFilter):
            return self._apply_laser_pass_filter(segment, values, filter_effect)
        if isinstance(filter_effect, HighpassFilter):
            return self._apply_laser_pass_filter(segment, values, filter_effect)
        if isinstance(filter_effect, Bitcrush):
            return self._apply_laser_bitcrusher(segment, values)
        return self._apply_laser_peaking_filter(segment, values)

    def _apply_laser_peaking_filter(self, segment: np.ndarray, values: np.ndarray) -> np.ndarray:
        if len(segment) == 0:
            return segment.copy()

        if sys.platform == "win32":
            wet = np.array(segment, dtype=np.float32, order="C", copy=True)
            channels = wet.shape[1] if wet.ndim == 2 else 1
            try:
                with open_param_eq(self.sample_rate, channels) as process:
                    for span, position in self._laser_peak_blocks(values):
                        process(wet[span], *get_peak_parameters(position))
                        wet[span] *= get_peak_playback_gain(position)
                return wet.astype(segment.dtype, copy=False)
            except OSError as error:
                if os.environ.get("SDVX_FX_DEBUG"):
                    print(f"Laser Peak: falling back to biquad ({error})")

        return self._apply_laser_peak_biquad(segment, values)

    def _laser_peak_blocks(self, values: np.ndarray) -> Iterator[tuple[slice, float]]:
        block_size = max(1, round(self.sample_rate / LASER_FILTER_UPDATE_HZ))
        for start in range(0, len(values), block_size):
            end = min(start + block_size, len(values))
            yield slice(start, end), float(values[(start + end - 1) // 2]) * 127.0

    def _apply_laser_peak_biquad(self, segment: np.ndarray, values: np.ndarray) -> np.ndarray:
        wet = np.empty_like(segment)
        x2, x1 = np.zeros((2, *segment.shape[1:]), dtype=np.float64)
        y2, y1 = np.zeros_like(x2), np.zeros_like(x1)
        for span, position in self._laser_peak_blocks(values):
            frequency, bandwidth, gain_db = get_peak_parameters(position)
            block = segment[span].astype(np.float64, copy=False)
            if gain_db == 0.0:
                filtered = block
            else:
                b, a = self._biquad_peaking(
                    min(frequency, self.sample_rate / 3.0),
                    bandwidth_octaves=bandwidth / 12.0,
                    gain_db=gain_db,
                )
                # Rebuild the delay registers from unscaled history when the EQ changes.
                z1 = b[2] * x1 - a[2] * y1
                z0 = b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
                filtered, _ = signal.lfilter(b, a, block, axis=0, zi=np.stack((z0, z1)))

            if len(block) >= 2:
                x2, x1 = block[-2:]
                y2, y1 = filtered[-2:]
            else:
                x2, x1 = x1, block[-1]
                y2, y1 = y1, filtered[-1]
            wet[span] = filtered * get_peak_playback_gain(position)
        return wet

    def _apply_laser_pass_filter(
        self,
        segment: np.ndarray,
        values: np.ndarray,
        filter_effect: LowpassFilter | HighpassFilter,
    ) -> np.ndarray:
        if len(segment) == 0:
            return segment.copy()

        channels = segment.shape[1]
        wet = np.empty_like(segment)
        input_history = np.zeros((channels, 2), dtype=np.float64)
        output_history = np.zeros((channels, 2), dtype=np.float64)
        block_size = VOL_FILTER_BLOCK_SIZE

        for start in range(0, len(segment), block_size):
            end = min(start + block_size, len(segment))
            t = float(values[(start + end - 1) // 2])
            if isinstance(filter_effect, LowpassFilter):
                freq = self._geom_lerp(filter_effect.cutoff, filter_effect.vol_cutoff_bound, 1.0 - t)
                b, a = self._biquad_pass(freq, q=max(filter_effect.q, 0.1), filter_type="lowpass")
            else:
                freq = self._geom_lerp(filter_effect.cutoff, filter_effect.vol_cutoff_bound, t)
                b, a = self._biquad_pass(freq, q=max(filter_effect.q, 0.1), filter_type="highpass")

            block = segment[start:end].astype(np.float64, copy=False)
            filtered = np.empty_like(block)
            for channel in range(channels):
                zi = signal.lfiltic(
                    b,
                    a,
                    output_history[channel],
                    input_history[channel],
                )
                filtered[:, channel], _ = signal.lfilter(
                    b,
                    a,
                    block[:, channel],
                    zi=zi,
                )

            if len(block) >= 2:
                input_history[:, 0] = block[-1]
                input_history[:, 1] = block[-2]
                output_history[:, 0] = filtered[-1]
                output_history[:, 1] = filtered[-2]
            else:
                input_history[:, 1] = input_history[:, 0]
                input_history[:, 0] = block[-1]
                output_history[:, 1] = output_history[:, 0]
                output_history[:, 0] = filtered[-1]

            wet[start:end] = filtered
        return wet

    @staticmethod
    def _bitcrush_amount_for_value(value: float) -> int:
        return int(_clamp(round(1.0 + _clamp(value, 0.0, 1.0) * 29.0), 1, 30))

    def _apply_laser_bitcrusher(self, segment: np.ndarray, values: np.ndarray) -> np.ndarray:
        wet = segment.copy()
        block_size = VOL_FILTER_BLOCK_SIZE
        for start in range(0, len(segment), block_size):
            end = min(start + block_size, len(segment))
            v = float(values[(start + end - 1) // 2])
            hold = self._bitcrush_amount_for_value(v)
            for sample in range(start, end, hold):
                wet[sample : min(sample + hold, end)] = wet[sample]
        return wet

    def _render_knob_sounds(
        self,
        chart: ChartInfo,
        output: np.ndarray,
        knob_audio: np.ndarray,
        *,
        offset_ms: float,
        volume: float,
    ) -> None:
        offset_seconds = Decimal(str(offset_ms)) / Decimal(1000)
        for note_type, timepoint, vol in sorted(chart.note_data.iter_vols(), key=lambda item: item[1]):
            if not self._is_vol_slam(vol.start, vol.end):
                continue
            start = chart._get_elapsed_time(timepoint) + offset_seconds
            start_sample = int(round(float(start) * self.sample_rate))
            if os.environ.get("SDVX_FX_DEBUG"):
                print(
                    "Knob event: "
                    f"{note_type} {chart.timepoint_to_vox(timepoint)} "
                    f"start={float(vol.start):.6f} "
                    f"end={float(vol.end):.6f} "
                    f"start_sample={start_sample}"
                )
            self._overlay_audio(output, knob_audio, start_sample, volume)

    def _is_vol_slam(self, start, end) -> bool:
        return float(start) != float(end)

    def _overlay_audio(self, output: np.ndarray, overlay: np.ndarray, start_sample: int, volume: float) -> None:
        overlay_audio(output, overlay, start_sample, volume)

