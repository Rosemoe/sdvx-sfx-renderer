import unittest
from decimal import Decimal
from fractions import Fraction
from io import StringIO

from vox_parser.classes.time import TimePoint
from vox_parser.parser.vox import VOXParser


class BeatResolutionTests(unittest.TestCase):
    def test_omitted_resolution_uses_48_ticks_per_quarter(self) -> None:
        chart = VOXParser().parse(StringIO("#TRACK2\n001,02,24\t48\t2\n#END\n"))
        timepoint = TimePoint(1, 3, 8)
        note = chart.note_data.fx_l[timepoint]

        self.assertIsNone(chart.beat_resolution)
        self.assertEqual(chart.ticks_per_quarter, 48)
        self.assertEqual(note.duration, Fraction(1, 4))
        self.assertEqual(note.duration_as_tick(), 48)
        self.assertEqual(chart.timepoint_to_vox(timepoint), "001,02,24")

    def test_custom_resolution_applies_to_timed_sections_and_durations(self) -> None:
        chart = VOXParser().parse(StringIO(
            "#FORMAT VERSION\n12\n#END\n"
            "#BEAT INFO\n001,01,00\t3\t4\n002,01,00\t4\t4\n#END\n"
            "#BPM INFO\n001,01,00\t120.0\t4\n002,01,00\t240.0\t4\n#END\n"
            "#END POSITION\n002,02,00\n#END\n"
            "#TRACK2\n001,03,240\t480\t2\n#END\n"
            "#TRACK3\n001,03,240\t480\t0\n#END\n"
            "#TRACK AUTO TAB\n001,03,240\t480\t2\n#END\n"
            "#LYRIC INFO\n001,03,240\t480\ttext\n#END\n"
            "#POSTEFFECT\n"
            "001,03,240\t0\t480\tEffect\t0\t0\tProperty\t0.0f\t1.0f\n"
            "100ms\t0\t250ms\tEffect\t0\t0\tProperty\t0.0f\t1.0f\n#END\n"
            "#BEAT RESOLUTION\n  +480\n#END\n"
        ))
        start = TimePoint(1, 5, 8)
        end = TimePoint(2, 1, 8)
        duration = Fraction(1, 4)
        self.assertEqual(chart.beat_resolution, 480)
        self.assertEqual(chart.timepoint_to_vox(start), "001,03,240")
        self.assertEqual(chart.timepoint_to_vox(end), "002,01,240")
        for note in (chart.note_data.bt_a[start], chart.note_data.fx_l[start]):
            self.assertEqual(note.duration, duration)
            self.assertEqual(note.duration_as_tick(), 480)
        self.assertEqual(chart.autotab_infos[start].duration, duration)
        self.assertEqual(chart.lyrics[start].duration, duration)
        self.assertEqual(chart.post_effect_infos[0].start, start)
        self.assertEqual(chart.post_effect_infos[0].duration, duration)
        self.assertEqual(chart.post_effect_infos[1].start, 100)
        self.assertEqual(chart.post_effect_infos[1].duration, 250)

        self.assertEqual(chart.add_duration(start, 480), end)
        self.assertEqual(chart.add_duration(start, duration), end)
        self.assertEqual(chart.get_distance(start, end), duration)
        chart._calculate_bpm_durations(TimePoint(3))
        self.assertEqual(chart._get_elapsed_time(start), Decimal("1.25"))
        self.assertEqual(chart._get_elapsed_time(end), Decimal("1.625"))

    def test_invalid_resolution_keeps_default_and_warns(self) -> None:
        with self.assertLogs("vox_parser.parser.vox", level="WARNING") as warnings:
            chart = VOXParser().parse(StringIO("#BEAT RESOLUTION\n0\n#END\n"))

        self.assertEqual(chart.ticks_per_quarter, 48)
        self.assertIn("unrecognized line at line 2", warnings.output[0])

    def test_count_length_uses_integer_division(self) -> None:
        chart = VOXParser().parse(StringIO(
            "#BEAT RESOLUTION\n5\n#END\n"
            "#BEAT INFO\n001,01,00\t3\t8\n#END\n"
            "#TRACK2\n001,03,01\t1\t2\n#END\n"
        ))
        self.assertEqual(chart.ticks_per_count(1), 2)
        (start,) = chart.note_data.fx_l
        self.assertEqual(start, TimePoint(1, 1, 4))
        self.assertEqual(chart.timepoint_to_vox(start), "001,03,01")
        self.assertEqual(chart.add_duration(start, 1), TimePoint(2))
        self.assertEqual(chart.timepoint_to_fraction(TimePoint(2)), Fraction(3, 10))
