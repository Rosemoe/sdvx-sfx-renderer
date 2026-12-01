import unittest
from decimal import Decimal
from io import StringIO

from sfx_renderer import FXEffects
from vox_parser.classes.time import TimePoint, TimeSignature
from vox_parser.parser.vox import VOXParser


class BpmTimingTests(unittest.TestCase):
    def test_elapsed_time_is_independent_of_input_and_query_order(self) -> None:
        chart = VOXParser().parse(StringIO(
            "#BPM INFO\n003,01,00\t60.0\t4\n001,01,00\t120.0\t4\n002,01,00\t240.0\t4\n#END\n"
        ))
        self.assertEqual(chart.get_bpm(TimePoint(2)), Decimal("240"))

        for point, seconds in (
            (TimePoint(4), "7"),
            (TimePoint(1, 1, 2), "1"),
            (TimePoint(3), "3"),
            (TimePoint(2, 1, 2), "2.5"),
            (TimePoint(), "0"),
            (TimePoint(4), "7"),
        ):
            with self.subTest(point=point):
                self.assertEqual(chart.get_elapsed_time(point), Decimal(seconds))

    def test_elapsed_time_uses_updated_bpm_and_meter(self) -> None:
        chart = VOXParser().parse(StringIO("#BPM INFO\n002,01,00\t240.0\t4\n#END\n"))
        self.assertEqual(chart.get_elapsed_time(TimePoint(3)), Decimal("3"))

        chart.bpms[TimePoint(2)] = Decimal("60")
        self.assertEqual(chart.get_elapsed_time(TimePoint(3)), Decimal("6"))

        chart.timesigs[TimePoint()] = TimeSignature(3, 4)
        self.assertEqual(chart.get_elapsed_time(TimePoint(3)), Decimal("4.5"))

    def test_renderer_uses_chart_time_for_a_hold_crossing_a_bpm_change(self) -> None:
        chart = VOXParser().parse(StringIO(
            "#BPM INFO\n001,01,00\t120.0\t4\n002,01,00\t240.0\t4\n#END\n"
            "#TRACK2\n001,04,00\t96\t2\n#END\n"
        ))
        events = FXEffects()._collect_events(chart, 120000, 0.0)
        self.assertEqual(len(events), 2)
        for event in events:
            self.assertEqual(event.start_sample, 66150)
            self.assertEqual(event.end_sample, 99225)
            self.assertEqual(event.bpm, 120.0)
