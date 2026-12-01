import unittest
from io import StringIO

from vox_parser.classes.time import TimePoint
from vox_parser.parser.vox import VOXParser


class SPControllerTests(unittest.TestCase):
    def test_hash_rows_do_not_end_either_controller_section(self) -> None:
        with self.assertNoLogs("vox_parser.parser.vox", level="WARNING"):
            chart = VOXParser().parse(StringIO(
                "#SPCONTROLER\n"
                "001,01,00\tFirst\t0\t0\t0\t0\t0\t0\n"
                "#334,01,00\tHudY\t2\t2\t-800.00\t0.00\t0.00\t0.00\n"
                "#BEAT RESOLUTION\n"
                "001,02,24\tLast\t0\t0\t0\t0\t0\t0\n"
                "#END\n"
                "#LOCKED_SPCONTROLER\n"
                "#334,01,00\tSpecialN\t0\t0\tSIDE\t1\t0\t0\n"
                "002,01,00\tLocked\t0\t0\t0\t0\t0\t0\n"
                "#END // end of controller records\n"
                "#TRACK3\n002,01,00\t0\t0\n#END\n"
            ))

        self.assertIsNone(chart.beat_resolution)
        self.assertEqual([item.sp_type for item in chart.spcontroller_data.entries], ["First", "Last"])
        self.assertEqual(chart.spcontroller_data.entries[-1].timepoint, TimePoint(1, 3, 8))
        self.assertEqual([item.sp_type for item in chart.locked_spcontroller_data.entries], ["Locked"])
        self.assertIn(TimePoint(2), chart.note_data.bt_a)
