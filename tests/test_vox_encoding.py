import tempfile
import unittest
from pathlib import Path

from vox_parser import parse_vox
from vox_parser.classes.time import TimePoint


class VoxEncodingTests(unittest.TestCase):
    def test_lyrics_in_supported_encodings(self) -> None:
        lyrics = "\u65e5\u672c\u8a9e"
        cases = (
            ("utf-8", lyrics),
            ("utf-8-sig", lyrics),
            ("shift_jis", lyrics),
            ("cp932", lyrics + "\u2460"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chart.vox"
            for encoding, text in cases:
                with self.subTest(encoding=encoding):
                    vox = f"#FORMAT VERSION\r\n12\r\n#END\r\n#LYRIC INFO\r\n001,01,00\t48\t{text}\r\n#END\r\n"
                    path.write_bytes(vox.encode(encoding))

                    chart = parse_vox(path)
                    self.assertEqual(chart.format_version, 12)
                    self.assertEqual(chart.lyrics[TimePoint()].text, text)

    def test_invalid_bytes_are_not_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chart.vox"
            path.write_bytes(b"#FORMAT VERSION\n12\n#END\n\x81")

            with self.assertRaises(UnicodeDecodeError):
                parse_vox(path)
