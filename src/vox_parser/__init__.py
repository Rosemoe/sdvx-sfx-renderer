"""Convenience API for parsing SOUND VOLTEX VOX charts."""
from io import StringIO
from pathlib import Path

from .classes.chart import ChartInfo
from .parser.vox import VOXParser

__all__ = ["parse_vox"]


def parse_vox(path: str | Path, *, parse_original_vols: bool = False) -> ChartInfo:
    """Parse a UTF-8 or Windows Shift-JIS (CP932) VOX chart."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="cp932")
    return VOXParser(parse_original_vols=parse_original_vols).parse(StringIO(text))
