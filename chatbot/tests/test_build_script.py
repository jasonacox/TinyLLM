"""build.sh must derive the image tag from a file that exists.
Run: pytest chatbot/tests -q"""
import re
from pathlib import Path

CHATBOT = Path(__file__).resolve().parent.parent
BUILD = CHATBOT / "build.sh"


def test_build_sh_reads_version_from_config():
    text = BUILD.read_text()
    assert "server.py" not in text, "build.sh still references the removed server.py"
    match = re.search(r'grep "VERSION =" ([\w./-]+)', text)
    assert match, "build.sh no longer greps a VERSION line"
    source = CHATBOT / match.group(1)
    assert source.is_file(), f"build.sh reads VERSION from missing {match.group(1)}"
    assert re.search(r'^VERSION\s*=', source.read_text(), re.M), (
        f"{match.group(1)} has no VERSION assignment"
    )
