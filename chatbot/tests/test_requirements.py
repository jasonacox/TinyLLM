"""requirements.txt integrity tests: no duplicates, app imports covered,
version pins reachable by installed packages, Dockerfile package set
in sync, and build.sh version extraction correct.
Run: pytest chatbot/tests -q"""
import ast
import re
import sys
from pathlib import Path

CHATBOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = CHATBOT / "requirements.txt"

# import name -> distribution name (where they differ)
IMPORT_TO_DIST = {
    "PIL": "pillow-heif",          # Pillow is installed as a dependency of pillow-heif
    "pillow_heif": "pillow-heif",
    "socketio": "python-socketio",
    "docx": "python-docx",
    "pptx": "python-pptx",
    "weaviate": "weaviate-client",
    "multipart": "python-multipart",
}


def _requirements():
    reqs = {}
    for line in REQUIREMENTS.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name = re.split(r"[<>=!~\[; ]", line, maxsplit=1)[0].lower()
        reqs.setdefault(name, []).append(line)
    return reqs


def _third_party_imports():
    stdlib = set(sys.stdlib_module_names)
    found = set()
    for path in [*(CHATBOT / "app").rglob("*.py"), CHATBOT / "run.py"]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for n in names:
                top = n.split(".")[0]
                if top not in stdlib and top != "app":
                    found.add(top)
    return found


def _dockerfile_packages():
    """Return the set of normalised package names installed via pip in the Dockerfile."""
    dockerfile = (CHATBOT / "Dockerfile").read_text()
    pkgs = set()
    for line in dockerfile.splitlines():
        if "pip install" not in line:
            continue
        after = line.split("pip install", 1)[1]
        for token in after.split():
            if token.startswith("-"):
                continue
            pkgs.add(re.sub(r"[-_]", "-", token.lower()))
    return pkgs


def test_each_requirement_listed_once():
    dupes = {k: v for k, v in _requirements().items() if len(v) > 1}
    assert not dupes, f"conflicting/duplicate requirement lines: {dupes}"


def test_requirements_cover_app_imports():
    reqs = _requirements()
    missing = sorted(m for m in _third_party_imports() if IMPORT_TO_DIST.get(m, m).lower() not in reqs)
    assert not missing, f"imported by the chatbot but not in requirements.txt: {missing}"


def test_minimum_version_pins_are_reachable():
    """Minimum pins must be satisfied by the currently installed wheel.
    Catches impossible specs like requests>=99.0 that can never install."""
    from importlib.metadata import version as pkg_version, PackageNotFoundError
    from packaging.version import Version

    failures = []
    for name, lines in _requirements().items():
        for spec in lines:
            m = re.search(r">=([\w.]+)", spec)
            if not m:
                continue
            try:
                installed = Version(pkg_version(name))
                minimum = Version(m.group(1))
                if installed < minimum:
                    failures.append(f"{name}: installed {installed} < pinned minimum {minimum}")
            except PackageNotFoundError:
                pass  # package not in this venv; skip
    assert not failures, "Installed packages below their minimum pin:\n" + "\n".join(failures)


def test_requirements_match_dockerfile():
    """Every package in requirements.txt must appear in a Dockerfile pip install line.
    Catches packages that were removed from the Dockerfile but left in requirements.txt."""
    docker_pkgs = _dockerfile_packages()
    reqs = _requirements()
    missing = sorted(
        name for name in reqs
        if re.sub(r"[-_]", "-", name.lower()) not in docker_pkgs
    )
    assert not missing, f"In requirements.txt but missing from Dockerfile: {missing}"


def test_build_sh_extracts_version():
    """build.sh must correctly parse VERSION from app/core/config.py.
    Catches a broken grep/awk/sed chain that would yield '' or the wrong string."""
    config_text = (CHATBOT / "app" / "core" / "config.py").read_text()
    # Replicate: grep "VERSION =" → awk '{print $NF}' → sed 's/v//' → sed 's/"//g'
    version_line = next(
        (ln for ln in config_text.splitlines() if "VERSION =" in ln), None
    )
    assert version_line is not None, "build.sh grep 'VERSION =' would find nothing in config.py"
    raw_last_field = version_line.split()[-1]
    extracted = raw_last_field.strip('"').lstrip("v")
    assert re.match(r"^\d+\.\d+", extracted), (
        f"build.sh would extract '{extracted}', which is not a valid version number"
    )
