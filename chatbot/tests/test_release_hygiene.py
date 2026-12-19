"""Release hygiene — static checks of .github/ (workflows, Dependabot) and tests/requirements-test.txt.
Categories: unit, security, performance, retry, integration, functional, frame.
Run: pytest chatbot/tests -q   (offline; nothing here starts a workflow or touches a registry)."""
import ast
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
CHATBOT = TESTS.parent
REPO = CHATBOT.parent
WORKFLOWS = sorted((REPO / ".github" / "workflows").glob("*.yml"))
REQS = TESTS / "requirements-test.txt"

UNPINNED_OK = set()                                   # documented exceptions to SHA pinning: none
PINNED = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}\s+#\s*v\d+(\.\d+)*$")
SECRET_OK = re.compile(r"^\s*(username|password): \$\{\{ secrets\.\w+ \}\}$|secrets\.\w+ != ''")
DIST_FOR = {"yaml": "pyyaml", "PIL": "pillow", "bs4": "beautifulsoup4", "socketio": "python-socketio",
            "weaviate": "weaviate-client", "pillow_heif": "pillow-heif", "multipart": "python-multipart"}


# ── the checker ─────────────────────────────────────────────────────────────
def run_blocks(text):
    """Shell scripts of every `run:` key, found by indentation so it works without a YAML parser."""
    blocks, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        m = re.match(r"^(\s*)(?:- )?run:\s*(.*)$", lines[i]); i += 1
        if not m:
            continue
        if m.group(2)[:1] not in ("|", ">"):
            blocks.append(m.group(2)); continue
        indent, body = len(m.group(1)), []
        while i < len(lines) and (not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > indent):
            body.append(lines[i]); i += 1
        blocks.append("\n".join(body))
    return blocks


def findings(text):
    """Problems in one workflow file as a list of strings. Never raises on odd input."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        code = line.split(" #")[0]
        m = re.match(r"^\s*(?:- )?uses:\s*(\S.*)$", line)
        if m and not (m.group(1).startswith("./") or m.group(1).split("@")[0] in UNPINNED_OK or PINNED.match(m.group(1))):
            out.append(f"line {n}: action not pinned to a full commit SHA with a version comment: {m.group(1)}")
        if "pull_request_target" in code:
            out.append(f"line {n}: pull_request_target runs untrusted code with secrets")
        if "secrets." in code and not SECRET_OK.search(code):
            out.append(f"line {n}: secret used outside a login `with:` or an emptiness check")
        if re.search(r"permissions:\s*write-all|\bset -x\b", code):
            out.append(f"line {n}: write-all permissions or shell tracing")
    for script in run_blocks(text):
        if "${{" in script:                           # covers github.event.*, head_ref, secrets.*: pass them via env:
            out.append(f"expression interpolated into a run: script (script injection): {script.strip()[:60]}")
    return out


def requirements(text):
    """Lower-cased distribution names in a requirements file; raises ValueError on a line it cannot parse."""
    names = set()
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*((==|>=|<=|~=|!=|<|>)\s*[\w.*]+\s*,?\s*)*$", line)
        if not m:
            raise ValueError(f"unparseable requirement: {line!r}")
        names.add(m.group(1).lower().replace("_", "-"))
    return names


def third_party_imports(source):
    """Top-level module names a test file needs that are neither stdlib nor ours, including importorskip() names."""
    mods = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            mods.add(node.module)
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "importorskip":
            mods.update(a.value for a in node.args[:1] if isinstance(a, ast.Constant))
        elif isinstance(node, ast.For) and "importorskip" in ast.dump(node) and isinstance(node.iter, (ast.Tuple, ast.List)):
            mods.update(e.value for e in node.iter.elts if isinstance(e, ast.Constant))
    local = {"app", "conftest"} | {p.stem for p in TESTS.glob("*.py")}
    return {m.split(".")[0] for m in mods} - set(sys.stdlib_module_names) - local


def load_yaml(path):
    yaml = pytest.importorskip("yaml")                # in requirements-test.txt; skip (not fail) without it
    doc = yaml.safe_load(path.read_text())
    if True in doc:                                   # YAML 1.1 reads the key `on` as boolean true
        doc["on"] = doc.pop(True)
    return doc


# ── unit ────────────────────────────────────────────────────────────────────
def test_checker_accepts_pinned_and_local_actions_and_empty_input():
    assert not findings("")
    assert not findings("      - uses: actions/checkout@" + "a" * 40 + " # v4.2.2\n      - uses: ./local/action\n")


@pytest.mark.parametrize("ref", ["v4", "main", "a" * 39, "a" * 40, "A" * 40 + " # v4"])
def test_checker_rejects_tags_branches_short_shas_and_missing_version_comment(ref):
    assert len(findings(f"      - uses: actions/checkout@{ref}\n")) == 1


def test_run_blocks_finds_inline_and_multiline_scripts():
    text = "steps:\n  - run: echo one\n  - name: x\n    run: |\n      echo two\n\n      echo three\n  - uses: a/b@v1\n"
    assert [b.split() for b in run_blocks(text)] == [["echo", "one"], ["echo", "two", "echo", "three"]]


def test_requirements_parser_edge_cases():
    assert requirements("# c\n\nPyYAML\npillow_heif>=1.0,<2  # why\nx==1.*\n") == {"pyyaml", "pillow-heif", "x"}
    for bad in ("-r other.txt", "git+https://example.invalid/x.git", "pkg @ file:///x", "--index-url http://x", "a b"):
        with pytest.raises(ValueError):
            requirements(bad)


def test_third_party_imports_sees_nested_and_importorskip_but_not_stdlib_or_local():
    src = ("import os, json\nfrom app.core import llm\nfrom conftest import X\nimport httpx\n"
           "def f():\n    import yaml.nodes\n    pytest.importorskip('slowapi')\n"
           "    for d in ('PIL', 'bs4'):\n        pytest.importorskip(d)\n")
    assert third_party_imports(src) == {"httpx", "yaml", "slowapi", "PIL", "bs4"}


# ── security ────────────────────────────────────────────────────────────────
def test_workflows_exist_and_pass_the_checker():
    assert {p.name for p in WORKFLOWS} >= {"chatbot-tests.yml", "chatbot-image.yml"}
    assert {p.name: findings(p.read_text()) for p in WORKFLOWS} == {p.name: [] for p in WORKFLOWS}


@pytest.mark.parametrize("bad", [
    "on:\n  pull_request_target:\n",
    "    run: echo ${{ github.event.pull_request.title }}\n",
    "    run: |\n      git checkout ${{ github.head_ref }}\n",
    "    run: echo ${{ secrets.DOCKERHUB_TOKEN }}\n",
    "    env:\n      TOKEN: ${{ secrets.DOCKERHUB_TOKEN }}\n",
    "permissions: write-all\n",
    "    run: |\n      set -x\n",
])
def test_checker_flags_each_known_bad_pattern(bad):
    assert findings(bad), bad


def test_top_level_permissions_are_read_only_and_only_the_image_job_gets_oidc():
    for path in WORKFLOWS:
        doc = load_yaml(path)
        assert doc["permissions"] == {"contents": "read"}, path.name
        for name, job in doc["jobs"].items():
            extra = {k: v for k, v in job.get("permissions", {}).items() if v != "read"}
            assert extra == ({"id-token": "write"} if path.name == "chatbot-image.yml" else {}), (path.name, name)


def test_image_workflow_cannot_run_on_pull_requests_and_no_workflow_takes_pr_secrets():
    image = load_yaml(REPO / ".github/workflows/chatbot-image.yml")
    assert set(image["on"]) == {"workflow_dispatch", "push"} and set(image["on"]["push"]) == {"tags"}
    tests = load_yaml(REPO / ".github/workflows/chatbot-tests.yml")
    assert set(tests["on"]) == {"pull_request", "push"} and "secrets." not in (REPO / ".github/workflows/chatbot-tests.yml").read_text()
    assert tests["on"]["push"]["branches"] == ["main"]
    assert all(p == ["chatbot/**", ".github/**"] for p in (tests["on"]["pull_request"]["paths"], tests["on"]["push"]["paths"]))


def test_checkout_never_leaves_the_token_in_git_config():
    for path in WORKFLOWS:
        for job in load_yaml(path)["jobs"].values():
            for step in job["steps"]:
                if step.get("uses", "").startswith("actions/checkout@"):
                    assert step["with"]["persist-credentials"] is False, path.name


# ── performance ─────────────────────────────────────────────────────────────
def test_checker_scans_10k_lines_in_under_a_second():
    block = "      - uses: actions/checkout@" + "a" * 40 + " # v4.2.2\n      - name: x\n        run: |\n          echo ok\n        env:\n"
    text = block * 2000                                # 10,000 lines
    t0 = time.time(); assert not findings(text); took = time.time() - t0
    assert took < 1.0, f"{took:.2f}s for {text.count(chr(10))} lines"
    t0 = time.time(); assert len(requirements("\n".join(f"pkg{i}>=1.0" for i in range(10000)))) == 10000
    assert time.time() - t0 < 1.0


# ── retry / fail safe ───────────────────────────────────────────────────────
def test_checker_does_not_raise_on_garbage_input():
    for junk in ("\x00\xff" * 50, "run:", "- run: |", "uses:", "\t\tuses: @@@\n" * 3, "run: |\n" * 100, ":\n:::\n- - -"):
        assert isinstance(findings(junk), list)


def test_image_job_skips_when_unconfigured_and_stops_before_login_without_secrets():
    doc = load_yaml(REPO / ".github/workflows/chatbot-image.yml")
    (job,) = doc["jobs"].values()
    assert job["if"] == "vars.CHATBOT_IMAGE != ''"                      # no repository variable -> job skipped
    first = job["steps"][0]
    assert "uses" not in first and "HAVE_LOGIN" in first["run"] and "exit 1" in first["run"]
    assert job["timeout-minutes"] <= 60 and doc["concurrency"]["cancel-in-progress"] is False   # never cancel mid-push
    tests = load_yaml(REPO / ".github/workflows/chatbot-tests.yml")
    assert tests["concurrency"]["cancel-in-progress"] is True
    assert all(j["timeout-minutes"] <= 30 for j in tests["jobs"].values())


# ── integration ─────────────────────────────────────────────────────────────
def test_requirements_test_covers_every_third_party_import_of_the_test_suite():
    have = requirements(REQS.read_text())
    need = set().union(*(third_party_imports(p.read_text()) for p in TESTS.glob("*.py")))
    missing = {m for m in need if DIST_FOR.get(m, m).lower().replace("_", "-") not in have}
    assert not missing, f"add to tests/requirements-test.txt: {sorted(missing)}"
    assert {"pytest", "pylint"} <= have               # the two commands the workflow runs


def test_tests_workflow_runs_the_documented_commands_on_the_dockerfile_python():
    doc = load_yaml(REPO / ".github/workflows/chatbot-tests.yml")
    (job,) = doc["jobs"].values()
    runs = [s["run"] for s in job["steps"] if "run" in s]
    assert runs[:2] == ["pip install -r chatbot/tests/requirements-test.txt", "pytest chatbot/tests -q"]
    assert "--exit-zero" in runs[2] and "--rcfile=chatbot/.pylintrc" in runs[2]
    base = re.search(r"^FROM python:(\d+\.\d+)", (CHATBOT / "Dockerfile").read_text(), re.M).group(1)
    assert base in job["strategy"]["matrix"]["python-version"]


def test_dependabot_covers_pip_docker_and_actions_weekly_and_grouped():
    doc = load_yaml(REPO / ".github/dependabot.yml")
    updates = {u["package-ecosystem"]: u for u in doc["updates"]}
    assert doc["version"] == 2 and set(updates) == {"pip", "docker", "github-actions"}
    assert all(u["schedule"]["interval"] == "weekly" and u["groups"] for u in updates.values())
    assert "/chatbot" in updates["pip"]["directories"] and updates["docker"]["directory"] == "/chatbot"
    assert updates["github-actions"]["directory"] == "/"


# ── functional ──────────────────────────────────────────────────────────────
def test_image_workflow_builds_signs_by_digest_and_never_moves_latest():
    doc = load_yaml(REPO / ".github/workflows/chatbot-image.yml")
    steps = next(iter(doc["jobs"].values()))["steps"]
    build = next(s for s in steps if s.get("uses", "").startswith("docker/build-push-action@"))["with"]
    assert build["sbom"] is True and build["provenance"] is True and build["context"] == "chatbot"
    assert build["platforms"] == "linux/amd64,linux/arm64" and "latest" not in build["tags"]
    order = [s.get("uses", s.get("run", "")).split("@")[0] for s in steps]
    assert order.index("docker/login-action") < order.index("docker/build-push-action") < order.index("sigstore/cosign-installer")
    assert steps[-1]["run"] == 'cosign sign --yes "${IMAGE}@${DIGEST}"'      # by digest, never by mutable tag


def test_error_path_a_workflow_edited_to_use_a_tag_is_reported_with_its_line():
    text = (REPO / ".github/workflows/chatbot-tests.yml").read_text()
    broken = re.sub(r"actions/checkout@[0-9a-f]{40} # v[\d.]+", "actions/checkout@v7", text)
    found = findings(broken)
    assert len(found) == 1; found = found[0]
    assert "actions/checkout@v7" in found and found.startswith("line ")


def test_security_policy_points_at_private_reporting():
    text = (REPO / "SECURITY.md").read_text()
    assert "Report a vulnerability" in text and "latest" in text and "@" not in text   # no e-mail address to harvest


# ── off by default ──────────────────────────────────────────────────────────
def test_nothing_shipped_changes_the_image_never_sees_these_files():
    docker = (CHATBOT / "Dockerfile").read_text()
    assert re.findall(r"^COPY .*$", docker, re.M) == ["COPY app /app/app", "COPY run.py /app/run.py"]
    for script in ("Dockerfile", "build.sh", "upload.sh", "run.sh"):
        text = (CHATBOT / script).read_text()
        assert "requirements-test" not in text and ".github" not in text and "cosign" not in text, script


# ── frame ───────────────────────────────────────────────────────────────────
def test_checker_imports_standalone_without_running_anything():
    code = ("import sys, socket; sys.path.insert(0, sys.argv[1])\n"
            "def no(*a, **k): raise RuntimeError('network used on import')\n"
            "socket.socket.connect = no; socket.socket.bind = no\n"
            "import test_release_hygiene as t\n"
            "assert t.findings('') == [] and t.requirements('pytest') == {'pytest'}\n"
            "assert 'yaml' not in sys.modules and 'app' not in sys.modules; print('ok')")
    r = subprocess.run([sys.executable, "-c", code, str(TESTS)], capture_output=True, text=True, timeout=30, check=False)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr
