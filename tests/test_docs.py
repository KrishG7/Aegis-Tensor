import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BANNER = (
    "> **Design history.** This document records an earlier plan. For current "
    "behaviour see the README, docs/THREAT_MATRIX.md and docs/DECISIONS.md."
)

HISTORY_DOCS = (
    "ARCHITECTURE.md",
    "TECH_STACK.md",
    "PHASES.md",
    "REQUIREMENTS.md",
    "TEAM_ALLOCATION.md",
    "ISSUE_7_ENGINEERING_DESIGN.md",
)

LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"```.*?```", re.DOTALL)


def test_history_documents_carry_the_banner():
    for name in HISTORY_DOCS:
        text = (ROOT / "docs" / name).read_text(encoding="utf-8")
        assert text.startswith(BANNER), f"docs/{name} does not start with the banner"


def test_readme_relative_links_exist():
    files = (ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")))
    missing = []

    for markdown_file in files:
        text = FENCE.sub("", markdown_file.read_text(encoding="utf-8"))
        for target in LINK.findall(text):
            target = target.strip("<>")
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path = target.split("#", 1)[0]
            if path and not (markdown_file.parent / path).exists():
                missing.append(f"{markdown_file.relative_to(ROOT)} -> {target}")

    assert not missing, "broken relative links:\n" + "\n".join(missing)


SCANNED_EXTENSIONS = ("safetensors", "pt", "pth", "bin", "pkl", "ckpt", "npy", "npz", "gguf", "onnx", "keras", "h5")


def test_example_workflow_triggers_on_every_scanned_format():
    """The copy-paste Action must both trigger on and pass to `aegis scan` every format Aegis scans."""
    import yaml

    text = (ROOT / "examples" / "github-actions" / "aegis-model-scan.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    on = workflow.get("on", workflow.get(True))  # YAML 1.1 reads the bare key `on` as True
    paths = on["pull_request"]["paths"]
    steps = workflow["jobs"]["aegis-scan"]["steps"]
    finder = next(step["run"] for step in steps if step.get("id") == "changed")
    for ext in SCANNED_EXTENSIONS:
        assert f"**/*.{ext}" in paths, f"the workflow does not trigger on .{ext}"
        assert re.search(rf"[(|]{ext}[|)]", finder), f"the changed-file filter drops .{ext}"


def _version_of(path: str) -> str:
    """The first `version = "..."` of a TOML file (no tomllib on Python 3.10)."""
    match = re.search(r'^version = "([^"]+)"', (ROOT / path).read_text(encoding="utf-8"), re.MULTILINE)
    assert match, f"{path} has no version"
    return match.group(1)


def test_version_is_the_same_in_every_place_it_is_declared():
    import aegis

    lock = (ROOT / "Cargo.lock").read_text(encoding="utf-8")
    locked = re.search(r'name = "aegis_core"\nversion = "([^"]+)"', lock)
    assert locked, "Cargo.lock has no aegis_core package"
    versions = {
        "aegis/__init__.py": aegis.__version__,
        "pyproject.toml": _version_of("pyproject.toml"),
        "Cargo.toml": _version_of("Cargo.toml"),
        "Cargo.lock": locked.group(1),
    }
    assert len(set(versions.values())) == 1, versions


def test_changelog_has_a_dated_section_for_the_current_version():
    import aegis

    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## \[{re.escape(aegis.__version__)}\] - \d{{4}}-\d{{2}}-\d{{2}}$", text, re.MULTILINE), (
        f"CHANGELOG.md has no dated section for {aegis.__version__}"
    )
    assert re.search(r"^## \[Unreleased\]$", text, re.MULTILINE), "keep an empty Unreleased section for the next PR"


def test_example_workflow_pins_actions_and_installs_the_current_release():
    """Users copy this file into their repos: every action is pinned to a commit and Aegis to a tag."""
    import yaml

    import aegis

    path = ROOT / "examples" / "github-actions" / "aegis-model-scan.yml"
    steps = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]["aegis-scan"]["steps"]
    for step in steps:
        if "uses" in step:
            assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", step["uses"]), f"{step['uses']} is not pinned"
    install = next(step["run"] for step in steps if step.get("name") == "Install Aegis-Tensor")
    assert f"Aegis-Tensor@v{aegis.__version__}" in install, install
