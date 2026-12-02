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
