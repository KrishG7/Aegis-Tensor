"""Tests for the release workflow (.github/workflows/release.yml).

Parses the release workflow YAML and verifies that:
1. It triggers only on version tags (`v*`).
2. Top-level permissions are strictly read-only (`contents: read`).
3. Only the publishing job has elevated write permissions (`contents: write`).
4. Wheels are built for the exact set: Linux (glibc and musl) and Windows on x86_64 and arm64,
   macOS arm64 and x86_64, plus an sdist; CI builds the same set on every pull request.
5. Every wheel is installed and smoke-tested on its own platform inside the wheel job, before
   upload, and the smoke test checks that a known payload is flagged.
6. The publish job depends on both the wheel job and the sdist job.

Each test must be verifiable by removing the thing it covers from the workflow and
confirming the test fails (see CONTRIBUTING.md).
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RELEASE_WORKFLOW_PATH = ROOT / ".github" / "workflows" / "release.yml"
CI_WORKFLOW_PATH = ROOT / ".github" / "workflows" / "ci.yml"
SMOKE_SCRIPT_PATH = ROOT / "scripts" / "wheel_smoke.sh"

EXPECTED_WHEEL_TARGETS = {
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "x86_64-unknown-linux-musl",
    "aarch64-unknown-linux-musl",
    "aarch64-apple-darwin",
    "x86_64-apple-darwin",
    "x86_64-pc-windows-msvc",
    "aarch64-pc-windows-msvc",
}
# Each target is built and smoke-tested on a runner of its own architecture and system, so the
# smoke test runs the wheel natively, never under emulation or on another system.
NATIVE_RUNNER = {
    "x86_64-unknown-linux-gnu": "ubuntu-latest",
    "aarch64-unknown-linux-gnu": "ubuntu-24.04-arm",
    "x86_64-unknown-linux-musl": "ubuntu-latest",
    "aarch64-unknown-linux-musl": "ubuntu-24.04-arm",
    "aarch64-apple-darwin": "macos-latest",
    "x86_64-apple-darwin": "macos-15-intel",
    "x86_64-pc-windows-msvc": "windows-latest",
    "aarch64-pc-windows-msvc": "windows-11-arm",
}


def _matrix_targets(workflow: dict, job: str) -> dict[str, dict]:
    includes = workflow["jobs"][job].get("strategy", {}).get("matrix", {}).get("include", [])
    return {entry["target"]: entry for entry in includes if "target" in entry}


def _load_release_workflow() -> dict:
    assert RELEASE_WORKFLOW_PATH.exists(), f"Missing workflow file: {RELEASE_WORKFLOW_PATH}"
    content = RELEASE_WORKFLOW_PATH.read_text(encoding="utf-8")
    return yaml.safe_load(content)


def test_release_workflow_file_exists():
    assert RELEASE_WORKFLOW_PATH.is_file(), "release.yml must exist under .github/workflows/"


def test_release_workflow_triggers_only_on_version_tags():
    wf = _load_release_workflow()
    # YAML parses unquoted `on:` as boolean True; quoted `on:` or standard string is "on".
    triggers = wf.get("on") or wf.get(True)
    assert triggers is not None, "Workflow must declare an 'on' trigger"
    assert "pull_request" not in triggers, "Release workflow must not trigger on pull requests"
    assert "push" in triggers, "Release workflow must trigger on push"
    push = triggers["push"]
    assert "branches" not in push, "Release workflow must not trigger on branch pushes"
    assert "tags" in push, "Release workflow must trigger on tags"
    assert push["tags"] == ["v*"], f"Expected tags: ['v*'], got: {push['tags']}"


def test_release_workflow_permissions_least_privilege():
    wf = _load_release_workflow()
    # Top-level workflow permissions must be read-only
    top_perms = wf.get("permissions")
    assert top_perms is not None, "Workflow must declare top-level permissions"
    assert top_perms.get("contents") == "read", "Top-level permissions must be 'contents: read'"

    jobs = wf.get("jobs", {})
    assert "publish" in jobs, "Must have a 'publish' job"
    publish_job = jobs["publish"]

    # Only publish job has contents: write
    assert publish_job.get("permissions", {}).get("contents") == "write", (
        "Job 'publish' must declare 'permissions: contents: write'"
    )

    # Every other job must not have write permissions
    for name, job in jobs.items():
        if name != "publish":
            job_perms = job.get("permissions", {})
            assert job_perms.get("contents") != "write", f"Job '{name}' must not have contents: write"


def test_release_workflow_builds_every_platform_plus_sdist():
    """Assert the exact set of wheel targets — not a loose substring match."""
    wf = _load_release_workflow()
    jobs = wf.get("jobs", {})

    # Collect targets from the matrix
    found_targets: set[str] = set()
    for _job_name, job in jobs.items():
        matrix = job.get("strategy", {}).get("matrix", {})
        includes = matrix.get("include", [])
        for entry in includes:
            if "target" in entry:
                found_targets.add(entry["target"])

    assert found_targets == EXPECTED_WHEEL_TARGETS, (
        f"Wheel targets mismatch.\n  Expected: {sorted(EXPECTED_WHEEL_TARGETS)}\n  Got:      {sorted(found_targets)}"
    )

    # sdist job must exist separately
    assert "sdist" in jobs, "Must have a separate 'sdist' job"


def test_release_workflow_smoke_tests_inside_wheel_job_before_upload():
    """Smoke-test steps must be inside the wheel job, after install, before upload-artifact."""
    wf = _load_release_workflow()
    jobs = wf.get("jobs", {})
    assert "wheels" in jobs, "Must have a 'wheels' job"
    wheel_job = jobs["wheels"]
    steps = wheel_job.get("steps", [])

    step_names = [s.get("name", "") for s in steps]
    step_uses = [s.get("uses", "") for s in steps]

    # Find the positions of the smoke test (which installs the wheel) and the upload
    smoke_idx = next((i for i, name in enumerate(step_names) if "smoke" in name.lower()), None)
    upload_idx = next((i for i, uses in enumerate(step_uses) if "upload-artifact" in uses), None)

    assert smoke_idx is not None, "Wheel job must have a 'smoke test' step"
    assert upload_idx is not None, "Wheel job must have an 'upload-artifact' step"
    assert smoke_idx < upload_idx, "Smoke test must come before the upload step"

    # The smoke step runs the shared smoke script, natively or in an Alpine container for musl.
    smoke_step = steps[smoke_idx]
    assert "scripts/wheel_smoke.sh" in smoke_step.get("run", ""), "Smoke step must run scripts/wheel_smoke.sh"


def test_smoke_script_checks_the_core_the_commands_and_a_known_payload():
    script = SMOKE_SCRIPT_PATH.read_text(encoding="utf-8")
    assert "aegis.CORE_AVAILABLE" in script, "Smoke test must verify aegis.CORE_AVAILABLE"
    assert "aegis --version" in script.replace('"$bin/aegis"', "aegis"), "Smoke test must run aegis --version"
    assert "aegis doctor" in script.replace('"$bin/aegis"', "aegis"), "Smoke test must run aegis doctor"
    assert "aegis scan model.safetensors" in script.replace('"$bin/aegis"', "aegis"), "Smoke test must scan a model"
    assert "aegis scan payload.pkl" in script.replace('"$bin/aegis"', "aegis"), "Smoke test must scan a payload"
    assert "-eq 1" in script, "Smoke test must require exit code 1 for the payload"
    assert 'pip install --quiet "$dist"/*.whl' in script, "Smoke test must install the built wheel"
    # It must run outside the checkout, so a wheel missing a module cannot import it from the repo.
    assert "mktemp -d" in script and 'cd "$work"' in script, "Smoke test must run outside the checkout"


def test_every_target_is_built_on_a_native_runner():
    for path, job in ((RELEASE_WORKFLOW_PATH, "wheels"), (CI_WORKFLOW_PATH, "wheels")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        for target, entry in _matrix_targets(workflow, job).items():
            runner = NATIVE_RUNNER[target]
            assert entry.get("os") == runner, f"{path.name}: {target} must build on {runner}"
            assert ("musl" in target) == (entry.get("manylinux") == "musllinux_1_2"), f"{path.name}: {target} manylinux"


def test_ci_builds_and_smoke_tests_the_release_targets_on_every_pull_request():
    """A wheel that breaks on one platform must fail its pull request, not the release."""
    ci = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    release = yaml.safe_load(RELEASE_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert set(_matrix_targets(ci, "wheels")) == set(_matrix_targets(release, "wheels")) == EXPECTED_WHEEL_TARGETS
    steps = ci["jobs"]["wheels"]["steps"]
    assert any("scripts/wheel_smoke.sh" in step.get("run", "") for step in steps), "CI wheel job must smoke-test"


def test_ci_keeps_one_required_wheel_check_that_needs_every_platform():
    """Branch protection requires a check named "wheel"; it must fail when any platform fails."""
    gate = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))["jobs"]["wheel"]
    assert gate["name"] == "wheel"
    assert gate["needs"] == "wheels"
    assert gate["if"] == "always()", "the gate must run, and fail, when a platform job fails"
    assert 'needs.wheels.result }}" = "success"' in gate["steps"][0]["run"]


def test_release_workflow_publish_needs_wheels_and_sdist():
    """publish must declare 'needs' containing both the wheel job and the sdist job."""
    wf = _load_release_workflow()
    jobs = wf.get("jobs", {})
    assert "publish" in jobs, "Must have a 'publish' job"
    publish_job = jobs["publish"]

    needs = publish_job.get("needs")
    assert needs is not None, "Job 'publish' must declare 'needs'"
    if isinstance(needs, str):
        needs = [needs]

    assert "wheels" in needs, f"'publish' must need 'wheels', got: {needs}"
    assert "sdist" in needs, f"'publish' must need 'sdist', got: {needs}"


def test_release_workflow_attaches_artifacts_to_github_release():
    wf = _load_release_workflow()
    jobs = wf.get("jobs", {})
    assert "publish" in jobs, "Must have a 'publish' job"
    publish_job = jobs["publish"]

    steps = publish_job.get("steps", [])
    step_content = yaml.dump(steps)

    # Must download artifacts and release them
    assert "download-artifact" in step_content, "Publish job must download artifacts"
    assert "action-gh-release" in step_content or "gh release" in step_content, (
        "Publish job must attach artifacts to GitHub release"
    )
