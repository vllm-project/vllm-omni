# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Integration tests for the sync-example-docs pre-commit hook.

The unit tests in test_sync_example_docs.py call sync.main() directly, which
cannot see the boundary pre-commit puts in front of it: deleted paths never
reach a hook unless the entry declares always_run, so a commit that only
removes an example used to invoke nothing at all. These cases drive the real
pre-commit runner on a throwaway repo, with a copy of the real generator, so a
deletion-only commit has to do the regeneration for real.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT_DIR = Path(__file__).parents[2]
HOOK_PATH = ROOT_DIR / "tools/pre_commit/sync_example_docs.py"
GENERATOR_PATH = ROOT_DIR / "docs/mkdocs/hooks/generate_examples.py"
CONFIG_PATH = ROOT_DIR / ".pre-commit-config.yaml"

EXAMPLE_DIR = "examples/offline_inference/text_to_image"
PAGE = "docs/user_guide/examples/offline_inference/text_to_image.md"
GENERATED_PAGE = "docs/user_guide/examples/offline_inference/image_to_image.md"


def _pre_commit(repo: Path, tmp_path: Path) -> subprocess.CompletedProcess:
    pytest.importorskip("pre_commit", reason="this case drives the pre-commit runner")
    env = dict(os.environ, PRE_COMMIT_HOME=str(tmp_path / "pre-commit-home"))
    return subprocess.run(
        [sys.executable, "-m", "pre_commit", "run"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )


def _nav(repo: Path) -> str:
    return (repo / "docs/.nav.yml").read_text(encoding="utf-8")


def test_the_repository_config_runs_the_hook_for_deletion_only_commits():
    """Without always_run pre-commit skips the hook and the removal ships stale."""
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    entries = [
        hook for repository in config["repos"] for hook in repository["hooks"] if hook["id"] == "sync-example-docs"
    ]

    assert entries, "sync-example-docs is missing from .pre-commit-config.yaml"
    assert entries[0].get("always_run") is True


def test_deletion_only_commit_regenerates_the_pages(sync_hook_repo, tmp_path):
    repo = sync_hook_repo
    readme = repo / EXAMPLE_DIR / "README.md"
    readme.parent.mkdir(parents=True)
    readme.write_text("# Text to image", encoding="utf-8")
    repo.git("add", "-A")

    assert _pre_commit(repo, tmp_path).returncode == 0
    repo.git("commit", "-qm", "add the example")
    assert (repo / PAGE).exists()
    assert "text_to_image" in _nav(repo)

    repo.git("rm", "-q", f"{EXAMPLE_DIR}/README.md")
    done = _pre_commit(repo, tmp_path)

    assert done.returncode == 0, done.stderr
    assert not (repo / PAGE).exists()
    assert "text_to_image" not in _nav(repo)


def test_a_script_left_behind_does_not_keep_the_page(sync_hook_repo, tmp_path):
    """The generator only discovers a subdirectory through a .md file."""
    repo = sync_hook_repo
    readme = repo / EXAMPLE_DIR / "README.md"
    readme.parent.mkdir(parents=True)
    readme.write_text("# Text to image", encoding="utf-8")
    (repo / EXAMPLE_DIR / "run.py").write_text("print('hi')", encoding="utf-8")
    repo.git("add", "-A")

    assert _pre_commit(repo, tmp_path).returncode == 0
    repo.git("commit", "-qm", "example with a script")
    assert (repo / PAGE).exists()

    repo.git("rm", "-q", f"{EXAMPLE_DIR}/README.md")
    done = _pre_commit(repo, tmp_path)

    assert done.returncode == 0, done.stderr
    assert not (repo / PAGE).exists()
    assert "text_to_image" not in _nav(repo)


def test_deleting_a_generated_page_alone_is_rejected_through_the_hook(sync_hook_repo, tmp_path):
    repo = sync_hook_repo
    page = repo / GENERATED_PAGE
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text("# generated", encoding="utf-8")
    repo.git("add", "-A")
    repo.git("commit", "-qm", "the page")

    repo.git("rm", "-q", GENERATED_PAGE)
    done = _pre_commit(repo, tmp_path)

    assert done.returncode != 0
    assert "generated" in (done.stdout + done.stderr).lower()


def test_an_untracked_example_never_reaches_the_index(sync_hook_repo, tmp_path):
    """Regeneration reads the index, so a local draft cannot ride along."""
    repo = sync_hook_repo
    readme = repo / EXAMPLE_DIR / "README.md"
    readme.parent.mkdir(parents=True)
    readme.write_text("# Text to image", encoding="utf-8")
    repo.git("add", "-A")
    assert _pre_commit(repo, tmp_path).returncode == 0
    repo.git("commit", "-qm", "add the example")
    assert (repo / PAGE).exists()

    draft = repo / "examples/local_notes/README.md"
    draft.parent.mkdir(parents=True)
    draft.write_text("# Local draft, must stay out of the commit", encoding="utf-8")

    readme.write_text("# Text to image, reworded", encoding="utf-8")
    repo.git("add", f"{EXAMPLE_DIR}/README.md")

    done = _pre_commit(repo, tmp_path)

    assert done.returncode == 0, done.stderr
    staged = repo.git("diff", "--cached", "--name-only").stdout.split()
    assert PAGE in staged
    assert not any("local_notes" in path for path in staged)
    assert "local_notes" not in _nav(repo)
    assert draft.read_text(encoding="utf-8") == "# Local draft, must stay out of the commit"


def test_a_page_that_already_matches_on_disk_is_still_staged(sync_hook_repo, tmp_path):
    """A page left by a docs build must reach the index with its source."""
    repo = sync_hook_repo
    readme = repo / EXAMPLE_DIR / "README.md"
    readme.parent.mkdir(parents=True)
    readme.write_text("# Text to image", encoding="utf-8")
    repo.git("add", "-A")
    assert _pre_commit(repo, tmp_path).returncode == 0
    repo.git("commit", "-qm", "the first example")

    other = "examples/offline_inference/image_to_image"
    other_page = "docs/user_guide/examples/offline_inference/image_to_image.md"
    other_readme = repo / other / "README.md"
    other_readme.parent.mkdir(parents=True)
    other_readme.write_text("# Image to image", encoding="utf-8")
    repo.git("add", f"{other}/README.md")
    assert _pre_commit(repo, tmp_path).returncode == 0
    assert (repo / other_page).exists()
    repo.git("commit", "-qm", "the second source only", "--no-verify", "--", f"{other}/README.md")

    # Reset the index to HEAD: the page is now untracked while sitting on disk
    # with exactly the bytes the generator produces — what a docs build leaves.
    # The navigation goes back to its committed bytes too, or pre-commit would
    # stash an unstaged nav edit and fail to restore it after the hook rewrites
    # the file.
    repo.git("reset", "-q")
    repo.git("checkout", "--", "docs/.nav.yml")
    assert other_page not in repo.git("diff", "--cached", "--name-only").stdout.split()
    assert (repo / other_page).exists()

    readme.write_text("# Text to image, reworded", encoding="utf-8")
    repo.git("add", f"{EXAMPLE_DIR}/README.md")

    done = _pre_commit(repo, tmp_path)

    assert done.returncode == 0, done.stderr
    staged_blob = repo.git("rev-parse", f":{other_page}", check=False)
    assert staged_blob.returncode == 0, "the generated page is missing from the index"
    assert staged_blob.stdout.strip() == repo.git("hash-object", other_page).stdout.strip()


def test_a_hand_written_page_is_not_treated_as_generated(sync_hook_repo, tmp_path):
    """Only the pages listed in GENERAL_EXAMPLE_SLUGS are machine-written.

    online_serving/bagel.md has no examples tree behind it, so the generator
    neither writes nor sweeps it. Editing it is an ordinary docs change and
    the hook has to let the commit through with nothing under examples/.
    """
    repo = sync_hook_repo
    page = repo / "docs/user_guide/examples/online_serving/bagel.md"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text("# Bagel\n", encoding="utf-8")
    repo.git("add", "-A")
    repo.git("commit", "-qm", "the hand-written page")

    page.write_text("# Bagel\n\nRuns on a single GPU.\n", encoding="utf-8")
    repo.git("add", "docs/user_guide/examples/online_serving/bagel.md")

    done = _pre_commit(repo, tmp_path)

    assert done.returncode == 0, done.stdout + done.stderr
