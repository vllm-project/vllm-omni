# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared throwaway repositories for the sync-example-docs tests.

Both test files need a git repo with ``docs/.nav.yml`` committed, and the
integration file needs one wired to the real generator and the real hook entry.
Keeping that here means one builder and one nav document instead of two of each
that quietly drift apart.
"""

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

ROOT_DIR = Path(__file__).parents[2]
HOOK_PATH = ROOT_DIR / "tools/pre_commit/sync_example_docs.py"
GENERATOR_PATH = ROOT_DIR / "docs/mkdocs/hooks/generate_examples.py"
CONFIG_PATH = ROOT_DIR / ".pre-commit-config.yaml"

NAV = "docs/.nav.yml"

BASE_NAV = """\
nav:
  - Home: index.md
  - User Guide:
    - Serving:
      - Serving API: user_guide/serving/api.md
    - Examples:
      - examples/README.md
      - Offline Inference:
        - Image-To-Image: user_guide/examples/offline_inference/image_to_image.md
  - Developer Guide:
    - Contributing: contributing/index.md
"""


@dataclass
class Repo:
    """A throwaway repository, and the git command that points at it."""

    path: Path

    def __fspath__(self) -> str:
        """So a plain path API accepts the repo: the path is what matters."""
        return str(self.path)

    def __truediv__(self, other: str) -> Path:
        """``repo / "docs/.nav.yml"`` reads better than ``repo.path / ...``."""
        return self.path / other

    def git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args],
            cwd=self.path,
            check=check,
            capture_output=True,
            text=True,
        )


def _hook_config() -> str:
    """The repository's own hook entry, wired to run here without an env build.

    Everything else is kept as configured — notably always_run — so a test repo
    behaves like the real one and dropping a key upstream surfaces here too.
    """
    import sys

    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    for repository in config["repos"]:
        hooks = [hook for hook in repository.get("hooks", []) if hook.get("id") == "sync-example-docs"]
        if hooks:
            hook = dict(hooks[0])
            hook["entry"] = f'"{sys.executable}" "{HOOK_PATH.as_posix()}"'
            hook["language"] = "system"
            hook.pop("additional_dependencies", None)
            return yaml.safe_dump({"repos": [{"repo": "local", "hooks": [hook]}]}, sort_keys=False)
    raise AssertionError("sync-example-docs is missing from .pre-commit-config.yaml")


def make_repo(tmp_path: Path, *, with_generator: bool = False) -> Repo:
    """Build a committed repo; ``with_generator`` also wires up the hook itself."""
    repo = Repo(tmp_path)
    if with_generator:
        (repo.path / "docs/mkdocs/hooks").mkdir(parents=True)
        shutil.copy(GENERATOR_PATH, repo.path / "docs/mkdocs/hooks/generate_examples.py")
        (repo.path / "examples").mkdir()
        shutil.copy(
            ROOT_DIR / "examples/model_display_names.yml",
            repo.path / "examples/model_display_names.yml",
        )
    else:
        (repo.path / "docs").mkdir()
    (repo.path / NAV).write_text(BASE_NAV, encoding="utf-8")
    if with_generator:
        (repo.path / ".pre-commit-config.yaml").write_text(_hook_config(), encoding="utf-8")
    repo.git("init", "-q")
    repo.git("config", "user.email", "test@example.com")
    repo.git("config", "user.name", "test")
    repo.git("add", "-A")
    repo.git("commit", "-qm", "base")
    return repo


@pytest.fixture
def sync_repo(tmp_path: Path) -> Repo:
    """A throwaway repo with the nav file committed."""
    return make_repo(tmp_path)


@pytest.fixture
def sync_hook_repo(tmp_path: Path) -> Repo:
    """A throwaway repo wired to the real hook and the real generator."""
    return make_repo(tmp_path, with_generator=True)
