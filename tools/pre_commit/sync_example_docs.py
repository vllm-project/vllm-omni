#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Keep docs/user_guide/examples/ in sync with examples/ on commit.

The pages under docs/user_guide/examples/ are generated from the README files
in examples/. mkdocs regenerates them at build time and CI fails when they are
stale, so contributors have to remember to run a docs build before pushing.

This hook does the same regeneration against the staged tree, without starting
mkdocs. It reuses docs/mkdocs/hooks/generate_examples.py, which is also what
mkdocs.yml loads.

Behaviour:

* a page that the generator writes, staged under docs/user_guide/examples/
  without examples/: the edit is rejected, because the next generation
  overwrites it. The hand-written pages in that same directory (the
  model-specific examples the generator leaves alone) are not blocked;
* docs/.nav.yml staged without examples/: rejected only when the edit reaches
  the User Guide -> Examples block, the one block the generator owns. A
  navigation entry for a hand-written page is kept by the generator and is
  allowed;
* something under examples/ staged: the pages are regenerated and staged, so the
  commit carries the matching docs. A generated page staged by hand is not
  replaced behind the contributor's back: when its staged text differs from the
  regenerated one the commit is refused, because the regeneration would drop
  that text from the working tree and from the index both;
* nothing relevant staged: exit quietly.

It runs on every commit (`always_run`), including deletion-only commits, which
pre-commit would otherwise not match against `files:` at all. When nothing
relevant is staged it returns immediately, so the always-on run costs one
`git diff --cached --name-only`.

Set SKIP=sync-example-docs to disable it, for example when rebasing a branch
that is already green.
"""

import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

EXAMPLES_PREFIX = "examples/"
GENERATED_PAGE_PREFIX = "docs/user_guide/examples/"
NAV_FILE = "docs/.nav.yml"
GENERATED_PREFIXES = (GENERATED_PAGE_PREFIX, NAV_FILE)
GENERATOR_HOOK_DIR = "docs/mkdocs/hooks"
NAV_ROOT_SECTION = "User Guide"
NAV_GENERATED_SECTION = "Examples"


def git(*args: str, cwd: Path | None = None) -> str:
    """Run a git command and return its stdout."""
    result = subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        check=True,
        cwd=cwd,
    )
    return result.stdout


def repo_root() -> Path:
    """Return the working tree root."""
    return Path(git("rev-parse", "--show-toplevel").strip())


def nav_examples_section(text: str):
    """Return the ``User Guide -> Examples`` block of a nav document, or None.

    That block is the only part of docs/.nav.yml the generator rewrites
    (``generate_examples.update_nav_file``); every other section is preserved.
    """
    import yaml

    data = yaml.safe_load(text) or {}
    for item in data.get("nav") or []:
        if isinstance(item, dict) and NAV_ROOT_SECTION in item:
            for sub in item[NAV_ROOT_SECTION] or []:
                if isinstance(sub, dict) and NAV_GENERATED_SECTION in sub:
                    return sub[NAV_GENERATED_SECTION]
    return None


def nav_generated_block_changed(root: Path) -> bool:
    """True when the staged docs/.nav.yml edits the generated Examples block.

    Comparing the block rather than the whole file is what lets a contributor
    add a hand-written page and its nav entry: the generator preserves the
    sections it does not own, so an edit elsewhere is legitimate.
    """
    try:
        staged_text = git("show", f":{NAV_FILE}", cwd=root)
        head_text = git("show", f"HEAD:{NAV_FILE}", cwd=root)
    except subprocess.CalledProcessError:
        # New file, or no HEAD yet: nothing generated to compare against.
        return False
    return nav_examples_section(staged_text) != nav_examples_section(head_text)


def staged_files(root: Path) -> list[str]:
    """Return the paths staged for commit, relative to the repo root.

    Deletions are kept: a commit that only removes an example still has to
    regenerate the pages, and deleting a generated page is a violation like
    editing one. Both were missed while the filter dropped D.
    """
    out = git("diff", "--cached", "--name-only", "--diff-filter=ACMRD", cwd=root)
    return [line for line in out.splitlines() if line]


def index_paths(root: Path) -> list[str]:
    """Paths the generator reads that exist in the index rather than on disk."""
    out = git("ls-files", "-z", "--", EXAMPLES_PREFIX, NAV_FILE, cwd=root)
    return [path for path in out.split("\0") if path]


def export_index(root: Path, destination: Path) -> None:
    """Write the staged snapshot of the generator's inputs into ``destination``.

    Only the index is exported. An untracked README left in the working tree is
    not part of the commit being made, so the generator must not see it, and a
    staged deletion is already gone from the index.
    """
    destination.mkdir(parents=True, exist_ok=True)
    paths = index_paths(root)
    if not paths:
        return
    subprocess.run(
        ["git", "checkout-index", "-z", "--stdin", f"--prefix={destination.as_posix().rstrip('/')}/"],
        cwd=root,
        input="\0".join(paths) + "\0",
        text=True,
        check=True,
    )


def staged_page_text(root: Path, path: str) -> str | None:
    """The staged bytes of ``path``, or None when it is not in the index."""
    try:
        return git("show", f":{path}", cwd=root)
    except subprocess.CalledProcessError:
        return None


def apply_snapshot(
    root: Path,
    snapshot: Path,
    generated_slugs: frozenset[str],
    staged_pages: frozenset[str] = frozenset(),
) -> tuple[list[str], list[str], list[str]]:
    """Write the snapshot's pages back and report (to_stage, to_remove, overwritten).

    Every page the snapshot produced is returned for staging, even when the
    bytes already match on disk: the page can exist untracked (someone ran a
    docs build before staging the example) and comparing the working tree alone
    would leave the source committed without it. Redundant writes are still
    skipped, which is a separate concern from what reaches the index.

    A page the contributor staged is left alone. Rewriting it would replace the
    text in the working tree and `git add` would then replace it in the index
    too, so a typed edit to a generated page would be gone with no way back;
    such a page comes back in ``overwritten`` and nothing is written at all.

    A page the snapshot did not produce is removed only if git tracks it and its
    slug is one the generator produces. `docs/user_guide/examples/` also holds
    hand-written pages for model-specific examples, which the generator does not
    produce and must never delete.
    """
    produced_root = snapshot / GENERATED_PAGE_PREFIX
    target_root = root / GENERATED_PAGE_PREFIX
    writes: list[tuple[Path, str]] = []
    to_stage: list[str] = []
    overwritten: list[str] = []
    produced: set[str] = set()
    if produced_root.is_dir():
        for page in sorted(produced_root.rglob("*.md")):
            relative = page.relative_to(produced_root).as_posix()
            produced.add(relative)
            path = f"{GENERATED_PAGE_PREFIX}{relative}"
            text = page.read_text(encoding="utf-8")
            staged = staged_page_text(root, path) if path in staged_pages else None
            if staged is not None and staged != text:
                overwritten.append(path)
                continue
            writes.append((target_root / relative, text))
            to_stage.append(path)

    nav_source = snapshot / NAV_FILE
    if nav_source.exists():
        nav_text = nav_source.read_text(encoding="utf-8")
        writes.append((root / NAV_FILE, nav_text))
        to_stage.append(NAV_FILE)

    if overwritten:
        return [], [], overwritten

    for destination, text in writes:
        if destination.exists() and destination.read_text(encoding="utf-8") == text:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")

    tracked = {path for path in git("ls-files", "-z", "--", GENERATED_PAGE_PREFIX, cwd=root).split("\0") if path}
    to_remove: list[str] = []
    if target_root.is_dir():
        for page in sorted(target_root.rglob("*.md")):
            relative = page.relative_to(target_root).as_posix()
            path = f"{GENERATED_PAGE_PREFIX}{relative}"
            if relative not in produced and path in tracked and Path(relative).stem in generated_slugs:
                to_remove.append(path)
    return to_stage, to_remove, []


@contextmanager
def generator_importable(root: Path):
    """Make the mkdocs hook importable, then put sys.path back."""
    hook_dir = str(root / GENERATOR_HOOK_DIR)
    sys.path.insert(0, hook_dir)
    try:
        yield
    finally:
        sys.path.pop(0)


def generator_slugs(root: Path) -> frozenset[str] | None:
    """Slugs of the pages the generator writes, or None when it cannot load.

    Only pages whose stem is in ``GENERAL_EXAMPLE_SLUGS`` are machine-written;
    the rest of docs/user_guide/examples/ is hand-written model documentation
    that contributors are expected to edit. The caller treats every staged page
    as generated when this returns None, so the reject path keeps working in a
    tree where the generator's dependencies are missing.
    """
    try:
        with generator_importable(root):
            import generate_examples
    except Exception:  # noqa: BLE001 - no generator, no way to tell pages apart
        return None
    return generate_examples.GENERAL_EXAMPLE_SLUGS


def regenerate(root: Path, staged_pages: frozenset[str] = frozenset()) -> tuple[list[str], list[str], list[str]]:
    """Regenerate the pages from the index and report what moved.

    The generator reads directories, so running it against the working tree
    would also pick up an untracked example README and publish it. It runs over
    an exported index snapshot instead, and only that snapshot's output is
    written back.

    The generator imports ``regex`` and ``yaml``. If either is missing, the
    hook's ``additional_dependencies`` are incomplete — that is a bug in this
    hook's setup, not in the contributor's commit, so say so plainly instead of
    letting a bare ModuleNotFoundError surface.
    """
    with tempfile.TemporaryDirectory(prefix="sync-example-docs-") as temporary:
        # Resolved: on macOS the temp directory is under /var/folders, and /var is a
        # symlink to /private/var. The generator resolves the link targets it rewrites
        # and then calls relative_to() on this root, so an unresolved root makes every
        # relative link fail with a ValueError.
        snapshot = Path(temporary).resolve()
        export_index(root, snapshot)
        try:
            with generator_importable(root):
                import generate_examples

                generate_examples.ROOT_DIR = snapshot
                generate_examples.EXAMPLE_DIR = snapshot / EXAMPLES_PREFIX
                generate_examples.EXAMPLE_DOC_DIR = snapshot / GENERATED_PAGE_PREFIX
                generate_examples.NAV_FILE = snapshot / NAV_FILE
                # The display names are read once at import, from the working
                # tree. Point the file at the snapshot and reload, or the page
                # titles come from whatever the contributor has open. A manifest
                # missing from the index keeps the working-tree copy, so a commit
                # that only touches examples/ cannot start failing on this.
                snapshot_names = snapshot / EXAMPLES_PREFIX / "model_display_names.yml"
                if snapshot_names.exists():
                    generate_examples.MODEL_DISPLAY_NAMES_FILE = snapshot_names
                    generate_examples.MODEL_DISPLAY_NAMES = generate_examples.load_model_display_names()
                generate_examples.on_startup("build", False)
                generated_slugs = generate_examples.GENERAL_EXAMPLE_SLUGS
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"the mkdocs generator needs '{exc.name}', which this hook does not "
                f"install. Add it to additional_dependencies under the "
                f"'sync-example-docs' entry in .pre-commit-config.yaml."
            ) from exc
        return apply_snapshot(root, snapshot, generated_slugs, staged_pages)


def check_drift(root: Path) -> int:
    """Regenerate from the committed tree and report pages that would change.

    The hook works from the index, so under pre-commit's `--all-files` on a fresh
    checkout there is nothing staged and it returns without doing anything: a hand
    edit of a generated page passes CI and the docs build overwrites it. This mode
    answers the other question — is what is committed what the generator produces?

    The regenerated writes are reverted before returning, so the tree is left exactly
    as it was found. A dirty tree is refused rather than reverted: those edits are the
    contributor's, not ours.
    """
    paths = [GENERATED_PAGE_PREFIX, NAV_FILE]
    if [line for line in git("status", "--porcelain", "--", *paths, cwd=root).splitlines() if line]:
        print(
            "error: --check regenerates in place, so it needs a clean tree; commit or "
            "stash your edits to the example pages and docs/.nav.yml first.",
            file=sys.stderr,
        )
        return 2
    try:
        regenerate(root, frozenset())
    except Exception as exc:  # noqa: BLE001 - surface any generator failure to the user
        print(f"error: generating the example pages failed: {exc}", file=sys.stderr)
        return 1
    drift = [line for line in git("status", "--porcelain", "--", *paths, cwd=root).splitlines() if line]
    # Put the tree back whatever happens next: a check that leaves edits behind is worse
    # than no check at all.
    subprocess.run(["git", "checkout", "--", *paths], cwd=root, check=False)
    for line in drift:
        if line.startswith("?? "):
            (root / line[3:].strip()).unlink(missing_ok=True)
    if not drift:
        return 0
    print("error: the committed example pages do not match examples/:", file=sys.stderr)
    for line in drift:
        print(f"  {line}", file=sys.stderr)
    print(
        "\nRun the hook locally and commit what it stages: `pre-commit run sync-example-docs --files examples/`.",
        file=sys.stderr,
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = repo_root()
    if "--check" in argv:
        return check_drift(root)
    staged = staged_files(root)

    examples_staged = [f for f in staged if f.startswith(EXAMPLES_PREFIX)]
    pages_staged = [f for f in staged if f.startswith(GENERATED_PAGE_PREFIX)]
    nav_staged = NAV_FILE in staged

    # The pages the generator writes are always off-limits without an examples/
    # change; the hand-written pages next to them are not. docs/.nav.yml is only
    # off-limits when the staged edit touches the block the generator owns; a
    # navigation entry for a hand-written page is fine.
    #
    # Loading the generator is only needed to tell those two kinds of page
    # apart, so it is done only when a page is staged. A commit that touches
    # docs/.nav.yml alone, or nothing at all, must not pay for the import: the
    # import reads the display-name manifest and can fail for reasons that have
    # nothing to do with the commit. When it cannot load, every staged page is
    # treated as generated, which keeps the reject path working in a tree where
    # the generator's dependencies are missing.
    slugs = generator_slugs(root) if pages_staged else None
    blocked = [path for path in pages_staged if slugs is None or Path(path).stem in slugs]
    if nav_staged and not examples_staged and nav_generated_block_changed(root):
        blocked.append(NAV_FILE)

    if blocked and not examples_staged:
        print(
            "error: these files are generated, edit the sources in examples/ instead:",
            file=sys.stderr,
        )
        for path in blocked:
            print(f"  {path}", file=sys.stderr)
        print(
            "\nThe next generation overwrites anything typed here. Change the "
            "README under examples/ and commit it; this hook updates the pages.",
            file=sys.stderr,
        )
        return 1

    if not examples_staged:
        return 0

    try:
        to_stage, to_remove, overwritten = regenerate(root, frozenset(pages_staged))
    except Exception as exc:  # noqa: BLE001 - surface any generator failure to the user
        print(
            f"error: generating the example pages failed: {exc}",
            file=sys.stderr,
        )
        print(
            "\nThis is the hook failing, not something wrong with your commit. To commit "
            "without it, run it again with SKIP=sync-example-docs (Windows: "
            "set SKIP=sync-example-docs) and paste the error above into an issue.",
            file=sys.stderr,
        )
        return 1

    if overwritten:
        print(
            "error: these pages are generated and your staged edit would be lost:",
            file=sys.stderr,
        )
        for path in overwritten:
            print(f"  {path}", file=sys.stderr)
        print(
            "\nThe README under examples/ is the source of these pages: move what you "
            "wrote there. Nothing was changed on disk or in the index.",
            file=sys.stderr,
        )
        return 1

    if not to_stage and not to_remove:
        return 0

    if to_stage:
        subprocess.run(["git", "add", "--", *to_stage], cwd=root, check=True)
    if to_remove:
        subprocess.run(["git", "rm", "-f", "--", *to_remove], cwd=root, check=True)

    print("Synced the example pages with examples/:")
    for path in to_stage:
        print(f"  staged:  {path}")
    for path in to_remove:
        print(f"  removed: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
