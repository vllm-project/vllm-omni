# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check shell examples for removed vLLM serve flags."""

import re
import shlex
import sys
from pathlib import Path

SHELL_FENCES = {"bash", "sh", "shell", "console", "shell-session", "zsh"}
FENCE = re.compile(r"^\s*(`{3,}|~{3,})\s*(\S*)")
SERVE = re.compile(r"^\s*(?:\$\s+)?(?:[\w./-]+=\S+\s+)*(?:uv run\s+)?(?:\S*/)?vllm\s+serve(?=\s|$)")
CONTINUATION = re.compile(r"\\\r?\n")


def check_file(path: Path) -> bool:
    markdown = path.suffix == ".md"
    fence = ""
    shell = not markdown
    command = ""
    start = 0
    failed = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(keepends=True), 1):
        match = FENCE.match(line) if markdown else None
        if match:
            delimiter, language = match.groups()
            if not fence:
                fence = delimiter
                shell = language in SHELL_FENCES or not language
            elif delimiter.startswith(fence) and not language:
                fence = ""
                shell = False
                command = ""
            continue
        if not shell:
            continue
        if not command:
            start = number
        command += line
        if CONTINUATION.search(line):
            continue
        logical_line = CONTINUATION.sub("", command)
        command = ""
        if not SERVE.match(logical_line):
            continue
        try:
            lexer = shlex.shlex(logical_line, posix=True, punctuation_chars=";&|")
            lexer.whitespace_split = True
            argv = list(lexer)
        except ValueError:
            continue
        for arg in argv:
            if arg and all(char in ";&|" for char in arg):
                break
            if arg.partition("=")[0] != "--stage-configs-path":
                continue
            print(
                f"{path}:{start}: Replace --stage-configs-path with --deploy-config and check the deploy YAML format."
            )
            failed = True
            break
    return failed


def main(paths: list[str]) -> int:
    failed = False
    for filename in paths:
        failed |= check_file(Path(filename))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
