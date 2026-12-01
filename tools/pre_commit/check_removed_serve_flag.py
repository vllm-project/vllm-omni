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
REMOVED_FLAG = "--stage-configs-path"
CONTINUATION = re.compile(r"\\\r?\n")


def has_removed_flag(command: str) -> bool:
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|")
    lexer.whitespace_split = True
    try:
        for arg in lexer:
            if arg and all(char in ";&|" for char in arg):
                return False
            if arg.partition("=")[0] == REMOVED_FLAG:
                return True
    except ValueError:
        return lexer.token.partition("=")[0] == REMOVED_FLAG
    return False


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
        if has_removed_flag(logical_line):
            print(f"{path}:{start}: Replace {REMOVED_FLAG} with --deploy-config and check the deploy YAML format.")
            failed = True
    return failed


def main(paths: list[str]) -> int:
    failed = False
    for filename in paths:
        failed |= check_file(Path(filename))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
