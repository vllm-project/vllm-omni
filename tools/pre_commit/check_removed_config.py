# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check for removed serve flags and deprecated deploy settings."""

import re
import shlex
import sys
from collections.abc import Iterator
from pathlib import Path

import yaml
from git_baseline import check_new_findings
from yaml.nodes import MappingNode, ScalarNode, SequenceNode

SHELL_FENCES = {"bash", "sh", "shell", "console", "shell-session", "zsh"}
FENCE = re.compile(r"^\s*(`{3,}|~{3,})\s*(\S*)")
SERVE = re.compile(r"^\s*(?:\$\s+)?(?:[\w./-]+=\S+\s+)*(?:uv run\s+)?(?:\S*/)?vllm\s+serve(?=\s|$)")
REMOVED_FLAG = "--stage-configs-path"
CONTINUATION = re.compile(r"\\\r?\n")
SHELL_BOUNDARY = re.compile(
    r"""\\.|'(?:[^']*)(?:'|$)|"(?:\\.|[^"\\])*(?:\\?$|")|(?<![^\s;&|])#.*|(?P<separator>[;&|]+)"""
)


def _shell_commands(line: str) -> Iterator[str]:
    start = 0
    for match in SHELL_BOUNDARY.finditer(line):
        if match.lastgroup == "separator":
            yield line[start : match.start()]
            start = match.end()
    yield line[start:]


def has_removed_flag(command: str) -> bool:
    lexer = shlex.shlex(command, posix=True)
    lexer.whitespace_split = True
    try:
        for arg in lexer:
            if arg.partition("=")[0] == REMOVED_FLAG:
                return True
    except ValueError:
        return lexer.token.partition("=")[0] == REMOVED_FLAG
    return False


def _check_serve_commands(path: Path) -> bool:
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
        if any(SERVE.match(part) and has_removed_flag(part) for part in _shell_commands(logical_line.rstrip("\r\n"))):
            print(f"{path}:{start}: Replace {REMOVED_FLAG} with --deploy-config and check the deploy YAML format.")
            failed = True
    return failed


def _mapping(node: yaml.Node | None) -> dict[str, yaml.Node]:
    if not isinstance(node, MappingNode):
        return {}
    return {key.value: value for key, value in node.value if isinstance(key, ScalarNode)}


def _deprecated_deploy_fields(path: str, source: bytes) -> Iterator[tuple[int, str, str]]:
    if not path.startswith("vllm_omni/deploy/"):
        return
    try:
        config = _mapping(yaml.compose(source, Loader=yaml.SafeLoader))
    except yaml.YAMLError as exc:
        raise ValueError(str(exc)) from exc

    for section, replacement in (("stage_args", "engine_args.max_num_seqs"), ("stages", "max_num_seqs")):
        stages = config.get(section)
        if not isinstance(stages, SequenceNode):
            continue
        for index, stage in enumerate(stages.value):
            fields = _mapping(stage)
            limit = _mapping(fields.get("runtime")).get("max_batch_size")
            if limit is None:
                continue
            stage_id = fields.get("stage_id")
            stage_key = stage_id.value if isinstance(stage_id, ScalarNode) else index
            yield (
                limit.start_mark.line + 1,
                f"{section}:{stage_key}",
                f"Move deprecated runtime.max_batch_size to {replacement} in the stage configuration.",
            )


def main(paths: list[str]) -> int:
    failed = False
    deploy_paths = []
    for filename in paths:
        path = Path(filename)
        if path.suffix in {".yaml", ".yml"}:
            if path.as_posix().startswith("vllm_omni/deploy/"):
                deploy_paths.append(path.as_posix())
        elif path.suffix in {".md", ".sh", ".bash"}:
            failed |= _check_serve_commands(path)
    return int(failed) | check_new_findings(deploy_paths, _deprecated_deploy_fields)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
