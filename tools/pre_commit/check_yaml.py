# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check YAML syntax and explicit keys."""

import sys
from pathlib import Path

import yaml
from pre_commit_hooks.check_yaml import main as check_yaml_syntax
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode


class UniqueKeyLoader(yaml.SafeLoader):
    def construct_document(self, node: yaml.Node) -> object:
        self.checked_mappings: set[MappingNode] = set()
        return super().construct_document(node)

    def flatten_mapping(self, node: MappingNode) -> None:
        if node in self.checked_mappings:
            return
        self.checked_mappings.add(node)
        self.check_explicit_keys(node)
        super().flatten_mapping(node)

    def check_explicit_keys(self, node: MappingNode) -> None:
        seen: dict[object, int] = {}
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                key = ()  # Merge directives are distinct from quoted "<<".
            elif key_node.tag == "tag:yaml.org,2002:value":
                key = key_node.value
            else:
                key = self.construct_object(key_node)

            try:
                first_line = seen.get(key)
            except TypeError as exc:
                raise ConstructorError(None, None, "mapping keys must be hashable", key_node.start_mark) from exc
            if first_line is not None:
                raise ConstructorError(
                    None,
                    None,
                    f"duplicate key {key_node.value!r} (first defined on line {first_line}); keep one definition",
                    key_node.start_mark,
                )
            seen[key] = key_node.start_mark.line + 1


def main(paths: list[str]) -> int:
    failed = False
    for filename in paths:
        if check_yaml_syntax(["--unsafe", "--", filename]):
            failed = True
            continue
        path = Path(filename).as_posix()
        if not path.startswith((".buildkite/", "vllm_omni/deploy/")):
            continue
        try:
            with Path(filename).open(encoding="utf-8") as stream:
                for _ in yaml.load_all(stream, Loader=UniqueKeyLoader):
                    pass
        except yaml.YAMLError as exc:
            print(exc)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
