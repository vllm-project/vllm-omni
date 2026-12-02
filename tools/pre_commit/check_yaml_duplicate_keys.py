# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check explicit YAML keys and deprecated deployment settings."""

import sys
from collections.abc import Iterator
from pathlib import Path

import yaml
from git_baseline import check_new_findings
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode, ScalarNode, SequenceNode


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
        try:
            with Path(filename).open(encoding="utf-8") as stream:
                for _ in yaml.load_all(stream, Loader=UniqueKeyLoader):
                    pass
        except yaml.YAMLError as exc:
            print(exc)
            failed = True
        else:
            path = Path(filename).as_posix()
            if path.startswith("vllm_omni/deploy/"):
                deploy_paths.append(path)
    return int(failed) | check_new_findings(deploy_paths, _deprecated_deploy_fields)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
