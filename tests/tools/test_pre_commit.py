# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from tools.pre_commit import check_buildkite, check_marks, check_source_provenance, check_tts_adapter, git_baseline

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

REPO_ROOT = Path(__file__).resolve().parents[2]
REMOVED_CONFIG_CHECKER = REPO_ROOT / "tools" / "pre_commit" / "check_removed_config.py"


def _count(src: str) -> int:
    return len(check_tts_adapter._model_type_branches(ast.parse(src)))


@pytest.mark.parametrize(
    ("label", "src", "expected"),
    [
        ("direct comparison", 'if self._tts_model_type == "foo": pass', 1),
        ("negated comparison", 'if self._tts_model_type != "foo": pass', 1),
        ("membership test", 'if self._tts_model_type in ("a", "b"): pass', 1),
        ("local alias", 'kind = self._tts_model_type\nif kind == "foo": pass', 1),
        ("getattr read", 'if getattr(self, "_tts_model_type") == "foo": pass', 1),
        ("getattr with default", 'if getattr(self, "_tts_model_type", None) == "foo": pass', 1),
        ("match statement counts each case", 'match self._tts_model_type:\n case "a": pass\n case _: pass', 2),
        ("alias then match", 'k = getattr(self, "_tts_model_type")\nmatch k:\n case "a": pass', 1),
        ("unrelated attribute is ignored", 'if self._other == "foo": pass', 0),
        ("unrelated local is ignored", 'kind = self._backend\nif kind == "foo": pass', 0),
    ],
)
def test_branch_detection(label, src, expected):
    assert _count(src) == expected, label


def test_dict_dispatch_is_a_known_gap():
    assert _count('TABLE = {"foo": 1}\nvalue = TABLE[self._tts_model_type]') == 0


def test_gate_passes_on_current_tree():
    assert check_tts_adapter.main([]) == 0


def test_budgets_are_not_exceeded():
    serving = REPO_ROOT / "vllm_omni" / "entrypoints" / "openai" / "serving_speech.py"
    assert (
        len(check_tts_adapter._model_type_branches(ast.parse(serving.read_text())))
        <= check_tts_adapter.MAX_MODEL_TYPE_BRANCHES
    )


@pytest.mark.parametrize("kind", ["offline", "online"])
def test_common_diffusion_marks_are_checked_in_helper(kind, monkeypatch):
    path = f"tests/model_tests/diffusion/test_common_{kind}.py"
    assert check_marks.get_files_missing_markers([path]) == {}

    read_file = check_marks.read_test_file
    monkeypatch.setattr(
        check_marks,
        "read_test_file",
        lambda filename: "" if filename.endswith("case_filtering.py") else read_file(filename),
    )
    assert check_marks.get_files_missing_markers([path]) == {path: ["Level", "Hardware"]}


@pytest.mark.parametrize(
    "path",
    [
        "tests/dfx/reliability/test_qwen3_omni.py",
        "tests/dfx/reliability/test_wan22.py",
        "tests/dfx/reliability/test_hunyuan_image.py",
        "tests/dfx/reliability/test_minicpmo_4_5.py",
    ],
)
def test_reliability_model_files_carry_marks(path):
    assert check_marks.get_files_missing_markers([path]) == {}


def test_unrelated_tests_cannot_inherit_diffusion_marks(monkeypatch):
    path = "tests/test_missing_marks.py"
    monkeypatch.setattr(check_marks, "read_test_file", lambda filename: "get_parametrized_options(settings)")
    assert check_marks.get_files_missing_markers([path]) == {path: ["Level", "Hardware"]}


def test_bare_platform_mark_is_rejected(monkeypatch):
    path = "tests/test_bare_platform.py"
    for name in ("cuda", "npu", "gpu", "musa", "rocm", "xpu"):
        bare = "pytest.mark." + name
        monkeypatch.setattr(
            check_marks,
            "read_test_file",
            lambda filename, bare=bare: f"pytestmark = [pytest.mark.core_model, {bare}]\n",
        )
        assert check_marks.get_files_missing_markers([path]) == {path: ["Bare platform"]}


def test_cpu_mark_is_allowed(monkeypatch):
    path = "tests/test_cpu_mark.py"
    monkeypatch.setattr(
        check_marks,
        "read_test_file",
        lambda filename: "pytestmark = [pytest.mark.core_model, pytest.mark.cpu]\n",
    )
    assert check_marks.get_files_missing_markers([path]) == {}


def test_platform_and_sku_mentions_in_comments_and_strings_are_ignored(monkeypatch):
    path = "tests/test_cpu_mark.py"
    platform = "pytest.mark." + "cuda"
    sku = "pytest.mark." + "H100"
    sources = [
        f"pytestmark = [pytest.mark.core_model, pytest.mark.cpu]\n# GPU counterpart uses {platform}\n",
        f'pytestmark = [pytest.mark.core_model, pytest.mark.cpu]\nNOTE = "{platform}"\n',
        f'"""Document {platform} and {sku} here."""\npytestmark = [pytest.mark.core_model, pytest.mark.cpu]\n',
        "pytestmark = [pytest.mark.core_model]\n"
        f"# Do not write {sku} by hand.\n"
        "@hardware_test(res={'cuda': 'L4'}, num_cards=1)\n",
    ]
    for source in sources:
        monkeypatch.setattr(check_marks, "read_test_file", lambda filename, source=source: source)
        assert check_marks.get_files_missing_markers([path]) == {}


def test_cuda_sku_helper_is_accepted(monkeypatch):
    path = "tests/test_cuda_sku.py"
    monkeypatch.setattr(
        check_marks,
        "read_test_file",
        lambda filename: "pytestmark = [pytest.mark.core_model]\n\n@hardware_test(res={'cuda': 'L4'}, num_cards=1)\n",
    )
    assert check_marks.get_files_missing_markers([path]) == {}


@pytest.mark.parametrize(
    "source",
    [
        '@hardware_test(res={"rocm": "mi300_1"})\ndef test_transfer(): pass',
        '@hardware_marks(res={"rocm": "MI325"})\ndef test_transfer(): pass',
        '@hardware_test({"cuda": "H100"})\ndef test_transfer(): pass',
        '@hardware_test(res={"cuda": "H100"}, unknown=True)\ndef test_transfer(): pass',
        '@hardware_test(res={"cuda": "H100"}, num_cards=True)\ndef test_transfer(): pass',
        '@hardware_test(res={"cuda": "H100"}, num_cards=None)\ndef test_transfer(): pass',
        "@hardware_test(res=None)\ndef test_transfer(): pass",
        "@hardware_test(res={})\ndef test_transfer(): pass",
        "@hardware_test()\ndef test_transfer(): pass",
        '@hardware_test(res={"cpu": "MI325"})\ndef test_transfer(): pass',
        '@hardware_test(res={"rocm": ["MI325"]})\ndef test_transfer(): pass',
        '@hardware_test(res={"cuda": "H100"}, num_cards={"rocm": 1})\ndef test_transfer(): pass',
        'pytestmark = hardware_marks(res={"cuda": "H100", "rocm": "MI325"}, '
        'num_cards={"cuda": 2, "rocm": 1})\ndef test_transfer(): pass',
        "from tests.helpers.mark import hardware_marks as marks\n"
        '@marks(res={"rocm": "MI325"})\nclass TestTransfer: pass',
        'def collection_marks():\n    return hardware_marks(res={"rocm": "mi300_1"})',
    ],
)
def test_hardware_contract_rejects_collection_failures(source):
    assert check_marks.hardware_contract_errors(source) == ["Invalid hardware helper"]


def test_invalid_hardware_contract_is_wired_into_hook(monkeypatch):
    source = '@pytest.mark.core_model\n@hardware_marks(res={"rocm": "MI325"})\ndef test_transfer(): pass\n'
    path = "tests/test_invalid_hardware_helper.py"
    monkeypatch.setattr(check_marks, "read_test_file", lambda filename: source)
    assert check_marks.get_files_missing_markers([path]) == {path: ["Invalid hardware helper"]}


def test_valid_helper_alias_satisfies_marker_presence_check(monkeypatch):
    source = (
        "from tests.helpers.mark import hardware_test as hw\n"
        '@pytest.mark.core_model\n@hw(res={"rocm": "MI325"})\ndef test_x(): pass'
    )
    path = "tests/test_alias.py"
    monkeypatch.setattr(check_marks, "read_test_file", lambda filename: source)
    assert check_marks.get_files_missing_markers([path]) == {}


@pytest.mark.parametrize(
    "source",
    [
        "pytestmark = [pytest.mark.cpu]\n@pytest.mark.cuda\ndef test_graph(): pass",
        'pytestmark = pytest.mark.cpu\n@hardware_test(res={"rocm": "MI325"})\ndef test_transfer(): pass',
        'pytestmark = pytest.mark.cpu\n@hardware_test(res={"npu": "A3"})\ndef test_transfer(): pass',
        "pytestmark: list = [pytest.mark.gpu]\n@pytest.mark.cpu\ndef test_reference(): pass",
        "class TestTransfer:\n    pytestmark = pytest.mark.cpu\n"
        '    @hardware_test(res={"rocm": "MI325"})\n    def test_transfer(self): pass',
        "pytestmark = pytest.mark.cpu\n"
        '@pytest.mark.parametrize("case", [pytest.param(1, marks=hardware_marks(res={"cuda": "L4"}))])\n'
        "def test_transfer(case): pass",
    ],
)
def test_hardware_contract_rejects_inherited_cpu_accelerator_marks(source):
    assert check_marks.hardware_contract_errors(source) == ["Conflicting CPU/accelerator marks"]


@pytest.mark.parametrize(
    "source",
    [
        '@hardware_test(res={"cuda": ["H100", "B200"], "rocm": "MI325"})\ndef test_transfer(): pass',
        'pytestmark = hardware_marks(res={"rocm": "MI325"}, num_cards=1)\ndef test_transfer(): pass',
        'cases = [pytest.param(1, marks=hardware_marks(res={"cuda": "L4"}, num_cards=2))]',
        '@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, '
        'num_cards={"cuda": 2, "rocm": 1})\ndef test_distributed(): pass',
        '@pytest.mark.cpu\ndef test_plan(): pass\n@hardware_test(res={"rocm": "MI325"})\ndef test_transfer(): pass',
        "@hardware_test(res=resource_map, num_cards=card_count)\ndef test_dynamic(): pass",
        "def test_invalid_resource():\n    with pytest.raises(ValueError):\n"
        '        hardware_marks(res={"rocm": "mi300_1"})',
        "pytestmark = pytest.mark.cpu\ndef test_helper_decorates_a_probe():\n"
        '    @hardware_test(res={"rocm": "MI325"})\n    def test_probe(): pass',
        '@hardware_test(res={"rocm": "MI325"})\nclass TestTransfer:\n    def test_transfer(self): pass',
        "@pytest.mark.parametrize(\n"
        '    "device",\n'
        '    [pytest.param("cpu", marks=pytest.mark.cpu),\n'
        '     pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4"}))],\n'
        ")\ndef test_transfer(device): pass",
    ],
)
def test_hardware_contract_preserves_valid_cpu_and_accelerator_selections(source):
    assert check_marks.hardware_contract_errors(source) == []


def test_hardware_contract_rejects_rocm_and_nvidia_only():
    source = '@pytest.mark.nvidia_only\n@hardware_test(res={"cuda": "L4", "rocm": "MI325"})\ndef test_kernel(): pass'
    assert check_marks.hardware_contract_errors(source) == ["Conflicting rocm/nvidia_only marks"]


def test_hardware_contract_keeps_separate_nvidia_and_rocm_params():
    source = (
        "@pytest.mark.parametrize(\n"
        '    "case",\n'
        "    [pytest.param(1, marks=pytest.mark.nvidia_only),\n"
        '     pytest.param(2, marks=hardware_marks(res={"rocm": "MI325"}))],\n'
        ")\ndef test_kernel(case): pass"
    )
    assert check_marks.hardware_contract_errors(source) == []


def test_hardware_contract_combines_class_and_method_parameter_marks():
    source = (
        "@pytest.mark.parametrize(\n"
        '    "backend",\n'
        '    [pytest.param("rocm", marks=hardware_marks(res={"rocm": "MI325"}))],\n'
        ")\nclass TestKernel:\n"
        "    @pytest.mark.parametrize(\n"
        '        "dependency",\n'
        '        [pytest.param("nvidia", marks=pytest.mark.nvidia_only)],\n'
        "    )\n"
        "    def test_kernel(self, backend, dependency): pass"
    )
    assert check_marks.hardware_contract_errors(source) == ["Conflicting rocm/nvidia_only marks"]


def test_hardware_contract_combines_stacked_parameter_marks():
    source = (
        "@pytest.mark.parametrize(\n"
        '    "backend",\n'
        '    [pytest.param("rocm", marks=hardware_marks(res={"rocm": "MI325"}))],\n'
        ")\n"
        "@pytest.mark.parametrize(\n"
        '    "dependency",\n'
        '    [pytest.param("nvidia", marks=pytest.mark.nvidia_only)],\n'
        ")\n"
        "def test_kernel(backend, dependency): pass"
    )
    assert check_marks.hardware_contract_errors(source) == ["Conflicting rocm/nvidia_only marks"]


def test_existing_mixed_cpu_cuda_params_remain_per_item():
    source = check_marks.read_test_file("tests/model_executor/models/ming_tts/test_fused_istft.py")
    assert source is not None
    assert "Conflicting CPU/accelerator marks" not in check_marks.hardware_contract_errors(source)


@pytest.mark.parametrize("separator", [" ", "="], ids=["separate-value", "equals-value"])
def test_rejects_removed_flag_with_unclosed_quote(tmp_path: Path, separator: str) -> None:
    script = tmp_path / "serve.sh"
    script.write_text(f'vllm serve model --stage-configs-path{separator}"unclosed\n', encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(REMOVED_CONFIG_CHECKER), str(script)], capture_output=True, text=True, check=False
    )

    assert result.returncode == 1
    assert "Replace --stage-configs-path with --deploy-config" in result.stdout


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("vllm serve a && vllm serve b --stage-configs-path cfg.yaml", 1),
        ('echo ready; vllm serve b --stage-configs-path="unclosed', 1),
        ("vllm serve a | echo --stage-configs-path cfg.yaml", 0),
        ('echo "hello; vllm serve b --stage-configs-path cfg.yaml"', 0),
        ("echo ready # ; vllm serve b --stage-configs-path cfg.yaml", 0),
    ],
)
def test_removed_flag_in_shell_command_lists(tmp_path, command, expected):
    script = tmp_path / "serve.sh"
    script.write_text(command + "\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(REMOVED_CONFIG_CHECKER), str(script)], capture_output=True, check=False
    )

    assert result.returncode == expected


@pytest.mark.parametrize(("source", "expected"), [("pass", 0), ("(", 1), ("import pickle", 1)])
def test_invalid_old_baseline_still_checks_current_source(tmp_path, monkeypatch, source, expected):
    path = tmp_path / "sample.py"
    path.write_text(source, encoding="utf-8")
    filename = str(path)
    monkeypatch.delenv("VLLM_OMNI_PRE_COMMIT_FULL_SCAN", raising=False)
    monkeypatch.setattr(git_baseline, "_git_baseline", lambda: ("HEAD", {filename}, {filename: filename}))
    monkeypatch.setattr(git_baseline.subprocess, "check_output", lambda _: b"(")

    def detect(_, content):
        for node in ast.parse(content).body:
            if isinstance(node, ast.Import):
                yield node.lineno, "import", "unexpected import"

    assert git_baseline.check_new_findings([filename], detect) == expected


def test_git_baseline_skips_unchanged_and_compares_renames(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for name in ("VLLM_OMNI_PRE_COMMIT_FULL_SCAN", "PRE_COMMIT_FROM_REF", "PRE_COMMIT_TO_REF"):
        monkeypatch.delenv(name, raising=False)
    old_path = tmp_path / "old.py"
    new_path = tmp_path / "renamed.py"
    source = "# Existing file content\n" * 10 + "import pickle\n"
    old_path.write_text(source, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], check=True)
    subprocess.run(["git", "add", old_path.name], check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.test",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "Baseline",
        ],
        check=True,
    )
    inspected = []

    def detect(filename, content):
        inspected.append(filename)
        for line, statement in enumerate(content.splitlines(), 1):
            if statement == b"import pickle":
                yield line, "pickle", "unexpected import"

    assert git_baseline.check_new_findings([old_path.name], detect) == 0
    assert inspected == []

    subprocess.run(["git", "mv", old_path.name, new_path.name], check=True)
    assert git_baseline.check_new_findings([new_path.name], detect) == 0
    assert inspected == [old_path.name, new_path.name]
    assert capsys.readouterr().out == ""

    new_path.write_text(source + "import pickle\n", encoding="utf-8")
    assert git_baseline.check_new_findings([new_path.name], detect) == 1
    assert capsys.readouterr().out == f"{new_path.name}:12: unexpected import\n"


def test_cuda_buildkite_preset_card_limit():
    check_buildkite._check_cuda_presets({"steps": [{"mirror_hardwares": "l4_4"}]})
    with pytest.raises(ValueError, match="h100_8.*8 GPUs"):
        check_buildkite._check_cuda_presets({"steps": [{"mirror_hardwares": "h100_8"}]})


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        ([{"key": "a", "depends_on": "upload-ready-pipeline"}, {"key": "b", "depends_on": "a"}], []),
        ([{"key": "a", "depends_on": "b"}, {"key": "b", "depends_on": "a"}], ["dependency cycle blocks: a, b"]),
        ([{"key": "a", "depends_on": {"step": "missing"}}], ["unknown dependency 'missing'"]),
        ([{"key": "a"}, {"identifier": "a"}], ["duplicate step key 'a'"]),
    ],
)
def test_cuda_buildkite_step_dependencies(steps, expected):
    path = REPO_ROOT / ".buildkite/cuda/test-ready.yml"
    assert check_buildkite._dependency_errors(path, {"steps": steps}) == expected


@pytest.mark.parametrize(("filename", "expected"), [("cuda_graph_decoder_wrapper.py", 0), ("shared_model.py", 1)])
def test_forbidden_api_cuda_allowlist(tmp_path, monkeypatch, filename, expected):
    path = Path("vllm_omni/model_executor/models/qwen3_tts") / filename
    fixture = tmp_path / path
    fixture.parent.mkdir(parents=True)
    fixture.write_text('torch.device("cuda")\n', encoding="utf-8")
    monkeypatch.setenv("VLLM_OMNI_PRE_COMMIT_FULL_SCAN", "1")
    checker = REPO_ROOT / "tools/pre_commit/check_forbidden_api.py"

    result = subprocess.run(
        [sys.executable, str(checker), path.as_posix()], cwd=tmp_path, capture_output=True, text=True, check=False
    )

    assert result.returncode == expected, result.stderr
    assert ("Use the tensor device" in result.stdout) == bool(expected)


@pytest.mark.parametrize(
    ("filename", "step", "expected"),
    [
        ("test-ready.yml", "mirror_hardwares: b200_1", "targets B200"),
        ("test-merge.yml", "command: pytest -m 'B200 and cards_1'", "targets B200"),
        ("test-merge.yml", "command: pytest -m 'L4 and not B200 and cards_1'", None),
        ("test-ready.yml", "mirror_hardwares: l4_4, command: pytest -m 'B200 and cards_1'", None),
        ("test-nightly.yml", "mirror_hardwares: b200_1", None),
        ("test-ready.yml", "source_file_dependencies: tts_qwen3_tts_function", None),
        ("test-ready.yml", "source_file_dependencies: vllm_omni/models/", "registered source_file_dependencies"),
        (
            "test-ready.yml",
            "source_file_dependencies: [tts_qwen3_tts_function, missing_key]",
            "registered source_file_dependencies",
        ),
    ],
)
def test_buildkite_pipeline_policy(filename, step, expected):
    source = ("steps: [{key: job, " + step + "}]\n").encode()
    findings = list(check_buildkite._pipeline_policy_findings(f".buildkite/cuda/{filename}", source))

    assert len(findings) == int(expected is not None)
    if expected:
        assert expected in findings[0][2]


@pytest.mark.parametrize(
    ("path", "source", "expected"),
    [
        ("config/config_factory.py", "get_config(model, trust_remote_code=True)", "trust_remote_code"),
        ("config/config_factory.py", "get_config(model, trust_remote_code=trust_remote_code)", None),
        ("config/config_factory.py", "get_config(model, trust_remote_code=False)", None),
        ("config/config_factory.py", "other_api(trust_remote_code=True)", None),
        ("distributed/omni_connectors/kv_transfer_manager.py", "Shm.SharedMemoryConnector(cfg)", "ConnectorSpec"),
        ("distributed/omni_connectors/kv_transfer_manager.py", "OmniConnectorFactory.create_connector(spec)", None),
        ("diffusion/attention/layer.py", "from .backends.sdpa import SDPABackend", "get_attn_backend_for_role"),
        ("diffusion/attention/layer.py", "from .backends.abstract import AttentionBackend", None),
    ],
)
def test_forbidden_api_architecture_policy(tmp_path, monkeypatch, path, source, expected):
    relative = Path("vllm_omni") / path
    fixture = tmp_path / relative
    fixture.parent.mkdir(parents=True)
    fixture.write_text(source + "\n", encoding="utf-8")
    monkeypatch.setenv("VLLM_OMNI_PRE_COMMIT_FULL_SCAN", "1")
    checker = REPO_ROOT / "tools/pre_commit/check_forbidden_api.py"

    result = subprocess.run(
        [sys.executable, str(checker), relative.as_posix()], cwd=tmp_path, capture_output=True, text=True, check=False
    )

    assert result.returncode == int(expected is not None), result.stderr
    if expected:
        assert expected in result.stdout


_MANUAL_CAPTURE = """\
    g.capture_begin()
    try:
        run_model()
    finally:
        g.capture_end()"""


def _run_graph_capture_check(
    monkeypatch, cwd: Path, path: Path, *, full_scan: bool
) -> subprocess.CompletedProcess[str]:
    for name in ("PRE_COMMIT_FROM_REF", "PRE_COMMIT_TO_REF"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("VLLM_OMNI_PRE_COMMIT_FULL_SCAN", "1" if full_scan else "0")
    checker = REPO_ROOT / "tools/pre_commit/check_forbidden_api.py"
    return subprocess.run(
        [sys.executable, str(checker), path.as_posix()], cwd=cwd, capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(
    ("path", "source", "expected"),
    [
        ("vllm_omni/model_executor/models/new_model/graph.py", "with torch.cuda.graph(g, pool=pool): pass", 1),
        ("vllm_omni/diffusion/new_graph.py", "with torch.cuda.graph(g): pass", 1),
        ("vllm_omni/worker/new_graph.py", "with torch.xpu.graph(g): pass", 1),
        ("vllm_omni/worker/new_graph.py", "g.capture_begin(pool=pool)", 1),
        ("vllm_omni/worker/new_graph.py", "with current_omni_platform.guarded_graph_capture(g): pass", 0),
        ("vllm_omni/worker/new_graph.py", "with pause_gc_during_capture(), torch.cuda.graph(g): pass", 0),
        ("vllm_omni/worker/new_graph.py", f"with pause_gc_during_capture():\n{_MANUAL_CAPTURE}", 0),
        ("vllm_omni/worker/new_graph.py", f"with freeze_gc_for_cudagraph_capture():\n{_MANUAL_CAPTURE}", 0),
        ("vllm_omni/worker/new_graph.py", f"if ready:\n{_MANUAL_CAPTURE}", 1),
        (
            "vllm_omni/worker/new_graph.py",
            "with pause_gc_during_capture():\n    g.capture_begin()\nrun_model()\ng.capture_end()",
            1,
        ),
        (
            "vllm_omni/worker/new_graph.py",
            "with pause_gc_during_capture():\n    g.capture_begin()\n    run_model()\n    g.capture_end()",
            1,
        ),
        (
            "vllm_omni/worker/new_graph.py",
            f"with pause_gc_during_capture():\n{_MANUAL_CAPTURE.replace('g.capture_end', 'other.capture_end')}",
            1,
        ),
        (
            "vllm_omni/worker/new_graph.py",
            "with pause_gc_during_capture():\n    capture = torch.cuda.graph(g)\nwith capture: pass",
            1,
        ),
        (
            "vllm_omni/worker/new_graph.py",
            "with pause_gc_during_capture():\n    def record():\n        with torch.cuda.graph(g): pass\nrecord()",
            1,
        ),
        (
            "vllm_omni/worker/new_graph.py",
            "with pause_gc_during_capture():\n    def record():\n        with torch.cuda.graph(g): pass\n    record()",
            1,
        ),
        (
            "vllm_omni/worker/new_graph.py",
            "def record():\n    with pause_gc_during_capture(), torch.cuda.graph(g): pass\nrecord()",
            0,
        ),
        ("vllm_omni/worker/new_graph.py", "with torch.cuda.graph(g), pause_gc_during_capture(): pass", 1),
        ("vllm_omni/worker/new_graph.py", "with pause_gc_during_capture(): pass\ng.capture_begin()", 1),
        ("vllm_omni/worker/new_graph.py", "# torch.cuda.graph(g)\ntext = 'torch.cuda.graph(g)'", 0),
        ("vllm_omni/worker/new_graph.py", "with cuda.graph(g, stream=stream): pass", 1),
        ("vllm_omni/worker/new_graph.py", "with torch.inference_mode(), self.api.graph(g): pass", 1),
        ("vllm_omni/worker/new_graph.py", "with graph_api(device).graph(g): pass", 1),
        ("vllm_omni/worker/new_graph.py", "with pause_gc_during_capture(), self.api.graph(g): pass", 0),
        ("vllm_omni/worker/new_graph.py", "context = torch.cuda.graph(g)", 1),
        ("vllm_omni/worker/new_graph.py", "output = self.graph(batch)", 0),
        ("vllm_omni/worker/new_graph.py", "with torch.npu.graph(g), npu.graph(g): pass", 0),
        ("vllm_omni/platforms/new/platform.py", "with torch.cuda.graph(g): pass", 1),
        ("tests/worker/test_new_graph.py", "with torch.cuda.graph(g): pass", 0),
    ],
)
def test_unguarded_graph_capture_is_rejected(tmp_path, monkeypatch, path, source, expected):
    fixture = tmp_path / path
    fixture.parent.mkdir(parents=True)
    fixture.write_text(source + "\n", encoding="utf-8")

    result = _run_graph_capture_check(monkeypatch, tmp_path, Path(path), full_scan=True)

    assert result.returncode == expected, result.stderr
    assert ("guarded_graph_capture" in result.stdout) == bool(expected)


def test_existing_unguarded_graph_capture_is_grandfathered_by_count(tmp_path, monkeypatch):
    path = Path("vllm_omni/model_executor/models/example/graph.py")
    fixture = tmp_path / path
    fixture.parent.mkdir(parents=True)
    fixture.write_text("with torch.cuda.graph(g): pass\n", encoding="utf-8")
    git = ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "-c", "commit.gpgsign=false"]
    for command in (["init", "-q"], ["add", "."], ["commit", "-qm", "Baseline"]):
        subprocess.run([*git, *command], cwd=tmp_path, check=True)

    edited = "import torch\n\nwith torch.cuda.graph(g, pool=pool, stream=stream): pass\n"
    fixture.write_text(edited, encoding="utf-8")
    assert _run_graph_capture_check(monkeypatch, tmp_path, path, full_scan=False).returncode == 0

    fixture.write_text(edited + "with torch.cuda.graph(other): pass\n", encoding="utf-8")
    result = _run_graph_capture_check(monkeypatch, tmp_path, path, full_scan=False)
    assert result.returncode == 1, result.stderr
    assert result.stdout.startswith(f"{path.as_posix()}:4: ")


@pytest.mark.parametrize(
    ("filename", "group", "command", "expected"),
    [
        ("test-ready.yml", "E2E Test", "pytest tests/e2e/test_qwen3_omni.py::test_run[param]", []),
        ("test-merge.yml", "E2E Test", "timeout 2m pytest tests/e2e/minimax_h3/test_generate.py", []),
        ("test-merge.yml", "E2E Test", "pytest tests/e2e/test_qwen_image_21.py tests/e2e/test_lingbot_world.py", []),
        (
            "test-ready.yml",
            "E2E Test",
            "pytest tests/e2e/test_qwen3_omni.py && pytest tests/e2e/test_lingbot_video.py",
            ["tests/e2e/test_lingbot_video.py"],
        ),
        ("test-ready.yml", "E2E Test", "pytest tests/e2e/test_qwen_image.py", ["tests/e2e/test_qwen_image.py"]),
        ("test-ready.yml", "E2E Test", "X=1 pytest tests/e2e/test_chat.py", ["tests/e2e/test_chat.py"]),
        ("test-merge.yml", "E2E Test", "env X=1 pytest tests/e2e/test_chat.py", ["tests/e2e/test_chat.py"]),
        (
            "test-ready.yml",
            "E2E Test",
            "if true; then pytest tests/e2e/test_chat.py; else pytest tests/e2e/test_qwen3_omni.py; fi",
            ["tests/e2e/test_chat.py"],
        ),
        (
            "test-merge.yml",
            "E2E Test",
            "X='two words' Y=1 timeout 2m python -m pytest tests/e2e/test_qwen3_omni.py",
            [],
        ),
        ("test-ready.yml", "E2E Test", "echo env X=1 pytest tests/e2e/test_chat.py", []),
        (
            "test-ready.yml",
            "E2E Test",
            "timeout 25m bash -c \"pytest -sv tests/e2e/test_chatterbox.py -m 'core_model and cuda'\"",
            ["tests/e2e/test_chatterbox.py"],
        ),
        (
            "test-merge.yml",
            "E2E Test",
            "bash -c 'setup && pytest tests/e2e/test_chat.py'",
            ["tests/e2e/test_chat.py"],
        ),
        ("test-ready.yml", "E2E Test", "timeout 25m bash -c 'pytest tests/e2e/test_qwen3_omni.py'", []),
        ("test-merge.yml", "E2E Test", "bash -c 'echo pytest tests/e2e/test_chat.py'", []),
        ("test-ready.yml", "E2E Test", "pytest tests/", ["tests/"]),
        (
            "test-ready.yml",
            "E2E Test",
            "pytest tests/e2e/test_qwen3_omni.py ${TEST_FILE}",
            ["${TEST_FILE}"],
        ),
        ("test-ready.yml", "E2E Test", "pytest tests/e2e/test_qwen3_omni.py --junitxml ${REPORT}", []),
        (
            "test-ready.yml",
            "E2E Test",
            "timeout ${DURATION} pytest tests/e2e/test_qwen3_omni.py -m ${MARKS} -k ${SELECTOR} --run-level ${LEVEL}",
            [],
        ),
        ("test-ready.yml", "E2E Test", "pytest -m core_model", ["<no explicit test target>"]),
        ("test-nightly.yml", "E2E Test", "pytest tests/e2e/test_lingbot_video.py", []),
        ("test-merge.yml", "Diffusion Test", "pytest tests/e2e/test_lingbot_video.py", []),
        (
            "test-merge.yml",
            "E2E Test",
            "./.buildkite/common/scripts/run_cov_split.sh --offline tests/e2e/test_qwen3_tts_base.py "
            "--online tests/e2e/test_qwen3_tts_customvoice.py",
            [],
        ),
        (
            "test-merge.yml",
            "E2E Test",
            "pytest --deselect tests/e2e/test_lingbot_video.py tests/e2e/test_hunyuan_image.py",
            [],
        ),
    ],
)
def test_ready_merge_e2e_model_targets(filename, group, command, expected):
    doc = {"steps": [{"group": f":card_index_dividers: {group}", "steps": [{"key": "e2e", "command": command}]}]}
    source = check_buildkite.yaml.safe_dump(doc).encode()
    findings = list(check_buildkite._pipeline_policy_findings(f".buildkite/cuda/{filename}", source))

    assert [message.split(" selects ", 1)[1].split(". Use ", 1)[0] for _, _, message in findings] == [
        repr(target) for target in expected
    ]


@pytest.mark.parametrize(
    ("group", "target", "rejected"),
    [
        ("E2E Test", "test_minimax_h3_image.py", False),
        ("E2E Test", "test_chatterbox.py", True),
        ("Simple Test", "test_chatterbox.py", False),
    ],
)
def test_npu_ready_e2e_model_targets(group, target, rejected):
    step = {"key": "npu", "commands": [f"pytest -sv tests/e2e/online_serving/{target} -m npu"]}
    doc = {"steps": [{"group": f":card_index_dividers: {group}", "steps": [step]}]}
    path = ".buildkite/npu/test-npu-ready.yml"
    findings = list(check_buildkite._pipeline_policy_findings(path, check_buildkite.yaml.safe_dump(doc).encode()))

    assert [key for _, key, _ in findings] == ([f"{path}:npu:tests/e2e/online_serving/{target}"] if rejected else [])


@pytest.mark.parametrize(
    ("source", "conflict"),
    [
        ('@hardware_test(res={"cuda": ["L4", "H100"]})\ndef test_case(): pass', True),
        (
            "pytestmark = [pytest.mark.core_model]\n"
            'pytestmark += hardware_marks(res={"cuda": "H100"})\n'
            '@hardware_test(res={"cuda": "L4"})\ndef test_case(): pass',
            True,
        ),
        (
            'pytestmark = hardware_marks(res={"cuda": "H100"})\n'
            '@hardware_test(res={"cuda": "L4"})\ndef test_case(): pass',
            True,
        ),
        (
            '@hardware_test(res={"cuda": "H100"})\n'
            "class TestCases:\n"
            '    @pytest.mark.parametrize("case", [pytest.param(1, marks=hardware_marks(res={"cuda": "L4"}))])\n'
            "    def test_case(self, case): pass",
            True,
        ),
        (
            '@pytest.mark.parametrize("case", [pytest.param(1, marks=hardware_marks(res={"cuda": ["L4", "H100"]}))])\n'
            "def test_case(case): pass",
            True,
        ),
        ('@hardware_test(res={"cuda": "L4"})\ndef test_case(): pass', False),
        ('@hardware_test(res={"cuda": "H100"})\ndef test_case(): pass', False),
        (
            '@pytest.mark.parametrize("case", ['
            'pytest.param(1, marks=hardware_marks(res={"cuda": "L4"})), '
            'pytest.param(2, marks=hardware_marks(res={"cuda": "H100"}))])\n'
            "def test_case(case): pass",
            False,
        ),
    ],
)
def test_l4_h100_are_mutually_exclusive_per_item(source, conflict):
    expected = [check_marks.CONFLICTING_CUDA_SKU_MARKERS] if conflict else []
    assert check_marks.hardware_contract_errors(source) == expected


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ('hf_config.architectures = ["Example"]', 1),
        ('setattr(hf_config, "architectures", ["Example"])', 1),
        ("del hf_config.architectures", 1),
        ("return hf_config.architectures", 0),
        ('cloned = copy(hf_config)\n    cloned.architectures = ["Example"]', 0),
    ],
)
def test_shared_config_is_read_only(tmp_path, monkeypatch, statement, expected):
    path = Path("vllm_omni/config/pipeline_registry.py")
    fixture = tmp_path / path
    fixture.parent.mkdir(parents=True)
    fixture.write_text(f"def resolve_pipeline_config(key, hf_config):\n    {statement}\n", encoding="utf-8")
    monkeypatch.setenv("VLLM_OMNI_PRE_COMMIT_FULL_SCAN", "1")
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools/pre_commit/check_forbidden_api.py"), path.as_posix()],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == expected, result.stderr
    assert ("Modify a local copy" in result.stdout) == bool(expected)


@pytest.mark.parametrize(
    ("path", "source", "expected"),
    [
        ("vllm_omni/model/example_vendored.py", 'print("example")\n', True),
        ("vllm_omni/model/vendor/impl.py", "# Vendored from owner/repo/src/impl.py @ v1.2\npass\n", False),
        ("vllm_omni/model/vendored/impl.py", '"""Vendored from owner/repo/src/impl.py @ abc123"""\npass\n', False),
        ("vllm_omni/model/speech_vendored/impl.py", "# Vendored from owner/repo/src/impl.py\npass\n", True),
        ("vllm_omni/model/vendor/impl.py", "pass\n# Vendored from owner/repo/src/impl.py @ v1.2\n", True),
        ("vllm_omni/model/vendor/__init__.py", "", False),
        ("vllm_omni/model/impl.py", "pass\n", False),
    ],
)
def test_vendored_source_provenance(path, source, expected):
    assert bool(list(check_source_provenance._findings(path, source.encode()))) is expected
