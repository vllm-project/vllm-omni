# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from openpyxl import load_workbook

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _load_excel_module():
    repo_root = Path(__file__).resolve().parents[2]
    module_path = repo_root / "tools" / "nightly" / "generate_nightly_perf_excel.py"
    spec = importlib.util.spec_from_file_location("generate_nightly_perf_excel", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _cell_value_by_header(ws, header_name: str, row_idx: int = 2):
    headers = [c.value for c in ws[1]]
    col_idx = headers.index(header_name) + 1
    return ws.cell(row=row_idx, column=col_idx).value


@pytest.mark.parametrize("cache_rate", [0.72, 0.0, None])
def test_generate_excel_report_with_perf_templates(tmp_path: Path, cache_rate):
    module = _load_excel_module()
    repo_root = Path(__file__).resolve().parents[2]
    perf_scripts_dir = repo_root / "tests" / "dfx" / "perf" / "scripts"

    omni_template_path = perf_scripts_dir / "result_omni_template.json"

    omni_record = json.loads(omni_template_path.read_text(encoding="utf-8"))
    omni_record["branch"] = "release/v0.30.0"
    if cache_rate is not None:
        omni_record["prefix_cache_hit_rate"] = cache_rate
    diffusion_records = [
        {
            "branch": "release/v0.30.0",
            "endpoint": "/v1/videos",
            "result": {"endpoint": "/v1/videos"},
            "baseline": {},
        }
    ]

    input_dir = tmp_path / "input"
    diffusion_input_dir = tmp_path / "diffusion_input"
    input_dir.mkdir()
    diffusion_input_dir.mkdir()

    # Keep file names compatible with parser conventions in generate_nightly_perf_excel.py
    omni_result_file = input_dir / "result_test_perf_random_1_4_in2500_out900_20260415-185642.json"
    diffusion_result_file = diffusion_input_dir / "diffusion_result_qwen_image_edit_20260415-193200.json"
    omni_result_file.write_text(json.dumps(omni_record, ensure_ascii=False, indent=2), encoding="utf-8")
    diffusion_result_file.write_text(json.dumps(diffusion_records, ensure_ascii=False, indent=2), encoding="utf-8")

    output_file = tmp_path / "nightly_perf.xlsx"
    module.generate_excel_report(
        input_dir=str(input_dir),
        diffusion_input_dir=str(diffusion_input_dir),
        output_file=str(output_file),
        commit_sha="test_commit_sha",
        build_id="test_build_id",
        build_url="https://example.com/build/123",
    )

    assert output_file.exists()

    wb = load_workbook(output_file)
    assert set(wb.sheetnames) >= {"omni_summary", "diffusion_summary", "omni_raw", "diffusion_raw"}

    ws_omni_raw = wb["omni_raw"]
    baseline_cell = _cell_value_by_header(ws_omni_raw, "baseline")
    assert baseline_cell == json.dumps(omni_record["baseline"], ensure_ascii=False, sort_keys=True)

    ws_omni_summary = wb["omni_summary"]
    assert "branch" not in [c.value for c in ws_omni_summary[1]]
    assert "branch" not in [c.value for c in ws_omni_raw[1]]
    assert "branch" not in [c.value for c in wb["diffusion_summary"][1]]
    assert "branch" not in [c.value for c in wb["diffusion_raw"][1]]
    assert _cell_value_by_header(ws_omni_summary, "commit_sha") == "test_commit_sha"
    assert _cell_value_by_header(ws_omni_summary, "build_id") == "test_build_id"
    assert _cell_value_by_header(ws_omni_summary, "prefix_cache_hit_rate") == cache_rate

    ws_diff_summary = wb["diffusion_summary"]
    assert _cell_value_by_header(ws_diff_summary, "endpoint") == "/v1/videos"
