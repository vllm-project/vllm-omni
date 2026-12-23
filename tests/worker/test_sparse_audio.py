# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm_omni.worker import sparse_audio

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_sparse_mm_req_ids_requires_sparse_audio_marker():
    assert sparse_audio.resolve_sparse_mm_req_ids({"meta": {"req_id": ["r1"]}}) is None
    assert sparse_audio.resolve_sparse_mm_req_ids({"meta.req_id": ["r1"]}) is None

    assert sparse_audio.resolve_sparse_mm_req_ids({"meta": {"req_id": ["r1"], "sparse_audio": ["1"]}}) == ["r1"]
    assert sparse_audio.resolve_sparse_mm_req_ids({"meta.req_id": ["r1"], "meta.sparse_audio": ["1"]}) == ["r1"]
    assert sparse_audio.resolve_sparse_mm_req_ids({"meta": {"req_id": ["r1"]}, "meta.sparse_audio": ["1"]}) == ["r1"]
    assert sparse_audio.resolve_sparse_mm_req_ids({"meta": {"sparse_audio": ["1"]}, "meta.req_id": ["r1"]}) == ["r1"]


class TestSparseAudioMarkerRobustness:
    """Invalid sparse-audio metadata must never route audio to another request."""

    def test_marker_list_and_str_forms(self):
        marker = sparse_audio.is_sparse_audio_marker
        assert marker(["1"]) is True
        assert marker(["0"]) is False
        assert marker("true") is True
        assert marker("off") is False

    def test_marker_enforced_canonical_forms_no_error(self):
        # The designed carrier (list-of-str; bare str accepted) and marker
        # absence (None) are the ONLY silent forms.
        marker = sparse_audio.is_sparse_audio_marker
        with patch.object(sparse_audio.logger, "error") as err:
            assert marker(["1"]) is True
            assert marker(["0"]) is False
            assert marker(["0", "1"]) is True
            assert marker("true") is True
            assert marker("off") is False
            assert marker(None) is False
        err.assert_not_called()

    def test_marker_illegal_carriers_raise_one_error_per_type(self):
        # Enforcement, not normalization: any carrier outside the design
        # contract is a producer bug - it raises InvalidSparseDeclarationError
        # (caught inside the module by resolve_sparse_mm_routing, which
        # fails closed)
        # and logs at error level once per offending type. Interpreting
        # deviants would need a second truth predicate, and predicate
        # divergence is exactly how the np.array(["0"])-routes-as-sparse bug
        # happened.
        marker = sparse_audio.is_sparse_audio_marker
        for value in (torch.tensor(1), torch.tensor([1, 1]), np.array(["1"]), 1, 1.0, True, ["1", 1]):
            with (
                patch.object(sparse_audio, "_logged_offenders", set()),
                patch.object(sparse_audio.logger, "error") as err,
            ):
                with pytest.raises(sparse_audio.InvalidSparseDeclarationError):
                    marker(value)
                assert err.call_count == 1, f"expected one error for {value!r}"
                with pytest.raises(sparse_audio.InvalidSparseDeclarationError):
                    marker(value)
                assert err.call_count == 1  # deduped per type, not per step

    def test_marker_device_tensor_rejected_without_read(self):
        # Deviant carriers are never read element-wise, so a device tensor
        # can never introduce a D2H sync here. Meta tensors hold no data -
        # any read (`.item()`/`bool()`) raises a RuntimeError, so seeing OUR
        # exception type (not RuntimeError) proves the data is never touched.
        marker = sparse_audio.is_sparse_audio_marker
        with patch.object(sparse_audio, "_logged_offenders", set()):
            with pytest.raises(sparse_audio.InvalidSparseDeclarationError):
                marker(torch.ones((), device="meta"))
            with pytest.raises(sparse_audio.InvalidSparseDeclarationError):
                marker(torch.ones(3, device="meta"))

    def test_invalid_marker_fails_closed_at_routing(self):
        # A present-but-invalid sparse declaration most likely belongs to a
        # producer that INTENDED sparse output; falling back to dense would
        # batch-index-assign its payloads to the WRONG requests. Routing
        # must fail closed: no payload routed for the step (empty sparse
        # set), never dense misrouting.
        with patch.object(sparse_audio, "_logged_offenders", set()):
            downstream, index, is_sparse = sparse_audio.resolve_sparse_mm_routing(
                engine_output_type="audio",
                req_ids_output_copy=["r0", "r1"],
                downstream_req_ids=["r0", "r1"],
                multimodal_outputs={
                    "meta": {"req_id": ["r0"], "sparse_audio": torch.tensor([1, 1])},
                    "model_outputs": [torch.zeros(1)],
                },
            )
        assert downstream == []
        assert index == {}
        assert is_sparse is True

    def test_fail_closed_routing_error_remains_observable(self):
        def route_invalid_marker():
            return sparse_audio.resolve_sparse_mm_routing(
                engine_output_type="audio",
                req_ids_output_copy=["r0"],
                downstream_req_ids=["r0"],
                multimodal_outputs={
                    "meta": {"req_id": ["r0"], "sparse_audio": torch.tensor([1, 1])},
                    "model_outputs": [torch.zeros(1)],
                },
            )

        with (
            patch.object(sparse_audio, "_logged_offenders", set()),
            patch.object(sparse_audio, "_fail_closed_last_log_at", None),
            patch.object(sparse_audio, "_fail_closed_suppressed", 0),
            patch.object(sparse_audio.time, "monotonic", side_effect=[100.0, 120.0, 161.0]),
            patch.object(sparse_audio.logger, "error") as err,
        ):
            for _ in range(3):
                assert route_invalid_marker() == ([], {}, True)

        routing_errors = [call for call in err.call_args_list if "no multimodal payload" in call.args[0]]
        assert len(routing_errors) == 2
        assert [call.args[1] for call in routing_errors] == [0, 1]

    def test_fail_closed_logging_is_thread_safe(self):
        workers = 8
        ready = Barrier(workers)

        def route_invalid_marker():
            return sparse_audio.resolve_sparse_mm_routing(
                engine_output_type="audio",
                req_ids_output_copy=["r0"],
                downstream_req_ids=["r0"],
                multimodal_outputs={
                    "meta": {"req_id": ["r0"], "sparse_audio": torch.tensor([1, 1])},
                },
            )

        def route_concurrently(_):
            ready.wait(timeout=10)
            return route_invalid_marker()

        with (
            patch.object(sparse_audio, "_logged_offenders", set()),
            patch.object(sparse_audio, "_fail_closed_last_log_at", None),
            patch.object(sparse_audio, "_fail_closed_suppressed", 0),
            patch.object(sparse_audio.time, "monotonic", return_value=100.0) as clock,
            patch.object(sparse_audio.logger, "error") as err,
        ):
            with ThreadPoolExecutor(max_workers=workers) as executor:
                results = list(executor.map(route_concurrently, range(workers)))
            assert results == [([], {}, True)] * workers

            clock.return_value = 161.0
            assert route_invalid_marker() == ([], {}, True)

        routing_errors = [call for call in err.call_args_list if "no multimodal payload" in call.args[0]]
        assert len(routing_errors) == 2
        assert [call.args[1] for call in routing_errors] == [0, workers - 1]
        classifier_errors = [call for call in err.call_args_list if "Illegal sparse-audio marker" in call.args[0]]
        assert len(classifier_errors) == 1

    def test_duplicate_sparse_metadata_must_be_consistent(self):
        equal = {
            "meta": {"req_id": ["r1"], "sparse_audio": ["1"]},
            "meta.req_id": ["r1"],
            "meta.sparse_audio": ["true"],
        }
        assert sparse_audio.resolve_sparse_mm_req_ids(equal) == ["r1"]

        invalid_declarations = (
            {
                "meta": {"req_id": ["r1"], "sparse_audio": ["1"]},
                "meta.req_id": ["r2"],
            },
            {
                "meta": {"req_id": ["r1"], "sparse_audio": ["1"]},
                "meta.req_id": "r1",
            },
            {
                "meta": {"req_id": ["r1"], "sparse_audio": ["0"]},
                "meta.sparse_audio": ["1"],
            },
            {"meta": {"req_id": ["r1", "r1"], "sparse_audio": ["1"]}},
        )
        with patch.object(sparse_audio, "_logged_offenders", set()):
            for declaration in invalid_declarations:
                with pytest.raises(sparse_audio.InvalidSparseDeclarationError):
                    sparse_audio.resolve_sparse_mm_req_ids(declaration)

    def test_conflicting_sparse_metadata_fails_closed_at_public_boundary(self):
        downstream, index, is_sparse = sparse_audio.resolve_sparse_mm_routing(
            engine_output_type="audio",
            req_ids_output_copy=["r1", "r2"],
            downstream_req_ids=["r1", "r2"],
            multimodal_outputs={
                "meta": {"req_id": ["r1"], "sparse_audio": ["1"]},
                "meta.req_id": ["r2"],
            },
        )
        assert downstream == []
        assert index == {}
        assert is_sparse is True

    def test_flat_marker_with_nested_req_ids_is_not_erased(self):
        downstream, index, is_sparse = sparse_audio.resolve_sparse_mm_routing(
            engine_output_type="audio",
            req_ids_output_copy=["r0", "r1"],
            downstream_req_ids=["r0", "r1"],
            multimodal_outputs={"meta": {"req_id": ["r1"]}, "meta.sparse_audio": ["1"]},
        )
        assert downstream == ["r1"]
        assert index == {"r1": 0}
        assert is_sparse is True

    def test_sparse_marker_with_unusable_req_ids_fails_closed(self):
        # The marker says "sparse" but the alignment list is unusable - the
        # declaration as a whole is out of contract; same fail-closed shape.
        with patch.object(sparse_audio, "_logged_offenders", set()):
            downstream, index, is_sparse = sparse_audio.resolve_sparse_mm_routing(
                engine_output_type="audio",
                req_ids_output_copy=["r0"],
                downstream_req_ids=["r0"],
                multimodal_outputs={"meta": {"req_id": "r0", "sparse_audio": ["1"]}},
            )
        assert downstream == []
        assert is_sparse is True

    def test_nested_marker_without_req_id_fails_closed(self):
        # {"meta": {"sparse_audio": ["1"]}} - marker set, req_id missing.
        # The flattened-encoding fallback must not ERASE the nested marker
        # (which used to silently demote the declaration to dense); this is
        # an unusable-req_id invalid declaration -> fail closed.
        with patch.object(sparse_audio, "_logged_offenders", set()):
            downstream, index, is_sparse = sparse_audio.resolve_sparse_mm_routing(
                engine_output_type="audio",
                req_ids_output_copy=["r0"],
                downstream_req_ids=["r0"],
                multimodal_outputs={"meta": {"sparse_audio": ["1"]}},
            )
        assert downstream == []
        assert is_sparse is True

    def test_invalid_marker_on_non_audio_pipeline_keeps_dense_routing(self):
        # Non-audio pipelines never consult sparse routing; the carrier
        # error is logged by the classifier but routing is unaffected.
        with patch.object(sparse_audio, "_logged_offenders", set()):
            downstream, index, is_sparse = sparse_audio.resolve_sparse_mm_routing(
                engine_output_type="latent",
                req_ids_output_copy=["r0", "r1"],
                downstream_req_ids=["r0", "r1"],
                multimodal_outputs={"meta": {"req_id": ["r0"], "sparse_audio": torch.tensor([1, 1])}},
            )
        assert downstream == ["r0", "r1"]
        assert is_sparse is False

    def test_legal_marker_still_routes_sparse(self):
        downstream, index, is_sparse = sparse_audio.resolve_sparse_mm_routing(
            engine_output_type="audio",
            req_ids_output_copy=["r0", "r1", "r2"],
            downstream_req_ids=["r0", "r1", "r2"],
            multimodal_outputs={"meta": {"req_id": ["r1", "r2"], "sparse_audio": ["1"]}},
        )
        assert downstream == ["r1", "r2"]
        assert index == {"r1": 0, "r2": 1}
        assert is_sparse is True
