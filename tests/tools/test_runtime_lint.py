# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from tools.pre_commit.check_runtime import runtime_findings

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _lines(source: str) -> list[int]:
    return [line for line, _, _ in runtime_findings("vllm_omni/example.py", source.encode())]


@pytest.mark.parametrize(
    "statement",
    [
        'logger.debug("value=%s", x.item())',
        'self.logger.debug(f"ids={ids.tolist()}")',
        'log.debug("output", extra={"values": x.detach().cpu()})',
    ],
)
def test_debug_conversions_need_a_matching_guard(statement):
    assert _lines(statement) == [1]
    logger = statement.split(".debug")[0]
    assert not _lines(f"if ready and {logger}.isEnabledFor(logging.DEBUG):\n    {statement}")


def test_debug_guard_scope():
    assert _lines("""\
if logger.isEnabledFor(logging.DEBUG):
    logger.debug("%s", x.item())
    self.logger.debug("%s", x.item())
    def deferred():
        logger.debug("%s", x.item())
else:
    logger.debug("%s", x.item())
if logger.isEnabledFor(logging.DEBUG) or ready:
    logger.debug("%s", x.item())
""") == [3, 5, 7, 9]


def test_generator_iterable_and_lambda_defaults_run_before_debug():
    assert _lines("""\
logger.debug("%s", ",".join(str(i) for i in ids.tolist()))
logger.debug("%s", lambda v=x.item(): v)
logger.debug("%s", (x.item() for x in xs))
logger.debug("%s", lambda: x.item())
""") == [1, 2]


def test_normal_conversions_and_lazy_arguments_are_allowed():
    assert not _lines("""\
x = output.cpu()
logger.info("ids=%s", ids.tolist())
logger.debug("shape=%s", x.shape)
logger.debug("value=%s", lambda: x.item())
""")


@pytest.mark.parametrize("handler", ["Exception", "BaseException as exc", "(KeyError, Exception)"])
@pytest.mark.parametrize("action", ["pass", "continue", "return", "return None"])
def test_silent_broad_handler(handler, action):
    assert _lines(f"""\
def load_weights():
    for weight in weights:
        try:
            load(weight)
        except {handler}:
            {action}
""") == [5]


def test_only_silent_broad_handlers_in_entry_points():
    assert _lines("""\
def shutdown():
    try:
        close()
    except Exception:
        pass

async def validate():
    try:
        await check()
    except ValueError:
        return None
    except Exception:
        logger.exception("Validation failed")
        raise
    try:
        await check_again()
    except Exception:
        pass
""") == [17]
