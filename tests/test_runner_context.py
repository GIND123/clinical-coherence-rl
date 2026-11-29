"""A truncated call whose doubled output limit exceeds the model's context window ends as truncated
instead of halting the model (Qwen3-32B at temperature 0, 28 Nov 2026; docs/amendment_8.md)."""
import threading

from ccrl.bedrock import models as M
from ccrl.bedrock.client import CallResult
from ccrl.bedrock.ledger import Ledger
from ccrl.bedrock.runner import Executor, Task, context_overflow

OVERFLOW = ("The model returned the following errors: ... This model's maximum context length is 32768 tokens. "
            "However, you requested 32768 output tokens and your prompt contains 3539 characters ...")


class Scripted(Executor):
    def __init__(self, ledger, script):
        super().__init__(ledger, {}, M.load_lock(True), None, None)
        self.script, self.limits = list(script), []

    def call(self, task, attempt, turn, messages, max_tokens=None):
        self.ledger.open_attempt(task.request_id, attempt, turn, 0.0, "{}")
        res = self.script.pop(0)
        self.limits.append(max_tokens)
        self.ledger.close_attempt(task.request_id, attempt, turn, status=res.status, stop_reason=res.stop_reason,
                                  error_code=res.error_code, error_msg=res.error_msg, text=res.text)
        return res


def _run(tmp_path, script, rid="r"):
    led = Ledger(tmp_path / "l.sqlite")
    led.ensure_requests([{"request_id": rid, "job": "temp0_panel", "model_key": "qwen3-32b", "item_id": rid}])
    t = Task(rid, "temp0_panel", "p", "qwen3-32b", rid, "c", "base", "ddxplus", "default", "s", ["u"],
             validator=lambda s: (False, False, '{"ok": false}'))
    ex = Scripted(led, script)
    fatal_models = set()
    out = ex.run_task(t, threading.Event(), fatal_models, [])
    row = led.q("SELECT status, final_attempt, note FROM requests WHERE request_id=?", (rid,))[0]
    ev = led.q("SELECT kind FROM events")
    led.close()
    return out, dict(row), fatal_models, ex.limits, [e["kind"] for e in ev]


def test_context_overflow_after_truncation_ends_the_request_not_the_model(tmp_path):
    loop = CallResult("truncated", text="a a a a", stop_reason="max_tokens")
    bad = CallResult("unbilled_error", error_code="ValidationException", error_msg=OVERFLOW, fatal="model")
    out, row, fatal, limits, ev = _run(tmp_path, [loop, bad])
    assert out == "done" and not fatal
    assert row == {"status": "done", "final_attempt": 1, "note": "truncated"}   # the truncated attempt counts
    assert limits == [None, 32768] and ev == ["context_ceiling"]


def test_other_validation_errors_still_halt_the_model(tmp_path):
    bad = CallResult("unbilled_error", error_code="ValidationException",
                     error_msg="This model doesn't support the temperature field.", fatal="model")
    out, row, fatal, _, ev = _run(tmp_path, [bad])
    assert out == "fatal" and fatal == {"qwen3-32b"} and row["status"] == "pending" and ev == ["model_halted"]


def test_overflow_without_a_prior_truncation_still_halts(tmp_path):
    """Only the escalated retry is covered: a first call that overflows is a configuration error."""
    bad = CallResult("unbilled_error", error_code="ValidationException", error_msg=OVERFLOW, fatal="model")
    out, _, fatal, _, _ = _run(tmp_path, [bad])
    assert out == "fatal" and fatal == {"qwen3-32b"}


def test_context_overflow_matcher():
    assert context_overflow(OVERFLOW) and context_overflow("input exceeds the context window")
    assert not context_overflow(None) and not context_overflow("Malformed input request")
