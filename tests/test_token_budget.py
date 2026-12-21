"""Small deterministic fixtures for per-request budgeting, without inference."""
import copy
import os
import unittest
from unittest.mock import Mock, patch

from inquiry_loop import agent
from inquiry_loop.cancellation import Cancellation, RequestCancelled
from inquiry_loop.request_metrics import RequestMetrics
from inquiry_loop.response_types import ModelResponse, ModelTokenLimitError, REPLAY_ITEMS_KEY, RunContext
from inquiry_loop.token_budget import TokenBudget, configured_budget, configured_max_steps, fit_prompt, output_budget, prior_turns, recovery_status


OLD = [{"role": "user", "content": "old"}, {"role": "assistant", "content": "old answer"}]
CURRENT = [{"role": "user", "content": "current"}]


def overflow():
    return ModelTokenLimitError("Context too large", cause="context")


class TokenBudgetTests(unittest.TestCase):
    def test_configured_step_budget_prefers_environment_and_rejects_invalid_values(self):
        with patch.dict(os.environ, INQUIRY_MAX_STEPS="20"), patch("dotenv.dotenv_values") as file:
            self.assertEqual(configured_max_steps(), 20)
            self.assertEqual(configured_max_steps(1), 1)
            file.assert_not_called()
        for value in ("0", "-1", "2.5", "invalid"):
            with self.subTest(value=value), patch.dict(os.environ, INQUIRY_MAX_STEPS=value):
                with self.assertRaisesRegex(ValueError, "INQUIRY_MAX_STEPS must be a positive integer"):
                    configured_max_steps()
        with patch.dict(os.environ, INQUIRY_MAX_STEPS=""):
            self.assertEqual(configured_max_steps(), agent.MAX_STEPS)

    def test_default_off_zero_and_invalid_policy(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(configured_budget())
            self.assertEqual(recovery_status()["label"], "Off")
            os.environ["INQUIRY_TOKEN_RECOVERY"] = "true"
            self.assertEqual(configured_budget(), TokenBudget())
            os.environ["INQUIRY_RECOVERY_CALLS"] = "0"
            self.assertEqual(configured_budget().retries, 0)
            self.assertEqual(recovery_status()["label"], "Budget only")
            os.environ["INQUIRY_RECOVERY_CALLS"] = "2"
            self.assertEqual(configured_budget().retries, 2)
            os.environ["INQUIRY_MALFORMED_TOOL_RETRIES"] = "3"
            self.assertEqual(configured_budget().malformed_limit, 3)
            os.environ["INQUIRY_MALFORMED_TOOL_RETRIES"] = "4"
            with self.assertRaisesRegex(ValueError, "MALFORMED"):
                configured_budget()
            os.environ["INQUIRY_MALFORMED_TOOL_RETRIES"] = "1"
            os.environ["INQUIRY_RECOVERY_CALLS"] = "4"
            self.assertEqual(recovery_status()["label"], "Invalid settings")
            with self.assertRaises(ValueError):
                configured_budget()

    def test_exact_fit_one_over_minimum_and_large_context(self):
        self.assertEqual(output_budget(100, 62, 30, 8), 30)
        self.assertEqual(output_budget(100, 63, 30, 8), 29)
        self.assertEqual(output_budget(100, 92, 30, 8), 0)
        self.assertEqual(output_budget(100, 90, 30, 8, minimum=3), 0)
        self.assertEqual(output_budget(131072, 63, 32768, 8), 32768)

    def test_same_input_different_windows_preserves_system_and_current_tool_pair(self):
        instruction = {"role": "system", "content": "keep"}
        recent = [{"role": "user", "content": "recent"}, {"role": "assistant", "content": "ok"}]
        current = [*CURRENT, {"role": "assistant", "tool_calls": [{"id": "a"}],
                              REPLAY_ITEMS_KEY: [{"type": "reasoning"}]},
                   {"role": "tool", "tool_call_id": "a", "content": [{"type": "image_url"}]}]
        messages = [*OLD, instruction, *recent, *current, instruction]
        before = copy.deepcopy(messages)
        encode = Mock(side_effect=lambda prompt: (range(10 * len(prompt)), prompt))
        _, kept, limit, stats = fit_prompt(messages, encode, 88, 32, TokenBudget())
        self.assertEqual(kept, [instruction, *recent, *current, instruction])
        self.assertEqual(stats["history_turns_omitted"], 1)
        self.assertEqual(limit, 10)
        encode.reset_mock()
        _, kept, limit, stats = fit_prompt(messages, encode, 1024, 512, TokenBudget())
        self.assertEqual(kept, before)
        self.assertEqual(limit, 512)
        encode.assert_called_once()
        self.assertEqual(messages, before)

    def test_unfinished_turn_is_never_discarded(self):
        self.assertEqual(prior_turns([*CURRENT, *CURRENT]), 0)
        self.assertEqual(prior_turns([*CURRENT, {"role": "assistant", "tool_calls": [{"id": "x"}]},
                                      {"role": "tool", "tool_call_id": "other"}, OLD[1], *CURRENT]), 0)

    def test_one_allowance_across_steps_no_retry_for_ambiguous_or_output_limit(self):
        for cause in ("output", "unknown", "context"):
            with self.subTest(cause=cause):
                model = Mock()
                model.respond.side_effect = [ModelTokenLimitError("limit", cause=cause),
                                             ModelResponse([], "ok"), overflow()]
                context = RunContext(budget=TokenBudget())
                metrics = RequestMetrics()
                with self.assertRaises(ModelTokenLimitError):
                    context.respond(model, OLD + CURRENT, metrics=metrics)
                    self.assertEqual(cause, "context")
                    context.respond(model, OLD + CURRENT, metrics=metrics)
                self.assertEqual(metrics.calls, 3 if cause == "context" else 1)
                self.assertEqual(model.respond.call_count, metrics.calls)
                self.assertEqual(metrics.recoveries, int(cause == "context"))

    def test_cancellation_deadline_no_history_and_zero_retries(self):
        for case in ("cancel", "expired", "no_history", "zero", "step_limit"):
            with self.subTest(case=case):
                cancel = Cancellation()
                model = Mock(recovery_timeout=10)
                model.respond.side_effect = overflow()
                context = RunContext(budget=TokenBudget(retries=int(case != "zero")), cancellation=cancel)
                if case == "cancel":
                    context.emit = lambda *_: cancel.cancel()
                with patch("inquiry_loop.response_types.time.monotonic", side_effect=[1, 12 if case == "expired" else 2]):
                    with self.assertRaises(RequestCancelled if case == "cancel" else ModelTokenLimitError):
                        context.respond(model, CURRENT if case == "no_history" else OLD + CURRENT,
                                        retry_allowed=case != "step_limit")
                model.respond.assert_called_once()
                self.assertEqual(context.recovery_calls, 0)

    def test_retry_uses_final_step_without_dispatching_tools(self):
        call = {"id": "t", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}
        for steps in (1, 2):
            model = Mock()
            tool = Mock()
            context = RunContext(previous_messages=OLD, budget=TokenBudget())
            model.respond.side_effect = [overflow(), ModelResponse([call], "")]
            def run():
                return agent.run_agent("current", model, context=context, tools={"list_dir": tool},
                                       max_steps=steps, verbose=False)
            if steps == 1:
                with self.assertRaises(ModelTokenLimitError):
                    run()
            else:
                self.assertIn("step budget", run())
            self.assertEqual(model.respond.call_count, steps)
            self.assertIn("final response turn", model.respond.call_args.args[0][-1]["content"])
            tool.assert_not_called()

    def test_agent_replay_indexes_survive_retry_and_next_step(self):
        call = {"id": "t", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}
        replay = [{"type": "function_call", "call_id": "t"}]
        model = Mock(preserves_replay_items=True)
        model.respond.side_effect = [overflow(), ModelResponse([call], "", replay_items=replay),
                                     ModelResponse([], "done")]
        context = RunContext(previous_messages=copy.deepcopy(OLD), budget=TokenBudget(),
                             replay_items={"1": [{"type": "message", "content": "previous"}]})
        tool = Mock(return_value={"entries": []})
        answer = agent.run_agent("current", model, context=context, tools={"list_dir": tool},
                                 max_steps=3, verbose=False)
        self.assertEqual(answer, "done")
        tool.assert_called_once()
        first, compact, final = [c.args[0] for c in model.respond.call_args_list]
        self.assertEqual(first[2][REPLAY_ITEMS_KEY][0]["content"], "previous")
        self.assertEqual(compact, [first[0], first[-1]])
        self.assertEqual(final[2][REPLAY_ITEMS_KEY], replay)
        self.assertEqual(final[3]["tool_call_id"], "t")
        self.assertEqual(final[-1]["role"], "system")
        self.assertEqual(context.messages[:2], OLD)
        self.assertEqual(context.replay_items["3"], replay)
