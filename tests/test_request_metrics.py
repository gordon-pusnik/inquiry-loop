import contextlib
import io
import unittest
from unittest.mock import Mock, patch

from inquiry_loop import agent, cli
from inquiry_loop.request_metrics import RequestMetrics
from inquiry_loop.response_types import ModelResponse, RunContext


class RequestMetricsTests(unittest.TestCase):
    def test_weighted_generation_rate_across_tool_and_answer_turns(self):
        metrics = RequestMetrics()
        metrics.record({"generation_tokens": 60, "generation_tps": 10})
        metrics.record({"generation_tokens": 20, "generation_tps": 20})
        self.assertEqual(metrics.summary(35, "mlx"), "mlx processed request in 35.00 seconds, tokens per second = 11.43")

    def test_strata_engine_rate_overrides_different_api_token_count(self):
        metrics = RequestMetrics()
        metrics.record({"generation_tokens": 5, "generation_seconds": 2, "generation_tps": 12})
        self.assertEqual(metrics.summary(35, "strata"), "strata processed request in 35.00 seconds, tokens per second = 12.00")

    def test_usage_is_distinct_from_decode_rate_and_warns_only_below_cap(self):
        for size, warning in ((128, True), (130, False), (None, False)):
            metrics = RequestMetrics()
            metrics.record({"prompt_tokens": 90, "completion_tokens": 10, "generation_tokens": 12,
                            "generation_tps": 20, "max_tokens": 30, "context_size": size})
            self.assertEqual(metrics.tokens, 12)
            self.assertIn("generated 10", metrics.token_summary())
            self.assertEqual("Warning" in metrics.token_summary(), warning)

    def test_warns_before_tool_followup_without_changing_the_budget(self):
        model = Mock(max_tokens=20, max_context_tokens=100)
        model.respond.return_value = ModelResponse([{"id": "one"}], "",
                                                   {"prompt_tokens": 75, "completion_tokens": 10})
        warn = Mock()
        metrics = RequestMetrics(warn=warn)
        RunContext().respond(model, [], metrics=metrics)
        warn.assert_called_once_with(metrics.context_warning())
        self.assertIn("15 context tokens remain", metrics.context_warning())
        model.respond.assert_called_once_with([])
        self.assertEqual(model.max_tokens, 20)

    def test_effective_and_configured_output_limits_are_distinct(self):
        metrics = RequestMetrics()
        metrics.record({"prompt_tokens": 80, "completion_tokens": 2, "context_size": 100,
                        "max_tokens": 12, "configured_max_tokens": 30})
        self.assertIn("output cap 12 (configured 30)", metrics.token_summary())
        self.assertIn("full 30-token response", metrics.context_warning())

    def test_request_throughput_is_labeled(self):
        metrics = RequestMetrics()
        metrics.record({"generation_tokens": 50, "generation_seconds": 10, "speed_kind": "request"})
        self.assertEqual(metrics.summary(35, "openai"), "openai processed request in 35.00 seconds, tokens per second = 5.00 (includes prompt processing and request overhead)")

    def test_missing_invalid_or_partial_stats_do_not_invent_a_rate(self):
        for stats in (None, {}, {"generation_tokens": 5, "generation_tps": 0},
                      {"generation_tokens": 5, "generation_tps": float("nan")},
                      {"generation_tokens": 5, "generation_tps": float("inf")},
                      {"generation_tokens": True, "generation_tps": 5}):
            with self.subTest(stats=stats):
                metrics = RequestMetrics()
                metrics.record({"generation_tokens": 50, "generation_tps": 10})
                metrics.record(stats)
                self.assertTrue(metrics.summary(35, "openai").endswith("= N/A"))

    def test_cli_keeps_answer_and_appends_one_summary(self):
        output = io.StringIO()
        with patch("inquiry_loop.cli.create_model", return_value=Mock()) as factory, \
                patch("inquiry_loop.cli.run_agent", return_value="Original answer\n```\nfile contents\n```"), \
                patch("inquiry_loop.cli.time.perf_counter", side_effect=[10, 45]), \
                contextlib.redirect_stdout(output):
            self.assertEqual(cli.main(["--no-trace", "--llm=strata", "test"]), 0)
        self.assertEqual(output.getvalue(), "Original answer\n```\nfile contents\n```\nstrata processed request in 35.00 seconds, tokens per second = N/A\n")
        factory.return_value.close.assert_called_once()

    def test_agent_records_every_model_call_and_keeps_return_type(self):
        class Model:
            def __init__(self):
                self.calls = 0

            def respond(self, messages):
                self.calls += 1
                self.last_stats = {"generation_tokens": 10, "generation_tps": 5}
                if self.calls == 1:
                    return [{"id": "c1", "function": {"name": "list_dir", "arguments": "{}"}}], ""
                return [], "The final answer"

        metrics = RequestMetrics()
        with patch.dict(agent.TOOLS, {"list_dir": lambda: {"entries": []}}):
            answer = agent.run_agent("test", Model(), verbose=False, metrics=metrics)
        self.assertEqual(answer, "The final answer")
        self.assertEqual(metrics.calls, 2)
        self.assertEqual(metrics.tokens, 20)
        self.assertTrue(metrics.summary(8, "stub").endswith("= 5.00"))


if __name__ == "__main__":
    unittest.main()
