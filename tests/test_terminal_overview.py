"""Terminal layout and historical hardware readings without a real GPU."""
from contextlib import redirect_stdout
import io
import os
import re
import unittest
from unittest.mock import Mock, patch

from inquiry_loop import monitor
from inquiry_loop.dashboard import snapshot
from inquiry_loop.terminal_overview import identity, overview, sparkline, update_history


class OverviewTests(unittest.TestCase):
    def sample(self, hardware, history):
        with patch("inquiry_loop.dashboard.engine_metrics", return_value={
                "hardware": hardware, "history": history, "engine": {"max_context": 8192},
                "live": {"state": "busy", "prompt_tokens": 600},
                "requests": [{"finish": "Done", "prompt_tokens": 50, "output_tokens": 10}]}):
            return dict(snapshot("strata", None, "code", True), pid=42, source="web")

    def test_current_wins_including_zero_and_history_is_numeric_and_bounded(self):
        item = self.sample({"gpu_power": 0, "gpu_temp": None},
                           {"gpu_power": [2, 4], "gpu_temp": list(range(63)),
                            "cpu": [float("nan"), "secret", 42], "input": ["secret"]})
        self.assertEqual(item["hardware"], {"gpu_power": 0, "gpu_temp": 62})
        self.assertEqual(len(item["history"]["gpu_temp"]), 48)
        self.assertEqual(item["history"]["cpu"], [None, None, 42])
        self.assertNotIn("secret", str(item))
        screen = "\n".join(overview(item, item["history"], 110, 24, monitor.clock_time))
        self.assertIn("62.0 °C", screen)
        self.assertIn("0.0 W", screen)
        self.assertIn("█", sparkline(item["history"]["gpu_temp"], 20))

    def test_shared_moe_worker_switch_updates_header_and_history(self):
        selected = Mock(model="gemma", max_tokens=2048, last_stats={"prompt_tokens": 99})
        with patch("inquiry_loop.dashboard.engine_metrics", side_effect=[
                {"engine": {"model": "gemma"}}, {"engine": {"model": "qwen4", "experts": 10240}},
                {"engine": {}}]):
            first, switched, fallback = [
                dict(snapshot("moe", selected, "chat", False), pid=13351, source="cli")
                for _ in range(3)]
        self.assertEqual(first["model"], "gemma")
        self.assertEqual(first["last"]["prompt_tokens"], 99)
        self.assertEqual(switched["model"], "qwen4")
        self.assertNotEqual(identity(first), identity(switched))
        self.assertNotIn("last", switched)
        self.assertNotIn("max_tokens", switched["engine"])
        self.assertIn("qwen4", overview(switched, {}, 80, 24, monitor.clock_time)[0])
        self.assertEqual(fallback["model"], "gemma")
        self.assertEqual(selected.model, "gemma")

    def test_missing_sample_is_never_fabricated(self):
        item = self.sample({}, {"gpu_temp": [60, None], "gpu_power": [6, "error"]})
        screen = "\n".join(overview(item, item["history"], 100, 24, monitor.clock_time))
        self.assertIn("— °C", screen)
        self.assertIn("— W", screen)

    def test_tool_call_status_is_not_clipped(self):
        item = self.sample({}, {})
        item["requests"] = [{"time": 120, "finish": "tool_calls", "prompt_tokens": 23159,
                             "output_tokens": 21, "duration_s": 76.8, "cached_tokens": 0}]
        screen = "\n".join(overview(item, {}, 124, 24, monitor.clock_time))
        self.assertIn("tool_call", screen)
        self.assertNotIn("tool_cal ", screen)

    def test_rolling_history_is_bounded_and_resets_on_switch_and_exit(self):
        item = self.sample({}, {})
        cache = {}
        for value in range(55):
            item["hardware"] = {"gpu_power": value}
            cache = update_history([item], cache)
        self.assertEqual(cache[identity(item)]["gpu_power"], list(range(7, 55)))
        item["model"] = "another"
        cache = update_history([item], cache)
        self.assertEqual(cache[identity(item)]["gpu_power"], [54])
        self.assertEqual(update_history([], cache), {})

    def test_layout_respects_screen_bounds_and_keeps_latest_row(self):
        item = self.sample(dict(cpu=12, gpu_mem_used=250, gpu_util=3, disk_read_mb=40,
                                gpu_pcie_rx_mb=2, ram_used=2**30, ram_total=2**31), {})
        item["engine"].update(experts=512, expert_slots=250)
        for width in (32, 57, 79, 101, 124):
            lines = overview(item, {}, width, 21, monitor.clock_time, color=True)
            with self.subTest(width=width):
                self.assertLessEqual(len(lines), 21)
                for line in lines:
                    self.assertLessEqual(len(re.sub(r"\x1b\[[0-9;]*m", "", line)), width)
                if width >= 79:
                    self.assertIn("Done", "\n".join(lines))

    def test_switch_pause_refresh_quit(self):
        first = self.sample({}, {})
        second = dict(first, source="cli", pid=123)
        keys = Mock(side_effect=[b"\t", b" ", None, b"r", b"q"])
        with (patch.object(monitor, "discover", return_value=[first, second]) as poll,
              patch.object(monitor.shutil, "get_terminal_size", return_value=(100, 25)),
              patch.dict(os.environ, NO_COLOR="1"), redirect_stdout(io.StringIO()) as out):
            monitor.watch_instances(None, keys)
        self.assertEqual(poll.call_count, 2)
        self.assertIn("CLI 123", out.getvalue())
        self.assertIn("[PAUSED]", out.getvalue())
        self.assertNotIn("\033[38", out.getvalue())
