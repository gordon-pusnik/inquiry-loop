import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inquiry_loop.agent import run_agent
from inquiry_loop.overview import project_overview, read_progress
from inquiry_loop.request_metrics import RequestMetrics
from tests.test_file_review import ScriptModel, call


QUESTION = "Can you give me an overview of this projects purpose?"


@patch.dict(os.environ, INQUIRY_OVERVIEW_GUIDANCE="true", INQUIRY_MODEL_SUMMARIES="false")
class OverviewTests(unittest.TestCase):
    def test_scope(self):
        for prompt in (QUESTION, "What does this repo do?", "Summarize the project"):
            self.assertTrue(project_overview(prompt))
        for prompt in ("Give a detailed overview of the project", "Audit the entire repo",
                       "Project overview and fix warnings", "What is this project's license?",
                       "Summarize every project file", "Give an overview of the compiler"):
            self.assertFalse(project_overview(prompt), prompt)

    def test_union_and_next_unread_offset(self):
        self.assertEqual(read_progress(0, 12000, [(0, 4000), (3000, 8000)]), (8000, 12000))
        self.assertEqual(read_progress(2, 5, [(0, 4), (4, 9), (9, 12)]), (3, 12))
        self.assertEqual(read_progress(2, 5, [(0, 2), (6, 9)]), (0, 5))

    def test_guidance_is_optional_and_does_not_block_reads(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "README.md"
            path.write_text("a"*16000)
            for enabled in ("true", "false"):
                model = ScriptModel([call("read_file", path=str(path), offset=start, limit=size)
                                     for start, size in [(0,4000), (4000,4000), (0,12000), (100,100)]]
                                    + [([], "Overview")])
                metrics = RequestMetrics()
                with patch.dict(os.environ, INQUIRY_OVERVIEW_GUIDANCE=enabled):
                    answer = run_agent(QUESTION, model, metrics=metrics, workspace_root=root, verbose=False)
                self.assertIn("File inspection was partial", answer)
                system = [m[0]["content"] for m in model.histories]
                self.assertEqual("README introduction" in system[0], enabled == "true")
                self.assertEqual("respond now" in system[1], enabled == "true")
                self.assertEqual("overlapped 8000" in system[3], enabled == "true")
                self.assertEqual("offset=12000" in system[4], enabled == "true")
                self.assertIn("4 file reads, 2 overlapping, 1 fully repeated, 5 model calls", metrics.token_summary())
                self.assertEqual(metrics.as_dict()["overview_guidance"], enabled == "true")

    def test_changed_revision_is_fresh(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "README.md"
            path.write_text("original")
            model = ScriptModel([call("read_file", path=str(path)),
                                 call("write_file", path=str(path), content="changed"),
                                 call("read_file", path=str(path)), ([], "Done")])
            metrics = RequestMetrics()
            run_agent("Update project overview", model, metrics=metrics, workspace_root=root, verbose=False)
            self.assertEqual(metrics.file_reads, 2)
            self.assertEqual(metrics.overlapping_reads, 0)
            self.assertFalse(metrics.overview_guidance)
