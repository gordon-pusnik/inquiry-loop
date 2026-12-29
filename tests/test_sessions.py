"""Session checkpoints and traces, using temporary SQLite databases and models."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from inquiry_loop import agent, cli
from inquiry_loop.request_metrics import RequestMetrics
from inquiry_loop.response_types import ModelResponse, ModelTokenLimitError, RunContext, RunStatus
from inquiry_loop.session_store import SessionRunner, SessionStore


def tool(name='list_dir', **args):
    return {'id': 'call', 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}


class Model:
    model_id = 'test-model'

    def __init__(self, replies=None):
        self.replies = iter(replies) if replies is not None else None
        self.histories = []
        self.close = Mock()

    def respond(self, messages):
        self.histories.append(copy.deepcopy(messages))
        reply = next(self.replies) if self.replies is not None else ModelResponse([], 'answer', {'generation_tokens': 10, 'generation_tps': 5})
        if isinstance(reply, BaseException):
            raise reply
        return reply


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, INQUIRY_DEV_IMAGE=''))
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'traces.sqlite3'
        self.store = SessionStore(self.path)
        self.addCleanup(self.store.close)
        self.runner = SessionRunner(self.store, 'mlx', 'test-model')

    def run_task(self, model=None, request='test', max_steps=16):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.runner.run(request, model or Model(), agent.run_agent, RequestMetrics(), max_steps)

    def test_cli_resume_uses_last_legacy_effort_only_if_supported(self):
        sid = self.store.create_session("moe", "qwen4")
        for level in ("low", "high"):
            rid = self.store.start_run(sid, "legacy")
            self.store.event(rid, "run_started", {"settings": {"reasoning_effort": level}})
        for choices, expected in [(("off", "high"), "high"), (("off", "low"), "off")]:
            model = SimpleNamespace(model="qwen4", reasoning_effort="off", reasoning_efforts=choices,
                                    close=Mock())
            with (patch("inquiry_loop.cli.create_model", return_value=model),
                  patch("builtins.input", side_effect=["/status", "/quit"]),
                  contextlib.redirect_stdout(io.StringIO()) as output):
                self.assertEqual(cli.main(["--llm", "moe", "-i", "--resume", sid, "--db", str(self.path)]), 0)
            self.assertIn("Reasoning effort: " + expected, output.getvalue())

    def test_process_lock_contention_independence_and_crash_release(self):
        first = self.store.create_session('stub', 'one')
        second = self.store.create_session('stub', 'two')
        script = """
import os, sys
from inquiry_loop.session_store import SessionStore
store = SessionStore(sys.argv[1])
try:
    with store.session_lock(sys.argv[2]):
        raise AssertionError('locked session was acquired twice')
except ValueError as exc:
    if 'another process' not in str(exc):
        raise
with store.session_lock(sys.argv[3]):
    os._exit(42)  # Bypass all Python cleanup while holding the second lock.
"""
        with self.store.session_lock(first):
            child = subprocess.run([sys.executable, '-c', script, str(self.path), first, second],
                                   cwd=Path(__file__).resolve().parents[1], timeout=20)
            self.assertEqual(child.returncode, 42)
            with self.store.session_lock(second):
                pass

    def test_checkpoint_survives_reopen_and_resume(self):
        first = self.run_task(request='remember this')
        reopened = SessionStore(self.path)
        self.addCleanup(reopened.close)
        runner = SessionRunner(reopened, 'mlx', 'test-model', first.session_id[:12])
        model = Model()
        runner.run('follow-up', model, agent.run_agent, RequestMetrics(), 16)
        history = model.histories[0]
        self.assertEqual([m['role'] for m in history], ['system', 'user', 'assistant', 'user'])
        self.assertEqual(history[1]['content'], 'remember this')
        self.assertEqual(history[-1]['content'], 'follow-up')
        self.assertEqual(len(self.store.runs(first.session_id)), 2)

    def test_events_include_tool_results_stats_and_order(self):
        model = Model([ModelResponse([tool()], ''), ModelResponse([], 'finished', {'generation_tokens': 20, 'generation_tps': 10})])
        with patch.dict(agent.TOOLS, {'list_dir': lambda path='.': {'entries': ['file']}}):
            result = self.run_task(model)
        events = self.store.events(result.run_id)
        self.assertEqual([e['kind'] for e in events], ['run_started', 'model_started', 'model_response', 'tool_started', 'tool_result', 'model_started', 'model_response', 'run_finished'])
        self.assertEqual(json.loads(events[4]['payload_json'])['observation']['entries'], ['file'])
        self.assertEqual(result.status, RunStatus.COMPLETED)
        self.assertFalse(result.stats['complete'])  # First tool turn lacked timing.
        self.assertEqual(json.loads(events[-2]['payload_json'])['stats']['generation_tokens'], 20)

    def test_failed_run_preserves_completed_checkpoint(self):
        first = self.run_task(request='good')
        result = self.run_task(Model([ValueError('output budget')]), request='failed request')
        self.assertEqual(result.status, RunStatus.FAILED)
        self.assertIn('output budget', result.error)
        history = json.loads(self.store.get_session(first.session_id)['history_json'])
        self.assertEqual([m['content'] for m in history], ['good', 'answer'])
        self.assertEqual(json.loads(self.store.events(result.run_id)[-1]['payload_json'])['status'], 'failed')

    def test_interrupted_tool_is_not_replayed_on_resume(self):
        action = Mock(side_effect=KeyboardInterrupt)
        with patch.dict(agent.TOOLS, {'list_dir': action}), self.assertRaises(KeyboardInterrupt):
            self.run_task(Model([ModelResponse([tool()], '')]))
        run = self.store.runs(self.runner.sid)[0]
        self.assertEqual(run['status'], 'interrupted')
        self.assertEqual([e['kind'] for e in self.store.events(run['id'])][-2:], ['tool_started', 'run_finished'])
        SessionRunner(self.store, 'mlx', 'test-model', self.runner.sid)
        action.assert_called_once()
        self.assertEqual(json.loads(self.store.get_session(self.runner.sid)['history_json']), [])

    def test_budget_stop_has_status_and_executes_no_terminal_tools(self):
        action = Mock()
        with patch.dict(agent.TOOLS, {'list_dir': action}):
            result = self.run_task(Model([ModelResponse([tool()], '')]), max_steps=1)
        self.assertEqual(result.status, RunStatus.STEP_LIMIT)
        action.assert_not_called()
        self.assertEqual(json.loads(self.store.get_session(result.session_id)['history_json']), [])

    def test_repeated_tool_error_stop_has_separate_status(self):
        replies = [ModelResponse([tool('unknown')], '')] * 4
        result = self.run_task(Model(replies))
        self.assertEqual(result.status, RunStatus.TOOL_ERROR_LIMIT)

    def test_tool_errors_can_recover_to_normal_answer(self):
        result = self.run_task(Model([ModelResponse([tool('unknown')], ''), ModelResponse([], 'limited assessment')]))
        self.assertEqual(result.status, RunStatus.COMPLETED)
        self.assertIn('unknown tool', self.store.events(result.run_id)[4]['payload_json'])

    def test_new_session_clears_history_without_unloading_model(self):
        model = Model()
        self.run_task(model)
        sid = self.runner.sid
        self.runner.new()
        self.run_task(model)
        self.assertNotEqual(self.runner.sid, sid)
        self.assertEqual([len(h) for h in model.histories], [2, 2])
        model.close.assert_not_called()

    def test_resume_rejects_backend_model_and_directory_mismatch(self):
        self.run_task()
        for backend, model in (('openai', 'test-model'), ('mlx', 'different-model')):
            with self.subTest(backend=backend), self.assertRaisesRegex(ValueError, 'backend/model'):
                SessionRunner(self.store, backend, model, self.runner.sid)
        with patch('inquiry_loop.session_store.os.getcwd', return_value='/different/location'), self.assertRaisesRegex(ValueError, 'working directory'):
            self.runner.resume(self.runner.sid)

    def test_literal_and_ambiguous_session_prefixes(self):
        self.runner.new()
        with self.assertRaises(ValueError):
            self.store.get_session('%')
        self.runner.new()
        with self.assertRaises(ValueError):
            self.store.get_session('')

    def test_delete_session_removes_only_its_runs_and_events(self):
        first = self.run_task(request='first')
        self.runner.new()
        second = self.run_task(request='second')
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            self.store.delete_session('')
        self.assertEqual(self.store.delete_session(first.session_id[:12]), first.session_id)
        self.assertEqual(self.store.runs(first.session_id), [])
        self.assertEqual(self.store.events(first.run_id), [])
        with self.assertRaisesRegex(ValueError, 'not found'):
            self.store.get_session(first.session_id)
        self.assertEqual(self.store.runs(second.session_id)[0]['id'], second.run_id)
        self.assertTrue(self.store.events(second.run_id))

    def test_custom_session_title_survives_first_run_even_if_it_matches_default(self):
        sid = self.runner.new()
        for prefix, title in ((sid, "  "), ("", "A title"), (sid, "Line one\nLine two")):
            with self.subTest(prefix=prefix, title=title), self.assertRaises(ValueError):
                self.store.rename_session(prefix, title)
        self.assertEqual(self.store.rename_session(sid[:12], "  New session  "), (sid, "New session"))
        result = self.run_task(request="This should not become the title")
        before = self.store.get_session(sid)
        self.assertEqual(before["title"], "New session")
        self.store.rename_session(sid, "A different title")
        after = self.store.get_session(sid)
        self.assertEqual(after["title"], "A different title")
        self.assertEqual(after["history_json"], before["history_json"])
        self.assertEqual(after["updated_at"], before["updated_at"])
        self.assertEqual(self.store.runs(sid)[0]["id"], result.run_id)

    def test_delete_all_is_atomic_if_a_target_is_locked(self):
        first = self.run_task(request='first')
        self.runner.new()
        second = self.run_task(request='second')
        with contextlib.closing(SessionStore(self.path)) as other:
            with other.session_lock(max(first.session_id, second.session_id)):
                with self.assertRaisesRegex(ValueError, 'running in another process'):
                    self.store.delete_all_sessions()
                with self.assertRaisesRegex(ValueError, 'running in another process'):
                    self.store.delete_session(max(first.session_id, second.session_id))
        self.assertEqual(len(self.store.list_sessions()), 2)
        self.assertEqual(self.store.delete_all_sessions(), 2)
        self.assertEqual(self.store.delete_all_sessions(), 0)
        for result in (first, second):
            self.assertEqual(self.store.runs(result.session_id), [])
            self.assertEqual(self.store.events(result.run_id), [])

    def test_stats_include_status_model_kind_and_weighted_rate(self):
        result = self.run_task()
        text = self.runner.stats_text()
        for expected in ('mlx / test-model', '[completed]', 'tokens/s=5.00', 'kind=generation', 'model calls=1'):
            self.assertIn(expected, text)
        self.assertEqual(self.store.runs(result.session_id)[0]['status'], 'completed')

    def test_control_system_prompt_does_not_persist(self):
        model = Model()
        self.run_task(model, max_steps=1)
        self.run_task(model)
        self.assertEqual(sum(m['role'] == 'system' for m in model.histories[-1]), 1)
        self.assertNotIn('final response turn', str(model.histories[-1]))

    def test_unknown_schema_is_rejected_without_changes(self):
        path = Path(self.directory.name) / 'future.sqlite3'
        db = sqlite3.connect(path)
        db.execute('PRAGMA user_version=999')
        db.close()
        with self.assertRaisesRegex(ValueError, 'schema'):
            SessionStore(path)
        db = sqlite3.connect(path)
        try:
            self.assertEqual(db.execute('PRAGMA user_version').fetchone()[0], 999)
        finally:
            db.close()

    def test_version_one_migration_preserves_completed_checkpoint(self):
        path = Path(self.directory.name) / 'legacy.sqlite3'
        checkpoint = [{'role': 'user', 'content': 'legacy request'}, {'role': 'assistant', 'content': 'legacy reply'}]
        with contextlib.closing(sqlite3.connect(path)) as db, db:
            db.executescript('''
                CREATE TABLE sessions (
                    id TEXT PRIMARY KEY, created_at TEXT, updated_at TEXT, title TEXT,
                    backend TEXT, model TEXT, cwd TEXT, history_json TEXT);
                CREATE TABLE runs (
                    id TEXT PRIMARY KEY, session_id TEXT REFERENCES sessions(id),
                    status TEXT, request TEXT, started_at TEXT, finished_at TEXT,
                    elapsed REAL, stats_json TEXT, answer TEXT, error TEXT);
                CREATE TABLE events (
                    id INTEGER PRIMARY KEY, run_id TEXT REFERENCES runs(id),
                    created_at TEXT, kind TEXT, payload_json TEXT);
                PRAGMA user_version=1;
            ''')
            db.execute('INSERT INTO sessions VALUES(?,?,?,?,?,?,?,?)',
                       ('legacy-session', 'date', 'date', 'title', 'mlx', 'test-model', os.getcwd(),
                        json.dumps(checkpoint)))
            db.execute('INSERT INTO runs(id,session_id,status,request,started_at) VALUES(?,?,?,?,?)',
                       ('legacy-run', 'legacy-session', 'completed', 'legacy request', 'date'))
            db.execute('INSERT INTO events VALUES(?,?,?,?,?)',
                       (1, 'legacy-run', 'date', 'run_finished', '{}'))
        with contextlib.closing(SessionStore(path)) as migrated:
            self.assertEqual(migrated.db.execute('PRAGMA user_version').fetchone()[0], 7)
            runner = SessionRunner(migrated, 'mlx', 'test-model', 'legacy-session')
            self.assertEqual(runner.mode, 'code')
            self.assertEqual(json.loads(migrated.get_session(runner.sid)['history_json']), checkpoint)
            self.assertEqual(migrated.runs(runner.sid)[0]['id'], 'legacy-run')
            self.assertEqual(migrated.events('legacy-run')[0]['id'], 1)
            model = Model()
            runner.run('next request', model, agent.run_agent, RequestMetrics(), 16)
            self.assertEqual(model.histories[0][1:3], checkpoint)
        with contextlib.closing(SessionStore(path)) as reopened:
            self.assertEqual(len(reopened.runs('legacy-session')), 2)

    def test_shared_response_copies_stats_and_normalizes_calls(self):
        stats = {'generation_tokens': 12}
        response = ModelResponse.from_parts([tool()], 'text', stats, 'tool_calls')
        stats['generation_tokens'] = 99
        self.assertEqual(response.stats['generation_tokens'], 12)
        calls, text = response
        self.assertEqual(text, 'text')
        self.assertEqual(calls[0]['function']['name'], 'list_dir')
        self.assertIsInstance(agent.StubModel().respond([]), ModelResponse)

    @patch.dict(os.environ, {"INQUIRY_TOKEN_RECOVERY": "false"})
    def test_openai_truncation_is_failed_without_executing_partial_calls(self):
        from inquiry_loop.backends.openai_eng import OpenAIModel
        model = OpenAIModel.__new__(OpenAIModel)
        model.model, model.tool_schemas, model.client = 'test-model', [], Mock()
        model.client.chat.completions.create.return_value = SimpleNamespace(choices=[
            SimpleNamespace(finish_reason='length', message=SimpleNamespace(
                content='partial', tool_calls=[tool('write_file', path='unused', content='partial')]))])
        action = Mock()
        with patch.dict(agent.TOOLS, {'write_file': action}):
            result = self.run_task(model)
        self.assertEqual(result.status, RunStatus.FAILED)
        action.assert_not_called()
        self.assertIn('output-token limit', result.error)
        self.assertIn("Attempt 1 · prompt unknown · generated unknown · limit unknown", self.runner.stats_text())
        with contextlib.closing(SessionStore(self.path)) as reopened:
            run, = reopened.runs(result.session_id)
            stats = json.loads(run["stats_json"])
            self.assertEqual(stats["calls"], 1)
            self.assertEqual(stats["attempts"][0]["response_kind"], "mixed")
            self.assertNotIn("unused", run["stats_json"])
            self.assertNotIn("unused", str([e["payload_json"] for e in reopened.events(result.run_id)]))
            self.assertEqual(json.loads(reopened.get_session(result.session_id)["history_json"]), [])

    @patch.dict(os.environ, {"INQUIRY_TOKEN_RECOVERY": "true", "INQUIRY_RECOVERY_CALLS": "1"})
    def test_openai_repeated_tool_truncation_never_saves_fragments(self):
        from inquiry_loop.backends.openai_eng import OpenAIModel
        model = OpenAIModel.__new__(OpenAIModel)
        model.model, model.tool_schemas, model.client = "test", agent.TOOL_SCHEMAS, Mock()
        create = model.client.chat.completions.create
        create.return_value = SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="length", message=SimpleNamespace(content="private text",
                tool_calls=[tool("write_file", path="unused", content="private content")]))])
        action = Mock()
        with patch.dict(agent.TOOLS, {"write_file": action}):
            result = self.run_task(model)
        self.assertEqual(result.status, RunStatus.INCOMPLETE)
        self.assertEqual(create.call_count, 2)
        action.assert_not_called()
        self.assertEqual(result.stats["recoveries"], 1)
        self.assertNotIn("private", str([create.call_args, self.store.events(result.run_id)]))
        self.assertEqual(json.loads(self.store.get_session(result.session_id)["history_json"]), [])

    @patch.dict(os.environ, {"INQUIRY_TOKEN_RECOVERY": "true", "INQUIRY_RECOVERY_CALLS": "1"})
    def test_cli_tool_retry_then_resume_uses_only_completed_edit(self):
        self.enterContext(contextlib.chdir(self.directory.name))
        path = Path(self.directory.name) / "target.txt"
        path.write_text("Before")
        fresh = tool("write_file", path=str(path), content="After", old_text="Before")
        model = Model([ModelTokenLimitError("stop", cause="output", has_tools=True, text="secret fragment"),
                       ModelResponse([fresh], ""), ModelResponse([], "Saved.")])
        args = ["--llm=mlx", "--db", str(self.path)]
        with (patch("inquiry_loop.cli.create_model", return_value=model),
              contextlib.redirect_stdout(io.StringIO()) as output):
            self.assertEqual(cli.main([*args, "Edit"]), 0)
        self.assertEqual(path.read_text(), "After")
        self.assertIn("recoveries 1", output.getvalue())
        self.assertNotIn("secret fragment", output.getvalue())
        session, = self.store.list_sessions()
        resumed = Model()
        with (patch("inquiry_loop.cli.create_model", return_value=resumed),
              contextlib.redirect_stdout(io.StringIO())):
            self.assertEqual(cli.main([*args, "--resume", session["id"], "What changed?"]), 0)
        prompt, = resumed.histories
        self.assertEqual([m["role"] for m in prompt], ["system", "user", "assistant", "tool", "assistant", "user"])
        self.assertNotIn("one smaller operation", str(prompt))
        self.assertNotIn("secret fragment", str(prompt))

    def test_cli_context_retry_survives_session_reload(self):
        model = Model([ModelResponse([], "one"), ModelTokenLimitError("Overflow", cause="context"),
                       ModelResponse([], "two", {"prompt_tokens": 10, "generation_tokens": 3})])
        with (patch.dict(os.environ, {"INQUIRY_TOKEN_RECOVERY": "true", "INQUIRY_RECOVERY_CALLS": "1"}),
              patch("inquiry_loop.cli.create_model", return_value=model),
              patch("builtins.input", side_effect=["first", "second", "/quit"]),
              contextlib.redirect_stdout(io.StringIO()) as output):
            self.assertEqual(cli.main(["--llm=mlx", "--interactive", "--db", str(self.path)]), 0)
        self.assertIn("recoveries 1", output.getvalue())
        self.assertEqual([len(prompt) for prompt in model.histories], [2, 4, 2])
        with contextlib.closing(SessionStore(self.path)) as reopened:
            session, = reopened.list_sessions()
            saved = json.loads(reopened.get_session(session["id"])["history_json"])
            self.assertEqual([m["content"] for m in saved], ["first", "one", "second", "two"])

    @patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="true", INQUIRY_COMPACT_KEEP_TURNS="0",
                INQUIRY_MODEL_SUMMARIES="true", INQUIRY_HISTORY_PREVIEW_CHARS="1024")
    def test_summary_indicator_and_original_history(self):
        older = "Old answer. " * 300
        model = SimpleNamespace(model="fixture", model_id="fixture", close=Mock(), respond=Mock(side_effect=[
            ModelResponse([], older), ModelResponse([], "A short note."), ModelResponse([], "Done.")]))
        with (patch("inquiry_loop.cli.create_model", return_value=model),
              patch("builtins.input", side_effect=["First", "Next", "/quit"]),
              contextlib.redirect_stdout(io.StringIO()) as output):
            self.assertEqual(cli.main(["--llm=strata", "--interactive", "--db", str(self.path)]), 0)
        self.assertIn("1 generated", output.getvalue())
        self.assertIn("A short note.", model.respond.call_args.args[0][2]["content"])
        session, = self.store.list_sessions()
        self.assertEqual(json.loads(self.store.get_session(session["id"])["history_json"])[1]["content"], older)

    @patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="true", INQUIRY_COMPACT_KEEP_TURNS="0",
                INQUIRY_HISTORY_PREVIEW_CHARS="512")
    @patch.dict(os.environ, INQUIRY_MODEL_SUMMARIES="false")
    def test_cli_compacts_answer_only_in_prompt_and_can_resume_full_text(self):
        answer = "start " + "a" * 2000 + " end"
        model = Model([ModelResponse([], answer), ModelResponse([], "Done.")])
        with (patch("inquiry_loop.cli.create_model", return_value=model),
              patch("builtins.input", side_effect=["First", "Next", "/quit"]),
              contextlib.redirect_stdout(io.StringIO()) as output):
            self.assertEqual(cli.main(["--llm=mlx", "--interactive", "--db", str(self.path)]), 0)
        self.assertEqual(len(model.histories), 2)
        self.assertLessEqual(len(model.histories[1][2]["content"]), 512)
        self.assertIn("history turns compacted 1", output.getvalue())
        session, = self.store.list_sessions()
        resumed = Model()
        with patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="false"):
            runner = SessionRunner(self.store, "mlx", "test-model", session["id"])
            runner.run("Recall", resumed, agent.run_agent, RequestMetrics(), 16)
        self.assertEqual(resumed.histories[0][2]["content"], answer)

    @patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="true", INQUIRY_AUTO_COMPACT="true",
                INQUIRY_CONTEXT_LIMIT="2000", INQUIRY_COMPACT_THRESHOLD="0.5", INQUIRY_COMPACT_TARGET="0.4",
                INQUIRY_HISTORY_PREVIEW_CHARS="1024", INQUIRY_COMPACT_KEEP_TURNS="0")
    def test_cli_auto_compaction_reports_unmet_target_without_dropping_request(self):
        # Keep workspace instructions out of this fixed prompt budget.
        self.enterContext(contextlib.chdir(self.directory.name))
        model = Model([ModelResponse([], "answer " * 200), ModelResponse([], "Done.")])
        request = "Preserve this. " * 200
        with (patch("inquiry_loop.cli.create_model", return_value=model),
              patch("builtins.input", side_effect=["First", request, "/quit"]),
              contextlib.redirect_stdout(io.StringIO()) as output):
            self.assertEqual(cli.main(["--llm=mlx", "--interactive", "--db", str(self.path)]), 0)
        self.assertEqual(len(model.histories), 2)
        self.assertEqual(model.histories[1][-1]["content"], request.strip())
        self.assertLessEqual(len(model.histories[1][2]["content"]), 256)
        self.assertEqual(output.getvalue().count("Auto-compaction · estimated prompt"), 1)
        self.assertIn("above target (800)", output.getvalue())

    @patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="false", INQUIRY_AUTO_COMPACT="false",
                INQUIRY_COMPACT_KEEP_TURNS="2", INQUIRY_HISTORY_PREVIEW_CHARS="1024")
    def test_manual_compaction_is_reversible_and_survives_resume_without_replaying_tools(self):
        answer = "earlier answer " * 100
        model = Model([ModelResponse([], answer)] * 3)
        commands = ["First", "Second", "Third", "/compact", "/compact", "/status", "/quit"]
        with (patch("inquiry_loop.cli.create_model", return_value=model),
              patch("builtins.input", side_effect=commands), contextlib.redirect_stdout(io.StringIO()) as output):
            self.assertEqual(cli.main(["--llm=mlx", "--interactive", "--db", str(self.path)]), 0)
        self.assertEqual(len(model.histories), 3)
        self.assertIn("Compacted context · estimated history", output.getvalue())
        self.assertIn("Already compacted", output.getvalue())
        self.assertIn("Manual compaction through turn 1", output.getvalue())
        session, = self.store.list_sessions()
        sid = session["id"]
        self.assertEqual(len(self.store.runs(sid)), 3)
        self.assertEqual(self.store.get_session(sid)["compact_through"], 1)
        resumed = Model()
        with (patch("inquiry_loop.cli.create_model", return_value=resumed),
              patch("builtins.input", side_effect=["Fourth", "Fifth", "/compact off", "Sixth", "/quit"]),
              contextlib.redirect_stdout(io.StringIO())):
            cli.main(["--llm=mlx", "--interactive", "--db", str(self.path), "--resume", sid])
        self.assertEqual(len(resumed.histories), 3)
        for prompt in resumed.histories[:2]:
            self.assertEqual(prompt[1]["content"], "First")
            self.assertLessEqual(len(prompt[2]["content"]), 256)
            self.assertEqual(prompt[4]["content"], answer)
            self.assertEqual(prompt[6]["content"], answer)
        self.assertEqual(resumed.histories[2][2]["content"], answer)
        self.assertEqual(self.store.get_session(sid)["compact_through"], 0)

    @patch.dict(os.environ, INQUIRY_COMPACT_KEEP_TURNS="2")
    def test_compact_ineligible_and_busy_sessions(self):
        with self.assertRaisesRegex(ValueError, "Usage"):
            self.runner.compact(Model(), ["invalid"])
        with self.assertRaisesRegex(ValueError, "Start or resume"):
            self.runner.compact(Model(), [])
        self.run_task()
        with self.store.session_lock(self.runner.sid), self.assertRaisesRegex(ValueError, "running"):
            self.runner.compact(Model(), [])
        self.assertIn("Nothing to compact", self.runner.compact(Model(), []))
        self.assertEqual(self.store.get_session(self.runner.sid)["compact_through"], 0)
        self.runner.mode = "research"
        with self.assertRaisesRegex(ValueError, "standalone"):
            self.runner.compact(Model(), [])

    def test_v4_upgrade_keeps_session_and_replay_data(self):
        path = Path(self.directory.name) / "v4.sqlite3"
        with contextlib.closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE sessions (id TEXT PRIMARY KEY, history_json TEXT, replay_items_json TEXT,
                                       mode TEXT, title_customized INTEGER);
                INSERT INTO sessions VALUES('abc', '[]', '{"1":[]}', 'code', 0);
                PRAGMA user_version=4;
            """)
        with contextlib.closing(SessionStore(path)) as store:
            session = store.get_session("abc")
            self.assertEqual(session["compact_through"], 0)
            self.assertEqual(session["history_json"], "[]")
            self.assertEqual(session["replay_items_json"], '{"1":[]}')

    def test_cli_commands_and_continuing_history(self):
        model = Model()
        output = io.StringIO()
        inputs = ['first', 'second', '/stats', '/sessions', '/new', 'third', '/help', '/bogus', '/quit']
        with patch('inquiry_loop.cli.create_model', return_value=model), patch('builtins.input', side_effect=inputs), contextlib.redirect_stdout(output):
            self.assertEqual(cli.main(['--llm=mlx', '--interactive', '--db', str(self.path)]), 0)
        self.assertEqual([len(h) for h in model.histories], [2, 4, 2])
        self.assertEqual(len(self.store.list_sessions()), 2)
        self.assertIn('Saved sessions:', output.getvalue())
        self.assertIn('kind=generation', output.getvalue())
        self.assertIn('Unknown command', output.getvalue())
        model.close.assert_called_once()

    def test_cli_code_mode_saves_a_model_requested_edit(self):
        self.enterContext(contextlib.chdir(self.directory.name))
        path = Path(self.directory.name) / "draft.txt"
        path.write_text("Keep this. Change this.\n")
        model = Model([ModelResponse([tool("write_file", path=str(path), old_text="Change this.",
                                           content="Edited.")], ""), ModelResponse([], "Saved.")])
        with (patch('inquiry_loop.cli.create_model', return_value=model),
              patch('builtins.input', side_effect=['/code', 'Edit the draft', '/quit']),
              contextlib.redirect_stdout(io.StringIO())):
            self.assertEqual(cli.main(['--llm=mlx', '--db', str(self.path), '--interactive']), 0)
        self.assertEqual(path.read_text(), "Keep this. Edited.\n")

    def test_cli_tool_call_toggle_hides_steps_but_keeps_tools_and_traces(self):
        model = Model([ModelResponse([tool()], ""), ModelResponse([], "Done.")] * 2)
        list_dir = Mock(return_value={"entries": []})
        commands = ["/tool_calls off", "Hidden run", "/tool_calls on", "Visible run", "/quit"]
        with (patch("inquiry_loop.cli.create_model", return_value=model),
              patch.dict(agent.TOOLS, {"list_dir": list_dir}),
              patch("builtins.input", side_effect=commands), contextlib.redirect_stdout(io.StringIO()) as output):
            self.assertEqual(cli.main(["--llm=mlx", "--db", str(self.path), "--interactive"]), 0)
        hidden, visible = output.getvalue().split("Tool calls: on")
        self.assertNotIn("[step 1]", hidden)
        self.assertIn("[step 1] list_dir", visible)
        self.assertEqual(list_dir.call_count, 2)
        session, = self.store.list_sessions()
        for run in self.store.runs(session["id"]):
            self.assertIn("tool_result", [event["kind"] for event in self.store.events(run["id"])])

    def test_cli_resume_command_and_flag_wait_for_new_input(self):
        result = self.run_task(request='original')
        for arguments, commands in ((['--resume', result.session_id], ['/quit']),
                                    ([], ['/resume ' + result.session_id, '/quit'])):
            model = Model()
            with self.subTest(arguments=arguments), patch('inquiry_loop.cli.create_model', return_value=model), patch('builtins.input', side_effect=commands), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(['--llm=mlx', '--interactive', '--db', str(self.path), *arguments]), 0)
            self.assertEqual(model.histories, [])

    def test_cli_delete_session_and_all_restart_the_active_conversation(self):
        first = self.run_task(request='old active history')
        self.runner.new()
        unrelated = self.run_task(request='old inactive history')
        model = Model()
        output = io.StringIO()
        commands = ['/sessions delete all', '/session delete', '/session delete ' + first.session_id[:12],
                    '/stats', 'fresh after single', '/session delete all', '/stats', '/sessions',
                    '/resume ' + unrelated.session_id, 'fresh after all', '/quit']
        with (patch('inquiry_loop.cli.create_model', return_value=model),
              patch('builtins.input', side_effect=commands), contextlib.redirect_stdout(output)):
            self.assertEqual(cli.main(['--llm=mlx', '--db', str(self.path), '--interactive',
                                       '--resume', first.session_id]), 0)
        self.assertEqual([len(history) for history in model.histories], [2, 2])
        self.assertIn('Use /sessions to list or /session delete ID|all to delete.', output.getvalue())
        self.assertIn('Usage: /session delete ID|all', output.getvalue())
        self.assertIn(f'Deleted session {first.session_id}.', output.getvalue())
        self.assertIn('Deleted 2 saved sessions.', output.getvalue())
        self.assertEqual(output.getvalue().count('No active session.'), 2)
        self.assertIn('No saved sessions.', output.getvalue())
        self.assertIn('Session ID not found', output.getvalue())
        self.assertEqual([session['title'] for session in self.store.list_sessions()], ['fresh after all'])
        model.close.assert_called_once()

    def test_cli_renames_a_session_and_lists_the_new_title(self):
        first = self.run_task()
        output = io.StringIO()
        commands = [f'/session {first.session_id[:12]} rename "Alex\'s research"', '/sessions', '/quit']
        with (patch('inquiry_loop.cli.create_model', return_value=Model()),
              patch('builtins.input', side_effect=commands), contextlib.redirect_stdout(output)):
            self.assertEqual(cli.main(['--llm=mlx', '--db', str(self.path), '--interactive']), 0)
        self.assertIn(f"Renamed session {first.session_id} to Alex's research.", output.getvalue())
        self.assertIn(f"{first.session_id}  mlx / test-model  [code] Alex's research", output.getvalue())

    def test_failed_cli_request_exits_nonzero_and_saves_failure(self):
        model = Model([ValueError('bad output')])
        with patch('inquiry_loop.cli.create_model', return_value=model), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(['--llm=mlx', '--db', str(self.path), 'request']), 1)
        run = self.store.runs(self.store.list_sessions()[0]['id'])[0]
        self.assertEqual(run['status'], 'failed')

    def test_same_session_cannot_run_concurrently(self):
        sid = self.runner.new()
        other_store = SessionStore(self.path)
        self.addCleanup(other_store.close)
        other = SessionRunner(other_store, 'mlx', 'test-model', sid)
        model = Model()
        with self.store.session_lock(sid), self.assertRaisesRegex(ValueError, 'another process'):
            other.run('task', model, agent.run_agent, RequestMetrics(), 16)
        self.assertEqual(model.histories, [])
        self.assertEqual(self.store.runs(sid), [])

    def test_abandoned_run_is_interrupted_without_tool_replay(self):
        sid = self.runner.new()
        rid = self.store.start_run(sid, 'abandoned')
        self.store.event(rid, 'tool_started', {'name': 'write_file'})
        self.run_task()
        runs = {r['id']: r for r in self.store.runs(sid)}
        self.assertEqual(runs[rid]['status'], 'interrupted')
        self.assertIn('may already have occurred', runs[rid]['error'])
        self.assertEqual([e['kind'] for e in self.store.events(rid)], ['tool_started', 'run_finished'])

    def test_no_trace_creates_no_database_and_rejects_resume(self):
        path = Path(self.directory.name) / 'unused.sqlite3'
        with patch('inquiry_loop.cli.create_model', return_value=Model()), contextlib.redirect_stdout(io.StringIO()):
            cli.main(['--no-trace', '--db', str(path), 'task'])
        self.assertFalse(path.exists())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(['--no-trace', '--resume', 'id', '-i'])


if __name__ == '__main__':
    unittest.main()
