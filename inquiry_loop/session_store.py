"""SQLite conversation checkpoints and append-only execution traces."""
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import time
from uuid import uuid4

from inquiry_loop.auto_compaction import manual_plan
from inquiry_loop.cancellation import RequestCancelled
from inquiry_loop.history_summaries import prepare_summaries
from inquiry_loop.prompt_usage import prior_skill_receipts
from inquiry_loop.response_types import RunContext, RunResult, RunStatus

from inquiry_loop.paths import STATE_DIR

DEFAULT_DB = STATE_DIR / 'sessions.sqlite3'


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(value):
    return json.dumps(value, ensure_ascii=False, default=str)


class SessionStore:
    def __init__(self, path=DEFAULT_DB):
        self.path = None
        if str(path) != ':memory:':
            path = Path(path).expanduser().resolve()
            self.path = path
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            # Limit access when creating a database that may hold source text.
            fd = os.open(path, os.O_CREAT | os.O_WRONLY, 0o600)
            os.close(fd)
        self.db = sqlite3.connect(str(path), timeout=5)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA foreign_keys=ON')
        try:
            self._initialize_schema()
        except BaseException:
            self.db.close()
            raise

    def _initialize_schema(self):
        schema = '''
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                title TEXT NOT NULL, backend TEXT NOT NULL, model TEXT NOT NULL,
                cwd TEXT NOT NULL, history_json TEXT NOT NULL DEFAULT '[]',
                mode TEXT NOT NULL DEFAULT 'code', replay_items_json TEXT NOT NULL DEFAULT '{}',
                title_customized INTEGER NOT NULL DEFAULT 0, compact_through INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id),
                status TEXT NOT NULL, request TEXT NOT NULL, started_at TEXT NOT NULL,
                finished_at TEXT, elapsed REAL, stats_json TEXT, answer TEXT, error TEXT);
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES runs(id),
                created_at TEXT NOT NULL, kind TEXT NOT NULL, payload_json TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS runs_session ON runs(session_id, started_at);
            CREATE INDEX IF NOT EXISTS events_run ON events(run_id, id);
        '''
        if self.db.execute('PRAGMA user_version').fetchone()[0] == 7:
            return
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            version = self.db.execute('PRAGMA user_version').fetchone()[0]
            if version not in (0, 1, 2, 3, 4, 5, 6, 7):
                raise ValueError(f'Unsupported session database schema: {version}')
            if version == 0:
                for statement in schema.strip().rstrip(';').split(';'):
                    self.db.execute(statement)
            columns = {column['name'] for column in self.db.execute('PRAGMA table_info(sessions)')}
            if 'mode' not in columns:
                self.db.execute("ALTER TABLE sessions ADD COLUMN mode TEXT NOT NULL DEFAULT 'code'")
            if 'replay_items_json' not in columns:
                self.db.execute("ALTER TABLE sessions ADD COLUMN replay_items_json TEXT NOT NULL DEFAULT '{}'")
            if 'title_customized' not in columns:
                self.db.execute('ALTER TABLE sessions ADD COLUMN title_customized INTEGER NOT NULL DEFAULT 0')
            if 'compact_through' not in columns:
                self.db.execute('ALTER TABLE sessions ADD COLUMN compact_through INTEGER NOT NULL DEFAULT 0')
            self.db.execute('''CREATE TABLE IF NOT EXISTS session_skill_pins (
                session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
                source TEXT NOT NULL, name TEXT NOT NULL, digest TEXT NOT NULL)''')
            if 'reasoning_effort' not in columns:
                self.db.execute('ALTER TABLE sessions ADD COLUMN reasoning_effort TEXT')
            self.db.execute('PRAGMA user_version=7')

    @contextmanager
    def session_lock(self, sid):
        # An OS lock is released even after a killed process. Separate sessions
        # can run concurrently; the same session cannot execute tools twice.
        if self.path is None:
            yield
            return
        lock_dir = self.path.with_name(self.path.name + '.locks')
        lock_dir.mkdir(mode=0o700, exist_ok=True)
        fd = os.open(lock_dir / (sid + '.lock'), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                if os.name == 'nt':
                    import msvcrt
                    # A fresh descriptor starts at zero. Windows permits locking
                    # beyond EOF, so even an empty lock file needs no writes.
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (BlockingIOError, PermissionError) as exc:
                raise ValueError('This session is running in another process; wait or use /new.') from exc
            yield
        finally:
            os.close(fd)

    def recover_unfinished(self, sid):
        # Called only under the session lock: no active runner owns these runs.
        with self.db:
            for run in self.db.execute('SELECT id FROM runs WHERE session_id=? AND status=?',
                                       (sid, RunStatus.RUNNING.value)).fetchall():
                error = 'Previous process ended without a terminal checkpoint; tool effects may already have occurred.'
                self.db.execute('UPDATE runs SET status=?,finished_at=?,error=? WHERE id=?',
                                (RunStatus.INTERRUPTED.value, now(), error, run['id']))
                self.db.execute('INSERT INTO events(run_id,created_at,kind,payload_json) VALUES(?,?,?,?)',
                                (run['id'], now(), 'run_finished', encode({'status': 'interrupted', 'error': error})))

    def close(self):
        self.db.close()

    def create_session(self, backend, model, cwd=None, *, mode='code', skill_pin=None):
        sid = uuid4().hex
        stamp = now()
        with self.db:
            self.db.execute('INSERT INTO sessions(id,created_at,updated_at,title,backend,model,cwd,history_json,mode) '
                            'VALUES(?,?,?,?,?,?,?,?,?)',
                            (sid, stamp, stamp, 'New session', backend, model,
                             os.path.realpath(cwd or os.getcwd()), '[]', mode))
            if skill_pin:
                self.db.execute("INSERT INTO session_skill_pins VALUES(?,?,?,?)", (sid, *skill_pin))
        return sid

    def skill_pin(self, sid):
        row = self.db.execute("SELECT source,name,digest FROM session_skill_pins WHERE session_id=?",
                              (sid,)).fetchone()
        return tuple(row) if row else None

    def set_skill_pin(self, sid, pin):
        with self.session_lock(sid), self.db:
            if pin is None:
                self.db.execute("DELETE FROM session_skill_pins WHERE session_id=?", (sid,))
            else:
                self.db.execute("INSERT OR REPLACE INTO session_skill_pins VALUES(?,?,?,?)", (sid, *pin))

    def revoke_skill(self, cwd, source):
        with self.db:
            self.db.execute("""DELETE FROM session_skill_pins WHERE source=? AND session_id IN
                               (SELECT id FROM sessions WHERE cwd=?)""", (source, os.path.realpath(cwd)))

    def get_session(self, prefix):
        # Prefixes are matched literally, never as SQL LIKE patterns.
        matches = [dict(row) for row in self.db.execute(
            'SELECT * FROM sessions WHERE substr(id,1,?)=? LIMIT 2', (len(prefix), prefix))]
        if len(matches) != 1:
            raise ValueError('Session ID not found or ambiguous; use /sessions for a full ID.')
        return matches[0]

    def list_sessions(self):
        return [dict(r) for r in self.db.execute(
            'SELECT id,created_at,updated_at,title,backend,model,cwd,mode FROM sessions ORDER BY updated_at DESC,id')]

    def rename_session(self, prefix, title):
        title = title.strip()
        if not title or not title.isprintable():
            raise ValueError('Enter a nonempty, single-line session title.')
        if not prefix:
            raise ValueError('Enter a session ID or unique prefix.')
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            sid = self.get_session(prefix)['id']
            self.db.execute('UPDATE sessions SET title=?, title_customized=1 WHERE id=?', (title, sid))
        return sid, title

    def delete_session(self, prefix):
        sid = self.get_session(prefix)['id']
        with self.session_lock(sid), self.db:
            self.db.execute('DELETE FROM events WHERE run_id IN (SELECT id FROM runs WHERE session_id=?)',
                            (sid,))
            self.db.execute('DELETE FROM runs WHERE session_id=?', (sid,))
            if not self.db.execute('DELETE FROM sessions WHERE id=?', (sid,)).rowcount:
                raise ValueError('Session no longer exists.')
        return sid

    def delete_all_sessions(self):
        with ExitStack() as locks, self.db:
            # Freeze the set of sessions and keep their locks until commit.
            self.db.execute('BEGIN IMMEDIATE')
            for row in self.db.execute('SELECT id FROM sessions ORDER BY id'):
                locks.enter_context(self.session_lock(row['id']))
            self.db.execute('DELETE FROM events')
            self.db.execute('DELETE FROM runs')
            return self.db.execute('DELETE FROM sessions').rowcount

    def history_summaries(self, sid):
        # Optional cache, independent of the authoritative session checkpoint.
        with self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS history_summaries (
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                message_index INTEGER NOT NULL, source_hash TEXT NOT NULL, summary TEXT NOT NULL,
                PRIMARY KEY(session_id, message_index))""")
        return {(row["message_index"], row["source_hash"]): row["summary"] for row in self.db.execute(
            "SELECT message_index, source_hash, summary FROM history_summaries WHERE session_id=?", (sid,))}

    def save_history_summary(self, sid, index, key, note):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO history_summaries VALUES(?,?,?,?)", (sid, index, key, note))

    def start_run(self, sid, request, *, effort=None):
        rid = uuid4().hex
        stamp = now()
        with self.db:
            self.db.execute('INSERT INTO runs(id,session_id,status,request,started_at) VALUES(?,?,?,?,?)',
                            (rid, sid, RunStatus.RUNNING.value, request, stamp))
            self.db.execute('UPDATE sessions SET updated_at=?, reasoning_effort=COALESCE(?, reasoning_effort), '
                            'title=CASE WHEN title_customized=0 AND title=? THEN ? ELSE title END WHERE id=?',
                            (stamp, effort, 'New session', request[:100], sid))
        return rid

    def event(self, rid, kind, payload):
        # Commit before a tool starts: interrupted actions must remain visible.
        with self.db:
            self.db.execute('INSERT INTO events(run_id,created_at,kind,payload_json) VALUES(?,?,?,?)',
                            (rid, now(), kind, encode(payload)))

    def finish_run(self, result, history, replay_items=None):
        with self.db:
            self.db.execute('UPDATE runs SET status=?,finished_at=?,elapsed=?,stats_json=?,answer=?,error=? WHERE id=?',
                            (result.status.value, now(), result.elapsed, encode(result.stats),
                             "" if result.status == RunStatus.INCOMPLETE else result.answer, result.error, result.run_id))
            # Only normal answers advance conversation checkpoints. Failed,
            # interrupted, and budget-stopped actions are never replayed.
            if result.status == RunStatus.COMPLETED:
                self.db.execute('UPDATE sessions SET history_json=?, replay_items_json=?, updated_at=? WHERE id=?',
                                (encode(history), encode(replay_items or {}), now(), result.session_id))
            self.db.execute('INSERT INTO events(run_id,created_at,kind,payload_json) VALUES(?,?,?,?)',
                            (result.run_id, now(), 'run_finished', encode({
                                'status': result.status.value, 'elapsed': result.elapsed,
                                'stats': result.stats, 'error': result.error})))

    def runs(self, sid):
        return [dict(r) for r in self.db.execute('SELECT * FROM runs WHERE session_id=? ORDER BY started_at,id', (sid,))]

    def events(self, rid):
        return [dict(r) for r in self.db.execute('SELECT * FROM events WHERE run_id=? ORDER BY id', (rid,))]

    def completed_run_events(self, sid, kind):
        """Return matching event payloads per completed run, including empty groups."""
        grouped = {}
        for row in self.db.execute(
                'SELECT runs.id, events.payload_json FROM runs '
                'LEFT JOIN events ON events.run_id=runs.id AND events.kind=? '
                'WHERE runs.session_id=? AND runs.status=? ORDER BY runs.started_at,runs.id,events.id',
                (kind, sid, RunStatus.COMPLETED.value)):
            payloads = grouped.setdefault(row['id'], [])
            if row['payload_json'] is not None:
                payloads.append(json.loads(row['payload_json']))
        return grouped.values()


class SessionRunner:
    def __init__(self, store, backend, model, sid=None, *, mode='code', legacy_model=None, cwd=None):
        self.store, self.backend, self.model = store, backend, model
        self.mode = mode
        self.cwd = cwd
        self.pending_skill = None
        self.sid = None
        if sid:
            self.resume(sid, legacy_model=legacy_model)

    def saved_effort(self):
        if not self.sid or self.backend not in ("moe", "openai"):
            return None
        row = self.store.db.execute("SELECT reasoning_effort FROM sessions WHERE id=?", (self.sid,)).fetchone()
        if row and row[0] is not None:
            return row[0]
        # Older sessions recorded the setting only in the run trace.
        event = self.store.db.execute(
            """SELECT e.payload_json FROM runs r JOIN events e ON e.run_id=r.id
               WHERE r.session_id=? AND e.kind='run_started'
               ORDER BY r.started_at DESC, e.id DESC LIMIT 1""", (self.sid,)).fetchone()
        if event:
            return json.loads(event[0]).get("settings", {}).get("reasoning_effort")

    def save_effort(self, effort):
        if self.sid:
            with self.store.session_lock(self.sid), self.store.db:
                self.store.db.execute("UPDATE sessions SET reasoning_effort=? WHERE id=?", (effort, self.sid))

    def skill_pin(self):
        return self.store.skill_pin(self.sid) if self.sid else self.pending_skill

    def set_skill_pin(self, pin):
        if self.sid:
            self.store.set_skill_pin(self.sid, pin)
        else:
            self.pending_skill = pin

    def new(self):
        self.sid = self.store.create_session(self.backend, self.model, cwd=self.cwd, mode=self.mode,
                                             skill_pin=self.pending_skill)
        self.pending_skill = None
        return self.sid

    def resume(self, prefix, *, legacy_model=None):
        session = self.store.get_session(prefix)
        matching_model = session['model'] == self.model or (legacy_model is not None and
                                                           session['model'] == legacy_model)
        if session['backend'] != self.backend or not matching_model:
            raise ValueError(f"Session uses {session['backend']} / {session['model']}; restart with that backend/model or use /new.")
        if session['cwd'] != os.path.realpath(self.cwd or os.getcwd()):
            raise ValueError(f"Session working directory differs: {session['cwd']}; restart there or use /new.")
        self.pending_skill = None
        self.sid = session['id']
        self.mode = session['mode']
        return self.sid

    def compact(self, model, args):
        if args not in ([], ["off"]):
            raise ValueError("Usage: /compact [off]")
        if self.mode == "research":
            raise ValueError("Research questions are standalone. Use /compact in Chat or Code.")
        if not self.sid:
            raise ValueError("Start or resume a saved conversation before using /compact.")
        with self.store.session_lock(self.sid), self.store.db:
            session = self.store.get_session(self.sid)
            through = session["compact_through"]
            if args:
                boundary, notice = 0, "Manual compaction cleared. Configured automatic settings still apply."
            else:
                context = RunContext(replay_items=json.loads(session["replay_items_json"]), budget=None)
                history = context.model_messages(model, prior_skill_receipts(json.loads(session["history_json"])))
                boundary, notice = manual_plan(history, through)
            if boundary != through:
                self.store.db.execute("UPDATE sessions SET compact_through=? WHERE id=?", (boundary, self.sid))
            return notice

    def run(self, request, model, run_fn, metrics, max_steps, *, run_settings=None, on_event=None, cancellation=None):
        if self.sid is None:
            self.new()
        with self.store.session_lock(self.sid):
            self.store.recover_unfinished(self.sid)
            return self._run_locked(request, model, run_fn, metrics, max_steps, run_settings, on_event, cancellation)

    def _run_locked(self, request, model, run_fn, metrics, max_steps, run_settings, on_event, cancellation):
        session = self.store.get_session(self.sid)
        def emit(kind, payload):
            self.store.event(rid, kind, payload)
            if on_event is not None:
                on_event(kind, payload)

        context = RunContext(previous_messages=json.loads(session['history_json']),
                             replay_items=json.loads(session['replay_items_json']),
                             emit=emit, cancellation=cancellation)
        if session["compact_through"]:
            # Count from the end so retries dropping older turns cannot compact a newer one.
            total = sum(m["role"] == "user" for m in context.previous_messages)
            context.manual_keep = max(0, total - session["compact_through"])
        settings = {name: getattr(model, name) for name in (
            'max_tokens', 'max_context_tokens', 'prefill_step_size', 'enable_thinking', 'reasoning_budget',
            'timeout_seconds'
        ) if type(getattr(model, name, None)) in (int, float, bool)}
        if self.backend in ('openai', 'moe') and isinstance(getattr(model, 'reasoning_effort', None), str):
            settings['reasoning_effort'] = model.reasoning_effort
        rid = self.store.start_run(self.sid, request, effort=settings.get("reasoning_effort"))
        if context.budget:
            settings.update(recovery_calls=context.budget.retries, token_margin=context.budget.margin,
                            malformed_tool_retries=context.budget.malformed_limit)
        settings.update(run_settings or {})
        context.emit('run_started', {'request': request, 'backend': self.backend,
                                    'model': self.model, 'mode': self.mode, 'max_steps': max_steps,
                                    'settings': settings})
        started = time.monotonic()
        answer, error = '', None
        try:
            context.check_cancelled()
            if self.mode in ("chat", "code") and self.backend != "stub":
                max_steps -= prepare_summaries(self.store, self.sid, model, context, metrics, max_steps)
                context.check_cancelled()
            answer = run_fn(request, model, max_steps=max_steps, metrics=metrics, context=context)
        except RequestCancelled:
            context.status = RunStatus.INTERRUPTED
        except KeyboardInterrupt:
            context.status = RunStatus.INTERRUPTED
            error = 'Interrupted by user; tool effects may already have occurred.'
            raise
        except Exception as exc:
            context.status = RunStatus.FAILED
            error = f'{type(exc).__name__}: {exc}'
        finally:
            if cancellation is not None and cancellation.seal():
                context.status, answer, error = RunStatus.INTERRUPTED, '', None
            result = RunResult(rid, self.sid, context.status, answer,
                               time.monotonic() - started, metrics.as_dict(), error)
            self.store.finish_run(result, context.messages, context.replay_items)
        return result

    def stats_text(self, prefix=None):
        sid = self.store.get_session(prefix)["id"] if prefix else self.sid
        if sid is None:
            return 'No active session. Enter a task or use /resume ID.'
        session = self.store.get_session(sid)
        runs = self.store.runs(sid)
        lines = [f'Session {sid}: {session["backend"]} / {session["model"]}',
                 f'{len(runs)} run(s). Rates use each backend\'s reported measurement; request and decode rates differ.']
        for run in runs:
            stats = json.loads(run['stats_json'] or '{}')
            elapsed = f"{run['elapsed']:.2f}s" if run['elapsed'] is not None else 'unfinished'
            rate = stats.get('tokens_per_second')
            rate = f'{rate:.2f}' if rate is not None else 'N/A'
            if 0 < stats.get('measured_calls', 0) < stats.get('calls', 0):
                rate += f" ({stats['measured_calls']}/{stats['calls']} calls measured)"
            lines.append(f"{run['id']} [{run['status']}] {elapsed}, tokens/s={rate}, "
                         f"kind={stats.get('speed_kind') or 'unknown'}, model calls={stats.get('calls', 0)}")
            if stats.get("file_reads"):
                lines.append(f"  File reads: {stats['file_reads']}, overlapping={stats['overlapping_reads']}, "
                             f"fully repeated={stats['redundant_reads']}, overview={stats['overview_guidance']}")
            if stats.get("summary_status"):
                lines.append(f"  History summaries · {stats['summary_status']}")
            for index, attempt in enumerate(stats.get("attempts", []), 1):
                prompt = attempt.get("prompt_tokens")
                generated = attempt.get("completion_tokens")
                reason = attempt.get("cause")
                if prompt is not None or generated is not None or reason or attempt.get("history_summary") or attempt.get("working_note") or attempt.get("active_reads_compacted"):
                    lines.append(f"  Attempt {index} · prompt {prompt if prompt is not None else 'unknown'}"
                                 f" · generated {generated if generated is not None else 'unknown'}"
                                 + (f" · reasoning {attempt['reasoning_tokens']}" if "reasoning_tokens" in attempt else "")
                                 + (" · history summary" if attempt.get("history_summary") else "")
                                 + (f" · limit {reason}" if reason else ""))
                    if attempt.get("working_note"):
                        lines[-1] += " · working note " + ("generated" if attempt.get("working_note_generated") else "fallback")
                        if "working_note_kept_chars" in attempt:
                            lines[-1] += (f" (shortened from {attempt['working_note_original_chars']:,} "
                                          f"to {attempt['working_note_kept_chars']:,} characters)")
                        if attempt.get("working_note_fallback"):
                            lines[-1] += f" ({attempt['working_note_fallback']})"
                        if attempt.get("working_notes_suspended"):
                            lines[-1] += " · working notes suspended for this request"
                    if attempt.get("active_reads_compacted"):
                        lines[-1] += (f" · active reads compacted {attempt['active_reads_compacted']}"
                                      f" (~{attempt['estimated_active_tokens_saved']:,} tokens saved,"
                                      f" {attempt['working_notes_used']} working notes used)")
                    if cap := attempt.get("auto_compaction", {}).get("retry_preview_chars"):
                        lines[-1] += f" · overflow preview cap {cap} characters"
        return '\n'.join(lines)
