"""Persistent receipts and run metadata for the live comparison sessions."""
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from .journal import Journal


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


class RunAudit:
    def __init__(self, root, session, period):
        self.period = period
        self._pending_receipt = None
        self.path = Path(root) / "runs" / f"{session}.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.executescript("""
                CREATE TABLE commands(key TEXT PRIMARY KEY, request TEXT, reply TEXT, error TEXT);
                CREATE TABLE events(id INTEGER PRIMARY KEY, run TEXT, body TEXT);
                CREATE INDEX run_events ON events(run, id);
                CREATE TABLE archives(run TEXT PRIMARY KEY, config TEXT, last INTEGER, status TEXT, error TEXT, details TEXT);
                CREATE TABLE scores(run TEXT, start INTEGER, body TEXT, PRIMARY KEY(run,start));
                CREATE TABLE segments(run TEXT, segment INTEGER, summary TEXT, events TEXT, PRIMARY KEY(run,segment));
            """)

    def connect(self):
        return sqlite3.connect(self.path, isolation_level=None)

    def event_body(self, seq, event, **details):
        return dict(kind="event", event=event, seq=max(seq, 0), last_published_seq=seq,
                    t=round(max(seq, 0)*self.period, 10),
                    wall_time_utc=datetime.now(timezone.utc).isoformat(), **details)

    def event(self, run, seq, event, **details):
        data = self.event_body(seq, event, **details)
        with closing(self.connect()) as db:
            db.execute("INSERT INTO events(run,body) VALUES(?,?)", (run, encode(data)))

    def events(self, run):
        self._flush_receipt()
        with closing(self.connect()) as db:
            rows = db.execute("SELECT id,body FROM events WHERE run=? ORDER BY id", (run,))
            return [dict(json.loads(body), event_id=index) for index, body in rows]

    def archive(self, run, config, last, status, error, details=None, *, next_run=None):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN")
            db.execute("INSERT INTO archives VALUES(?,?,?,?,?,?)",
                       (run, encode(config), last, status, error, encode(details)))
            if next_run is not None:
                identifier, next_status = next_run
                created = self.event_body(-1, "created", status=next_status)
                db.execute("INSERT INTO events(run,body) VALUES(?,?)", (identifier, encode(created)))

    def open_journal(self, session, run, status):
        """Keep the prior writer usable until its archive and the new creation event commit."""
        previous = getattr(session, "log", None)
        journal = Journal(session.root, run)
        try:
            if previous is None:
                self.event(run, -1, "created", status=status)
            else:
                barrier = previous.barrier()
                if not barrier.wait(10):
                    raise OSError("保存上一轮实验记录超时")
                self.archive(session.run, asdict(session.config), session.last_published, session.status,
                             session.error or barrier.error or "", next_run=(run, status))
        except Exception as exc:
            journal.discard()
            if isinstance(exc, sqlite3.Error):
                raise OSError(f"保存运行记录失败：{exc}") from exc
            raise
        if previous is not None:
            previous.close()
        return journal

    def archived(self, run):
        with closing(self.connect()) as db:
            row = db.execute("SELECT config,last,status,error FROM archives WHERE run=?", (run,)).fetchone()
        if row is None:
            raise KeyError(run)
        return json.loads(row[0]), *row[1:]

    def archive_details(self, run):
        with closing(self.connect()) as db:
            row = db.execute("SELECT details FROM archives WHERE run=?", (run,)).fetchone()
        if row is None:
            raise KeyError("找不到本会话的运行记录")
        return json.loads(row[0])

    def archive_list(self, *, include_config=False):
        with closing(self.connect()) as db:
            rows = db.execute("SELECT run,config,last FROM archives ORDER BY rowid")
            if include_config:
                return [dict(run=run, seq=last, config=json.loads(cfg)) for run,cfg,last in rows]
            return [dict(run=run, scenario=json.loads(cfg)["scenario"], last=last) for run,cfg,last in rows]

    def save_segment(self, run, summary, events):
        with closing(self.connect()) as db:
            db.execute("INSERT INTO segments VALUES(?,?,?,?)",
                       (run, summary["segment"], encode(summary), encode(events)))

    def segment(self, run, index):
        with closing(self.connect()) as db:
            row = db.execute("SELECT summary,events FROM segments WHERE run=? AND segment=?", (run,index)).fetchone()
        if row is None:
            raise KeyError(index)
        return json.loads(row[0]), json.loads(row[1])

    def segments(self, run):
        with closing(self.connect()) as db:
            rows = db.execute("SELECT summary FROM segments WHERE run=? AND segment>0 ORDER BY segment", (run,))
            return [json.loads(body) for body, in rows]

    def _flush_receipt(self):
        if self._pending_receipt is None:
            return
        key, reply, event = self._pending_receipt
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            changed = db.execute("UPDATE commands SET reply=? WHERE key=? AND reply IS NULL", (encode(reply), key))
            if changed.rowcount and event is not None:
                db.execute("INSERT INTO events(run,body) VALUES(?,?)", (event[0], encode(event[1])))
            db.commit()
        self._pending_receipt = None

    def apply_once(self, key, request, apply, *, reject=None, applied_event=None, allow_reset_lookup=False,
                   retry_unapplied_reset=False):
        """Reserve before execution. A transient save failure retains one reply for the next retry."""
        self._flush_receipt()
        signature = encode(request)
        with closing(self.connect()) as db:
            row = db.execute("SELECT request,reply FROM commands WHERE key=?", (key,)).fetchone()
            if row is not None:
                lookup = allow_reset_lookup and json.loads(row[0])[:2] == request[:2]
                if row[0] != signature and not lookup:
                    reason = "指令标识已用于其他操作"
                    if reject:
                        reject(reason)
                    raise ValueError(reason)
                if row[1] is not None:
                    return json.loads(row[1])
                if not retry_unapplied_reset:
                    raise ValueError("该操作已接收，结果尚未确认")
            else:
                db.execute("INSERT INTO commands(key,request) VALUES(?,?)", (key, signature))
            try:
                reply = apply()
            except (ValueError, TypeError, KeyError) as exc:
                if reject:
                    reject(str(exc))
                # Invalid fields can be corrected under the same key.
                db.execute("DELETE FROM commands WHERE key=?", (key,))
                raise
        event = applied_event(reply) if applied_event else None
        self._pending_receipt = (key, reply, event)
        self._flush_receipt()
        return reply

    def save_score(self, run, start, value):
        with closing(self.connect()) as db:
            db.execute("INSERT INTO scores VALUES(?,?,?)", (run, start, encode(value)))

    def score(self, run, start):
        with closing(self.connect()) as db:
            row = db.execute("SELECT body FROM scores WHERE run=? AND start=?", (run, start)).fetchone()
        return json.loads(row[0]) if row else None

    def scores(self, run):
        with closing(self.connect()) as db:
            rows = db.execute("SELECT start,body FROM scores WHERE run=?", (run,))
            return {start: json.loads(value) for start,value in rows}

    def command(self, session, kind, key, run, settings):
        """Called under the session lock; reserve the key before changing the simulation."""
        if session.closed:
            raise KeyError("会话已释放")
        details = dict(command=kind, key=key, target_run=run, settings=settings)
        if not isinstance(key, str) or not 1 <= len(key) <= 128:
            session._event("command_rejected", reason="需要有效指令标识", command=kind)
            raise ValueError("需要有效指令标识")
        def reject(reason):
            session._event("command_rejected", reason=reason, **details)

        def applied(reply):
            body = self.event_body(session.last_published, "command_applied", **details,
                                   **{k: v for k, v in reply.items() if k != "key"}, receipt=reply)
            return session.run, body

        # A committed reset changes the run ID under this lock. If the target is still
        # current, a reserved reset with the same signature can safely be attempted again.
        return self.apply_once(key, [kind, run, settings],
                               lambda: session._apply_command(kind, key, run, settings),
                               reject=reject, applied_event=applied,
                               retry_unapplied_reset=(kind == "reset" and run == session.run))
