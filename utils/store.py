"""
SQLite persistence — trades, account snapshot, equity curve, active strategy,
decision journal, LLM call log, regime snapshots, Raven research state.
Everything survives a process restart; the database lives next to the
project as wolfstreet.db (gitignored).
"""
import json
import os
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "wolfstreet.db"


class Store:
    def __init__(self, path: str | Path = DB_PATH):
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key   TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trades (
                    id     INTEGER PRIMARY KEY,
                    status TEXT NOT NULL,
                    data   TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS equity (
                    ts      TEXT NOT NULL,
                    balance REAL NOT NULL,
                    equity  REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS journal (
                    ts         TEXT NOT NULL,
                    symbol     TEXT NOT NULL,
                    action     TEXT NOT NULL,
                    reason     TEXT,
                    regime     TEXT,
                    playbook   TEXT,
                    confidence REAL,
                    price      REAL,
                    details    TEXT
                );
                CREATE TABLE IF NOT EXISTS llm_calls (
                    ts    TEXT NOT NULL,
                    model TEXT NOT NULL,
                    task  TEXT NOT NULL,
                    ok    INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_llm_calls_ts ON llm_calls(ts);
                CREATE TABLE IF NOT EXISTS regime_snapshots (
                    ts     TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    regime TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_regime_snapshots_ts ON regime_snapshots(ts);
                """
            )
            journal_columns = {
                row[1] for row in self.conn.execute("PRAGMA table_info(journal)")
            }
            if "details" not in journal_columns:
                self.conn.execute("ALTER TABLE journal ADD COLUMN details TEXT")

    # ── meta (account snapshot, strategy) ──
    def set_meta(self, key: str, value) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(value)),
            )

    def get_meta(self, key: str, default=None):
        with self._lock:
            row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    # ── trades ──
    def save_trade(self, trade: dict) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO trades(id, status, data) VALUES(?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET status=excluded.status, data=excluded.data",
                (trade["id"], trade.get("status", "open"), json.dumps(trade)),
            )

    def load_trades(self, status: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT data FROM trades WHERE status=? ORDER BY id", (status,)
        ).fetchall()
        return [json.loads(row[0]) for row in rows]

    # ── equity curve ──
    def add_equity_point(self, ts: str, balance: float, equity: float, keep: int = 5000) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO equity(ts, balance, equity) VALUES(?, ?, ?)",
                (ts, balance, equity),
            )
            self.conn.execute(
                "DELETE FROM equity WHERE rowid NOT IN "
                "(SELECT rowid FROM equity ORDER BY rowid DESC LIMIT ?)",
                (keep,),
            )

    def load_equity_tail(self, limit: int = 120) -> list[dict]:
        rows = self.conn.execute(
            "SELECT ts, balance, equity FROM equity ORDER BY rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [{"time": r[0], "balance": r[1], "equity": r[2]} for r in reversed(rows)]

    # ── decision journal ──
    def add_journal(self, entry: dict, keep: int = 20000) -> None:
        details = entry.get("details")
        encoded_details = (
            json.dumps(details, ensure_ascii=True, separators=(",", ":"))
            if details is not None else None
        )
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO journal(ts, symbol, action, reason, regime, playbook, "
                "confidence, price, details) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (entry.get("ts"), entry.get("symbol"), entry.get("action"),
                 entry.get("reason"), entry.get("regime"), entry.get("playbook"),
                 entry.get("confidence"), entry.get("price"), encoded_details),
            )
            self.conn.execute(
                "DELETE FROM journal WHERE rowid NOT IN "
                "(SELECT rowid FROM journal ORDER BY rowid DESC LIMIT ?)",
                (keep,),
            )

    def load_journal(self, symbol: str | None = None, limit: int = 200) -> list[dict]:
        if symbol:
            rows = self.conn.execute(
                "SELECT ts, symbol, action, reason, regime, playbook, confidence, "
                "price, details "
                "FROM journal WHERE symbol=? ORDER BY rowid DESC LIMIT ?",
                (symbol, limit)).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT ts, symbol, action, reason, regime, playbook, confidence, "
                "price, details "
                "FROM journal ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
        keys = (
            "ts", "symbol", "action", "reason", "regime", "playbook",
            "confidence", "price", "details",
        )
        entries = []
        for row in rows:
            entry = dict(zip(keys, row))
            if entry["details"]:
                try:
                    entry["details"] = json.loads(entry["details"])
                except (TypeError, json.JSONDecodeError):
                    pass
            entries.append(entry)
        return entries

    # ── LLM call audit log (Raven) ──
    def add_llm_call(self, model: str, task: str, ok: bool, keep: int = 20000) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO llm_calls(ts, model, task, ok) VALUES(?, ?, ?, ?)",
                (ts, model, task, int(bool(ok))),
            )
            self.conn.execute(
                "DELETE FROM llm_calls WHERE rowid NOT IN "
                "(SELECT rowid FROM llm_calls ORDER BY rowid DESC LIMIT ?)",
                (keep,),
            )

    def count_llm_calls_today(self) -> int:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        row = self.conn.execute(
            "SELECT COUNT(*) FROM llm_calls WHERE ts >= ?", (today,)
        ).fetchone()
        return row[0] if row else 0

    def load_llm_calls(self, limit: int = 200) -> list[dict]:
        rows = self.conn.execute(
            "SELECT ts, model, task, ok FROM llm_calls ORDER BY rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [{"ts": r[0], "model": r[1], "task": r[2], "ok": bool(r[3])} for r in rows]

    # ── regime snapshots (Raven drift detection, one row/symbol/day) ──
    def add_regime_snapshot(self, ts: str, symbol: str, regime: str, keep: int = 1440) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO regime_snapshots(ts, symbol, regime) VALUES(?, ?, ?)",
                (ts, symbol, regime),
            )
            self.conn.execute(
                "DELETE FROM regime_snapshots WHERE rowid NOT IN "
                "(SELECT rowid FROM regime_snapshots ORDER BY rowid DESC LIMIT ?)",
                (keep,),
            )

    def load_regime_snapshots(self, symbol: str | None = None, days: int = 30) -> list[dict]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
        if symbol:
            rows = self.conn.execute(
                "SELECT ts, symbol, regime FROM regime_snapshots "
                "WHERE symbol=? AND ts >= ? ORDER BY rowid", (symbol, cutoff)
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT ts, symbol, regime FROM regime_snapshots "
                "WHERE ts >= ? ORDER BY rowid", (cutoff,)
            ).fetchall()
        return [{"ts": r[0], "symbol": r[1], "regime": r[2]} for r in rows]

    # ── symbol/playbook exclusions (Raven proposals, approved) ──
    def _exclusion_ttl_days(self) -> int:
        try:
            return max(1, int(os.getenv("RAVEN_EXCLUSION_TTL_DAYS", "7")))
        except ValueError:
            return 7

    def _normalize_exclusion_record(self, item) -> dict | None:
        now = datetime.now(timezone.utc)
        default_expiry = (now + timedelta(days=self._exclusion_ttl_days())).strftime("%Y-%m-%d %H:%M:%S")
        if isinstance(item, dict):
            symbol, playbook = item.get("symbol"), item.get("playbook")
            if not symbol or not playbook:
                return None
            return {
                **item,
                "symbol": symbol,
                "playbook": playbook,
                "created_at": item.get("created_at") or now.strftime("%Y-%m-%d %H:%M:%S"),
                "expires_at": item.get("expires_at") or default_expiry,
            }
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            return {
                "symbol": item[0],
                "playbook": item[1],
                "created_at": now.strftime("%Y-%m-%d %H:%M:%S"),
                "expires_at": default_expiry,
                "source": "legacy_migration",
            }
        return None

    def load_symbol_exclusion_records(self, active_only: bool = True) -> list[dict]:
        raw = self.get_meta("symbol_exclusions", []) or []
        now = datetime.now(timezone.utc)
        records = []
        changed = False
        for item in raw:
            rec = self._normalize_exclusion_record(item)
            if not rec:
                changed = True
                continue
            expires_at = rec.get("expires_at")
            expired = False
            if expires_at:
                try:
                    expired = datetime.strptime(expires_at, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc) <= now
                except ValueError:
                    expired = False
            if expired:
                changed = True
                if not active_only:
                    records.append({**rec, "expired": True})
                continue
            records.append(rec)
            if not isinstance(item, dict):
                changed = True
        if changed and active_only:
            self.set_meta("symbol_exclusions", records)
        return records

    def load_symbol_exclusions(self) -> list[list[str]]:
        return [
            [rec["symbol"], rec["playbook"]]
            for rec in self.load_symbol_exclusion_records(active_only=True)
        ]

    def add_symbol_exclusion(self, symbol: str, playbook: str,
                             ttl_days: int | None = None, source: str | None = None,
                             proposal_id: int | None = None) -> None:
        records = self.load_symbol_exclusion_records(active_only=True)
        now = datetime.now(timezone.utc)
        ttl = ttl_days or self._exclusion_ttl_days()
        expires_at = (now + timedelta(days=ttl)).strftime("%Y-%m-%d %H:%M:%S")
        for rec in records:
            if rec["symbol"] == symbol and rec["playbook"] == playbook:
                rec["expires_at"] = expires_at
                rec["source"] = source or rec.get("source") or "raven"
                if proposal_id is not None:
                    rec["proposal_id"] = proposal_id
                self.set_meta("symbol_exclusions", records)
                return
        record = {
            "symbol": symbol,
            "playbook": playbook,
            "created_at": now.strftime("%Y-%m-%d %H:%M:%S"),
            "expires_at": expires_at,
            "source": source or "raven",
        }
        if proposal_id is not None:
            record["proposal_id"] = proposal_id
        records.append(record)
        self.set_meta("symbol_exclusions", records)

    def remove_symbol_exclusion(self, symbol: str, playbook: str) -> None:
        records = self.load_symbol_exclusion_records(active_only=True)
        filtered = [rec for rec in records
                    if not (rec["symbol"] == symbol and rec["playbook"] == playbook)]
        if len(filtered) != len(records):
            self.set_meta("symbol_exclusions", filtered)

    # ── Raven research proposals (queue for human approval) ──
    def load_raven_proposals(self) -> list[dict]:
        return self.get_meta("raven_proposals", []) or []

    def add_raven_proposal(self, proposal: dict, keep: int = 300) -> dict:
        proposals = self.load_raven_proposals()
        next_id = max((p.get("id", 0) for p in proposals), default=0) + 1
        proposal = {
            **proposal,
            "id": next_id,
            "status": proposal.get("status", "pending"),
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        }
        proposals.append(proposal)
        if len(proposals) > keep:
            proposals = proposals[-keep:]
        self.set_meta("raven_proposals", proposals)
        return proposal

    def update_raven_proposal(self, proposal_id: int, **fields) -> dict | None:
        proposals = self.load_raven_proposals()
        updated = None
        for p in proposals:
            if p.get("id") == proposal_id:
                p.update(fields)
                updated = p
                break
        if updated is not None:
            self.set_meta("raven_proposals", proposals)
        return updated

    # ── Live-trading critical alerts (SL placement failure, orphaned
    # positions, etc.) -- surfaced as a red banner in the UI ──
    def load_critical_alerts(self) -> list[dict]:
        return self.get_meta("critical_alerts", []) or []

    def add_critical_alert(self, message: str, keep: int = 100) -> dict:
        alerts = self.load_critical_alerts()
        alert = {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "message": message,
        }
        alerts.append(alert)
        if len(alerts) > keep:
            alerts = alerts[-keep:]
        self.set_meta("critical_alerts", alerts)
        return alert
