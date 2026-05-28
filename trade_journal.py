from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional

from trading_models import DryRunTicket, LearningNote, utc_now_iso


DEFAULT_DB_PATH = Path("data/options_team.sqlite3")


class TradeJournal:
    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def save_ticket(self, ticket: DryRunTicket) -> None:
        payload = ticket.model_dump_json()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO dry_run_tickets (ticket_id, symbol, strategy, status, payload_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticket_id) DO UPDATE SET
                    status = excluded.status,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    ticket.ticket_id,
                    ticket.symbol,
                    ticket.proposal.strategy,
                    ticket.status,
                    payload,
                    ticket.created_at,
                    utc_now_iso(),
                ),
            )

    def list_tickets(self, symbol: Optional[str] = None, status: Optional[str] = None) -> list[DryRunTicket]:
        clauses: list[str] = []
        params: list[str] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol.upper())
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT payload_json FROM dry_run_tickets {where} ORDER BY created_at DESC",
                params,
            ).fetchall()
        return [DryRunTicket.model_validate_json(row[0]) for row in rows]

    def save_learning_note(self, note: LearningNote) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO learning_notes (note_id, symbol, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (note.note_id, note.symbol, note.model_dump_json(), note.generated_at),
            )

    def list_learning_notes(self, symbol: Optional[str] = None) -> list[LearningNote]:
        if symbol:
            query = "SELECT payload_json FROM learning_notes WHERE symbol = ? ORDER BY created_at DESC"
            params = [symbol.upper()]
        else:
            query = "SELECT payload_json FROM learning_notes ORDER BY created_at DESC"
            params = []
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [LearningNote.model_validate(json.loads(row[0])) for row in rows]

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS dry_run_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS learning_notes (
                    note_id TEXT PRIMARY KEY,
                    symbol TEXT,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)


def create_agno_sqlite_db(db_path: Path | str = DEFAULT_DB_PATH):
    try:
        from agno.db.sqlite import SqliteDb
    except ImportError:
        return None
    return SqliteDb(
        db_file=str(db_path),
        session_table="agno_sessions",
        memory_table="agno_memories",
        metrics_table="agno_metrics",
    )
