from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import os
import sqlite3
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tradingagents.live.shadow import DriftRecord, ShadowOrderProposal


class ShadowStore:
    """Persist shadow order proposals and drift measurements."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        directory = os.path.dirname(db_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._initialize()

    def _initialize(self) -> None:
        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS shadow_orders (
                    generated_at TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity_hint REAL NOT NULL,
                    target_weight REAL NOT NULL,
                    entry_timing TEXT NOT NULL,
                    expected_price REAL NOT NULL,
                    signal_metadata_json TEXT,
                    recorded_at_utc TEXT NOT NULL,
                    PRIMARY KEY (generated_at, ticker, side)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS drift_records (
                    generated_at TEXT,
                    measured_at TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL,
                    expected_price REAL NOT NULL,
                    observed_price REAL NOT NULL,
                    raw_drift_bps REAL NOT NULL,
                    adverse_drift_bps REAL NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    PRIMARY KEY (measured_at, ticker, side)
                )
                """
            )
            drift_columns = {
                str(row[1])
                for row in connection.execute("PRAGMA table_info(drift_records)").fetchall()
            }
            if "generated_at" not in drift_columns:
                connection.execute("ALTER TABLE drift_records ADD COLUMN generated_at TEXT")
            connection.execute(
                """
                UPDATE drift_records
                SET generated_at = (
                    SELECT shadow_orders.generated_at
                    FROM shadow_orders
                    WHERE shadow_orders.ticker = drift_records.ticker
                      AND shadow_orders.side = drift_records.side
                      AND ABS(shadow_orders.expected_price - drift_records.expected_price) < 1e-9
                    ORDER BY shadow_orders.generated_at DESC
                    LIMIT 1
                )
                WHERE generated_at IS NULL OR generated_at = ''
                """
            )
            connection.commit()

    def load_proposals_for_generated_at(self, generated_at: str) -> list[dict]:
        with closing(sqlite3.connect(self.db_path)) as connection:
            rows = connection.execute(
                """
                SELECT generated_at, ticker, side, quantity_hint, target_weight, entry_timing, expected_price
                FROM shadow_orders
                WHERE generated_at = ?
                ORDER BY ticker
                """,
                (generated_at,),
            ).fetchall()
        return [
            {
                "generated_at": row[0],
                "ticker": row[1],
                "side": row[2],
                "quantity_hint": row[3],
                "target_weight": row[4],
                "entry_timing": row[5],
                "expected_price": row[6],
            }
            for row in rows
        ]

    def load_latest_generated_at(self) -> str | None:
        with closing(sqlite3.connect(self.db_path)) as connection:
            row = connection.execute(
                """
                SELECT generated_at
                FROM shadow_orders
                ORDER BY generated_at DESC
                LIMIT 1
                """
            ).fetchone()
        return None if row is None else row[0]

    def write_proposals(self, proposals: list["ShadowOrderProposal"]) -> None:
        recorded_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with closing(sqlite3.connect(self.db_path)) as connection:
            for proposal in proposals:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO shadow_orders (
                        generated_at, ticker, side, quantity_hint, target_weight,
                        entry_timing, expected_price, signal_metadata_json, recorded_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        proposal.generated_at,
                        proposal.ticker,
                        proposal.side.value,
                        proposal.quantity_hint,
                        proposal.target_weight,
                        proposal.entry_timing.value,
                        proposal.expected_price,
                        __import__("json").dumps(proposal.signal_metadata, sort_keys=True),
                        recorded_at,
                    ),
                )
            connection.commit()

    def write_drifts(self, drifts: list["DriftRecord"]) -> None:
        recorded_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with closing(sqlite3.connect(self.db_path)) as connection:
            for drift in drifts:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO drift_records (
                        generated_at, measured_at, ticker, side, expected_price, observed_price,
                        raw_drift_bps, adverse_drift_bps, recorded_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        drift.generated_at,
                        drift.measured_at,
                        drift.ticker,
                        drift.side.value,
                        drift.expected_price,
                        drift.observed_price,
                        drift.raw_drift_bps,
                        drift.adverse_drift_bps,
                        recorded_at,
                    ),
                )
            connection.commit()

    def load_proposals(self) -> list[dict]:
        with closing(sqlite3.connect(self.db_path)) as connection:
            rows = connection.execute(
                """
                SELECT generated_at, ticker, side, quantity_hint, target_weight, entry_timing, expected_price
                FROM shadow_orders
                ORDER BY generated_at, ticker
                """
            ).fetchall()
        return [
            {
                "generated_at": row[0],
                "ticker": row[1],
                "side": row[2],
                "quantity_hint": row[3],
                "target_weight": row[4],
                "entry_timing": row[5],
                "expected_price": row[6],
            }
            for row in rows
        ]

    def load_drifts(
        self,
        *,
        measured_at_from: str | None = None,
        measured_at_to: str | None = None,
    ) -> list[dict]:
        query = """
                SELECT generated_at, measured_at, ticker, side, expected_price, observed_price, raw_drift_bps, adverse_drift_bps
                FROM drift_records
                """
        clauses = []
        params: list[str] = []
        if measured_at_from:
            clauses.append("measured_at >= ?")
            params.append(measured_at_from)
        if measured_at_to:
            clauses.append("measured_at <= ?")
            params.append(measured_at_to)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY measured_at, ticker"

        with closing(sqlite3.connect(self.db_path)) as connection:
            rows = connection.execute(query, tuple(params)).fetchall()
        return [
            {
                "generated_at": row[0],
                "measured_at": row[1],
                "ticker": row[2],
                "side": row[3],
                "expected_price": row[4],
                "observed_price": row[5],
                "raw_drift_bps": row[6],
                "adverse_drift_bps": row[7],
            }
            for row in rows
        ]
