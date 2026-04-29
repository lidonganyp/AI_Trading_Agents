from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
import sqlite3
from typing import Any

from tradingagents.portfolio import AccountState, Position


class SnapshotStore:
    """Persist daily account snapshots and holdings in SQLite."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._initialize()

    def _initialize(self) -> None:
        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS account_snapshots (
                    snapshot_date TEXT PRIMARY KEY,
                    cash REAL NOT NULL,
                    market_value REAL NOT NULL,
                    nav REAL NOT NULL,
                    realized_pnl REAL NOT NULL,
                    unrealized_pnl REAL NOT NULL,
                    fees_paid REAL NOT NULL,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS position_snapshots (
                    snapshot_date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    average_cost REAL NOT NULL,
                    last_price REAL,
                    holding_days INTEGER NOT NULL,
                    metadata_json TEXT,
                    PRIMARY KEY (snapshot_date, ticker)
                )
                """
            )
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(position_snapshots)").fetchall()
            }
            if "metadata_json" not in columns:
                connection.execute(
                    "ALTER TABLE position_snapshots ADD COLUMN metadata_json TEXT"
                )
            connection.commit()

    def write_account_snapshot(self, snapshot_date: str, account: AccountState) -> None:
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO account_snapshots (
                    snapshot_date, cash, market_value, nav, realized_pnl,
                    unrealized_pnl, fees_paid, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot_date,
                    account.cash,
                    account.market_value,
                    account.nav,
                    account.realized_pnl,
                    account.unrealized_pnl,
                    account.fees_paid,
                    created_at,
                ),
            )
            connection.execute(
                "DELETE FROM position_snapshots WHERE snapshot_date = ?",
                (snapshot_date,),
            )
            for position in account.positions.values():
                connection.execute(
                    """
                    INSERT INTO position_snapshots (
                        snapshot_date, ticker, quantity, average_cost, last_price, holding_days, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        snapshot_date,
                        position.ticker,
                        position.quantity,
                        position.average_cost,
                        position.last_price,
                        position.holding_days,
                        json.dumps(dict(position.metadata or {}), sort_keys=True),
                    ),
                )
            connection.commit()

    def delete_account_snapshot(self, snapshot_date: str) -> None:
        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute(
                "DELETE FROM position_snapshots WHERE snapshot_date = ?",
                (snapshot_date,),
            )
            connection.execute(
                "DELETE FROM account_snapshots WHERE snapshot_date = ?",
                (snapshot_date,),
            )
            connection.commit()

    def load_equity_curve(self) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self.db_path)) as connection:
            cursor = connection.execute(
                """
                SELECT snapshot_date, cash, market_value, nav, realized_pnl, unrealized_pnl, fees_paid
                FROM account_snapshots
                ORDER BY snapshot_date
                """
            )
            rows = cursor.fetchall()

        return [
            {
                "snapshot_date": row[0],
                "cash": row[1],
                "market_value": row[2],
                "nav": row[3],
                "realized_pnl": row[4],
                "unrealized_pnl": row[5],
                "fees_paid": row[6],
            }
            for row in rows
        ]

    def load_positions_for_date(self, snapshot_date: str) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self.db_path)) as connection:
            cursor = connection.execute(
                """
                SELECT ticker, quantity, average_cost, last_price, holding_days, metadata_json
                FROM position_snapshots
                WHERE snapshot_date = ?
                ORDER BY ticker
                """,
                (snapshot_date,),
            )
            rows = cursor.fetchall()

        return [
            {
                "ticker": row[0],
                "quantity": row[1],
                "average_cost": row[2],
                "last_price": row[3],
                "holding_days": row[4],
                "metadata": {} if row[5] in {None, ""} else json.loads(row[5]),
            }
            for row in rows
        ]

    def load_account_state(self, snapshot_date: str) -> AccountState | None:
        with closing(sqlite3.connect(self.db_path)) as connection:
            row = connection.execute(
                """
                SELECT snapshot_date, cash, realized_pnl, fees_paid
                FROM account_snapshots
                WHERE snapshot_date = ?
                LIMIT 1
                """,
                (snapshot_date,),
            ).fetchone()

        if row is None:
            return None

        snapshot_date, cash, realized_pnl, fees_paid = row
        positions = {}
        for position_data in self.load_positions_for_date(snapshot_date):
            position = Position(
                ticker=position_data["ticker"],
                quantity=float(position_data["quantity"]),
                average_cost=float(position_data["average_cost"]),
                last_price=None if position_data["last_price"] is None else float(position_data["last_price"]),
                holding_days=int(position_data["holding_days"]),
                metadata=dict(position_data.get("metadata", {}) or {}),
            )
            positions[position.ticker] = position

        return AccountState(
            cash=float(cash),
            positions=positions,
            realized_pnl=float(realized_pnl),
            fees_paid=float(fees_paid),
            last_updated=snapshot_date,
        )

    def load_latest_account_state(self, *, before_or_on: str | None = None) -> AccountState | None:
        with closing(sqlite3.connect(self.db_path)) as connection:
            if before_or_on is None:
                row = connection.execute(
                    """
                    SELECT snapshot_date
                    FROM account_snapshots
                    ORDER BY snapshot_date DESC
                    LIMIT 1
                    """
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    SELECT snapshot_date
                    FROM account_snapshots
                    WHERE snapshot_date <= ?
                    ORDER BY snapshot_date DESC
                    LIMIT 1
                    """,
                    (before_or_on,),
                ).fetchone()

        if row is None:
            return None
        return self.load_account_state(row[0])
