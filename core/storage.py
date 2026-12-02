from __future__ import annotations

import json
import math
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from zoneinfo import ZoneInfo

BRUSSELS = ZoneInfo("Europe/Brussels")


class EMSStorage:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._uri = str(path) == ":memory:"
        self._dsn = f"file:ems-{uuid.uuid4().hex}?mode=memory&cache=shared" if self._uri else str(self.path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._keeper = sqlite3.connect(self._dsn, uri=self._uri) if self._uri else None
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self._dsn, timeout=10, uri=self._uri)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def close(self) -> None:
        if self._keeper is not None:
            self._keeper.close()
            self._keeper = None

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS measurements (
                    timestamp TEXT PRIMARY KEY,
                    day_type TEXT NOT NULL,
                    quarter INTEGER NOT NULL,
                    load_kw REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS profiles (
                    day_type TEXT NOT NULL,
                    quarter INTEGER NOT NULL,
                    load_kw REAL NOT NULL,
                    samples INTEGER NOT NULL,
                    PRIMARY KEY (day_type, quarter)
                );
                CREATE TABLE IF NOT EXISTS forecasts (
                    name TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    saved_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                CREATE TABLE IF NOT EXISTS da_epex_prices (
                    timestamp_epoch INTEGER PRIMARY KEY,
                    price_eur_mwh REAL NOT NULL,
                    saved_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                CREATE TABLE IF NOT EXISTS da_training_samples (
                    timestamp_epoch INTEGER PRIMARY KEY,
                    price_eur_mwh REAL NOT NULL,
                    features TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS grid_quarter_samples (
                    quarter_start_epoch INTEGER PRIMARY KEY,
                    month TEXT NOT NULL,
                    import_kw_sum REAL NOT NULL,
                    sample_count INTEGER NOT NULL,
                    completed INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL DEFAULT (datetime('now')),
                    action TEXT NOT NULL,
                    details TEXT NOT NULL
                );
                """
            )

    def update_profile(self, day_type: str, quarter: int, load_kw: float, alpha: float) -> None:
        with self._connect() as db:
            db.execute(
                """
                INSERT INTO profiles(day_type, quarter, load_kw, samples)
                VALUES (?, ?, ?, 1)
                ON CONFLICT(day_type, quarter) DO UPDATE SET
                    load_kw = profiles.load_kw + ? * (excluded.load_kw - profiles.load_kw),
                    samples = profiles.samples + 1
                """,
                (day_type, quarter, load_kw, alpha),
            )

    def get_profile(self, day_type: str) -> dict[int, float]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT quarter, load_kw FROM profiles WHERE day_type = ?",
                (day_type,),
            ).fetchall()
        return {int(row["quarter"]): float(row["load_kw"]) for row in rows}

    def record_measurement(self, timestamp: str, day_type: str, quarter: int, load_kw: float) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO measurements(timestamp, day_type, quarter, load_kw) VALUES (?, ?, ?, ?)",
                (timestamp, day_type, quarter, load_kw),
            )

    def get_load_measurements(
        self,
        start: datetime,
        end: datetime,
    ) -> list[tuple[datetime, float]]:
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("Measurement range must include time zones")
        with self._connect() as db:
            rows = db.execute(
                "SELECT timestamp, load_kw FROM measurements",
            ).fetchall()
        start_utc = start.astimezone(timezone.utc)
        end_utc = end.astimezone(timezone.utc)
        result: list[tuple[datetime, float]] = []
        for row in rows:
            stamp = datetime.fromisoformat(row["timestamp"])
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=BRUSSELS)
            stamp_utc = stamp.astimezone(timezone.utc)
            if start_utc <= stamp_utc < end_utc:
                result.append((stamp, float(row["load_kw"])))
        return result

    def save_forecast(self, name: str, data: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO forecasts(name, payload, saved_at) VALUES (?, ?, datetime('now'))",
                (name, json.dumps(data)),
            )

    def load_forecast(self, name: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT payload FROM forecasts WHERE name = ?", (name,)).fetchone()
        return json.loads(row["payload"]) if row else None

    def load_recent_forecast(self, name: str, max_age_seconds: int) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT payload, saved_at FROM forecasts WHERE name = ?",
                (name,),
            ).fetchone()
        if row is None:
            return None
        saved_at = datetime.fromisoformat(row["saved_at"]).replace(tzinfo=timezone.utc)
        age_seconds = (datetime.now(timezone.utc) - saved_at).total_seconds()
        if age_seconds < 0 or age_seconds > max_age_seconds:
            return None
        return json.loads(row["payload"])

    def store_da_epex_prices(self, prices: dict[int, float]) -> None:
        with self._connect() as db:
            db.executemany(
                """
                INSERT INTO da_epex_prices(timestamp_epoch, price_eur_mwh)
                VALUES (?, ?)
                ON CONFLICT(timestamp_epoch) DO UPDATE SET
                    price_eur_mwh = excluded.price_eur_mwh,
                    saved_at = datetime('now')
                """,
                prices.items(),
            )

    def get_da_epex_prices(self, start_epoch: int, end_epoch: int) -> dict[int, float]:
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT timestamp_epoch, price_eur_mwh
                FROM da_epex_prices
                WHERE timestamp_epoch >= ? AND timestamp_epoch < ?
                """,
                (start_epoch, end_epoch),
            ).fetchall()
        return {int(row["timestamp_epoch"]): float(row["price_eur_mwh"]) for row in rows}

    def store_da_training_samples(
        self,
        samples: list[tuple[int, float, dict[str, float]]],
    ) -> None:
        with self._connect() as db:
            db.executemany(
                """
                INSERT INTO da_training_samples(timestamp_epoch, price_eur_mwh, features)
                VALUES (?, ?, ?)
                ON CONFLICT(timestamp_epoch) DO UPDATE SET
                    price_eur_mwh = excluded.price_eur_mwh,
                    features = excluded.features
                """,
                (
                    (epoch, price, json.dumps(features))
                    for epoch, price, features in samples
                ),
            )

    def get_da_training_samples(
        self,
        start_epoch: int,
        end_epoch: int,
    ) -> list[tuple[int, float, dict[str, float]]]:
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT timestamp_epoch, price_eur_mwh, features
                FROM da_training_samples
                WHERE timestamp_epoch >= ? AND timestamp_epoch < ?
                ORDER BY timestamp_epoch
                """,
                (start_epoch, end_epoch),
            ).fetchall()
        return [
            (
                int(row["timestamp_epoch"]),
                float(row["price_eur_mwh"]),
                {key: float(value) for key, value in json.loads(row["features"]).items()},
            )
            for row in rows
        ]

    def record_grid_sample(self, timestamp: datetime, grid_kw: float) -> None:
        if timestamp.tzinfo is None:
            raise ValueError("Grid sample timestamp must include a timezone")
        if not math.isfinite(grid_kw):
            raise ValueError("Grid sample must be a finite value")
        local_time = timestamp.astimezone(BRUSSELS)
        quarter_start = local_time.replace(
            minute=(local_time.minute // 15) * 15,
            second=0,
            microsecond=0,
        )
        quarter_epoch = int(quarter_start.astimezone(timezone.utc).timestamp())
        import_kw = max(0.0, grid_kw)
        with self._connect() as db:
            db.execute(
                """
                UPDATE grid_quarter_samples SET completed = 1
                WHERE quarter_start_epoch < ? AND completed = 0
                """,
                (quarter_epoch,),
            )
            db.execute(
                """
                INSERT INTO grid_quarter_samples(
                    quarter_start_epoch, month, import_kw_sum, sample_count
                ) VALUES (?, ?, ?, 1)
                ON CONFLICT(quarter_start_epoch) DO UPDATE SET
                    import_kw_sum = import_kw_sum + excluded.import_kw_sum,
                    sample_count = sample_count + 1
                """,
                (quarter_epoch, quarter_start.strftime("%Y-%m"), import_kw),
            )

    def get_monthly_peak(self, month: str) -> float:
        with self._connect() as db:
            row = db.execute(
                """
                SELECT MAX(import_kw_sum / sample_count) AS peak_kw
                FROM grid_quarter_samples
                WHERE month = ? AND completed = 1 AND sample_count >= 12
                """,
                (month,),
            ).fetchone()
        peak_kw = row["peak_kw"] if row else None
        return float(peak_kw) if peak_kw is not None else 0.0

    def audit(self, action: str, details: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO audit_log(action, details) VALUES (?, ?)",
                (action, json.dumps(details)),
            )
