"""
SQLite database layer for Smart Face Recognition Attendance System.
Universal design for any organization, team, school, gym, or event.
Stores people profiles, face sample images (BLOBs), trained model metadata,
and attendance records with date and time.
"""

from __future__ import annotations

import calendar
import os
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from typing import Any, Generator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "attendance.db")
MODEL_PATH = os.path.join(DATA_DIR, "lbph_model.yml")


def ensure_data_dir() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)


@contextmanager
def get_db() -> Generator[sqlite3.Connection, None, None]:
    ensure_data_dir()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _migrate_legacy_students_schema(conn: sqlite3.Connection) -> None:
    """Automatically migrate legacy `students` schema to universal `people` schema."""
    if not _table_exists(conn, "students") or _table_exists(conn, "people"):
        return

    conn.execute("PRAGMA foreign_keys = OFF;")
    conn.executescript(
        """
        CREATE TABLE people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            member_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            group_name TEXT NOT NULL DEFAULT 'General',
            email TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );

        INSERT INTO people (id, member_id, name, group_name, email, created_at)
        SELECT id, roll_no, name, department, email, created_at FROM students;

        CREATE TABLE face_samples_new (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL,
            image_blob BLOB NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (person_id) REFERENCES people(id) ON DELETE CASCADE
        );

        INSERT INTO face_samples_new (id, person_id, image_blob, created_at)
        SELECT id, student_id, image_blob, created_at FROM face_samples;

        DROP TABLE face_samples;
        ALTER TABLE face_samples_new RENAME TO face_samples;

        CREATE TABLE face_models_new (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            model_blob BLOB,
            sample_count INTEGER NOT NULL DEFAULT 0,
            people_count INTEGER NOT NULL DEFAULT 0,
            trained_at TEXT NOT NULL
        );

        INSERT INTO face_models_new (id, model_blob, sample_count, people_count, trained_at)
        SELECT id, model_blob, sample_count, student_count, trained_at FROM face_models;

        DROP TABLE face_models;
        ALTER TABLE face_models_new RENAME TO face_models;

        CREATE TABLE attendance_new (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            confidence REAL,
            status TEXT NOT NULL DEFAULT 'Present',
            UNIQUE(person_id, date),
            FOREIGN KEY (person_id) REFERENCES people(id) ON DELETE CASCADE
        );

        INSERT INTO attendance_new (id, person_id, date, time, confidence, status)
        SELECT id, student_id, date, time, confidence, status FROM attendance;

        DROP TABLE attendance;
        ALTER TABLE attendance_new RENAME TO attendance;

        DROP TABLE students;
        """
    )
    conn.execute("PRAGMA foreign_keys = ON;")


def init_db() -> None:
    """Create database tables if they do not exist, migrating legacy schema if present."""
    with get_db() as conn:
        _migrate_legacy_students_schema(conn)
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS people (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                member_id TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                group_name TEXT NOT NULL DEFAULT 'General',
                email TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS face_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                image_blob BLOB NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (person_id) REFERENCES people(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS face_models (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                model_blob BLOB,
                sample_count INTEGER NOT NULL DEFAULT 0,
                people_count INTEGER NOT NULL DEFAULT 0,
                trained_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                confidence REAL,
                status TEXT NOT NULL DEFAULT 'Present',
                UNIQUE(person_id, date),
                FOREIGN KEY (person_id) REFERENCES people(id) ON DELETE CASCADE
            );
            """
        )


# ---------------------------------------------------------------------------
# People CRUD
# ---------------------------------------------------------------------------

def create_person(member_id: str, name: str, group_name: str = "General", email: str = "") -> int:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_db() as conn:
        cursor = conn.execute(
            """
            INSERT INTO people (member_id, name, group_name, email, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (member_id.strip(), name.strip(), group_name.strip() or "General", email.strip(), now),
        )
        return int(cursor.lastrowid)


def get_person(person_id: int) -> dict[str, Any] | None:
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT p.*, COUNT(f.id) AS sample_count
            FROM people p
            LEFT JOIN face_samples f ON f.person_id = p.id
            WHERE p.id = ?
            GROUP BY p.id
            """,
            (person_id,),
        ).fetchone()
        return dict(row) if row else None


def get_person_by_member_id(member_id: str) -> dict[str, Any] | None:
    with get_db() as conn:
        row = conn.execute("SELECT * FROM people WHERE member_id = ?", (member_id.strip(),)).fetchone()
        return dict(row) if row else None


def list_people() -> list[dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT p.*,
                   COUNT(DISTINCT f.id) AS sample_count,
                   (SELECT COUNT(*) FROM attendance a WHERE a.person_id = p.id) AS total_attendance
            FROM people p
            LEFT JOIN face_samples f ON f.person_id = p.id
            GROUP BY p.id
            ORDER BY p.created_at DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def delete_person(person_id: int) -> bool:
    with get_db() as conn:
        cursor = conn.execute("DELETE FROM people WHERE id = ?", (person_id,))
        return cursor.rowcount > 0


def list_groups() -> list[str]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT DISTINCT group_name FROM people ORDER BY group_name ASC"
        ).fetchall()
        return [r["group_name"] for r in rows]


# ---------------------------------------------------------------------------
# Face samples & trained model storage
# ---------------------------------------------------------------------------

def add_face_sample(person_id: int, image_blob: bytes) -> int:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_db() as conn:
        cursor = conn.execute(
            "INSERT INTO face_samples (person_id, image_blob, created_at) VALUES (?, ?, ?)",
            (person_id, sqlite3.Binary(image_blob), now),
        )
        return int(cursor.lastrowid)


def get_all_face_samples() -> list[dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, person_id, image_blob, created_at FROM face_samples ORDER BY id ASC"
        ).fetchall()
        return [dict(r) for r in rows]


def get_sample_count() -> int:
    with get_db() as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM face_samples").fetchone()
        return int(row["cnt"])


def save_trained_model(model_blob: bytes, sample_count: int, people_count: int) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO face_models (id, model_blob, sample_count, people_count, trained_at)
            VALUES (1, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                model_blob = excluded.model_blob,
                sample_count = excluded.sample_count,
                people_count = excluded.people_count,
                trained_at = excluded.trained_at
            """,
            (sqlite3.Binary(model_blob), sample_count, people_count, now),
        )


def clear_trained_model() -> None:
    with get_db() as conn:
        conn.execute("DELETE FROM face_models WHERE id = 1")


def get_model_metadata() -> dict[str, Any] | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, sample_count, people_count, trained_at FROM face_models WHERE id = 1"
        ).fetchone()
        return dict(row) if row else None


def get_model_blob() -> bytes | None:
    with get_db() as conn:
        row = conn.execute("SELECT model_blob FROM face_models WHERE id = 1").fetchone()
        return bytes(row["model_blob"]) if row and row["model_blob"] else None


# ---------------------------------------------------------------------------
# Attendance marking & queries
# ---------------------------------------------------------------------------

def mark_attendance(person_id: int, confidence: float | None = None, status: str = "Present") -> dict[str, Any]:
    """
    Mark attendance for a person on the current date with current time.
    Returns dict with already_marked=True if already marked today.
    """
    now = datetime.now()
    today_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    with get_db() as conn:
        existing = conn.execute(
            "SELECT * FROM attendance WHERE person_id = ? AND date = ?",
            (person_id, today_str),
        ).fetchone()
        if existing:
            return {
                "already_marked": True,
                "date": existing["date"],
                "time": existing["time"],
                "status": existing["status"],
            }

        conn.execute(
            """
            INSERT INTO attendance (person_id, date, time, confidence, status)
            VALUES (?, ?, ?, ?, ?)
            """,
            (person_id, today_str, time_str, confidence, status),
        )
        return {
            "already_marked": False,
            "date": today_str,
            "time": time_str,
            "status": status,
        }


def get_today_attendance() -> list[dict[str, Any]]:
    today_str = date.today().strftime("%Y-%m-%d")
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT a.id, a.date, a.time, a.confidence, a.status,
                   p.id AS person_id, p.member_id, p.name, p.group_name
            FROM attendance a
            JOIN people p ON p.id = a.person_id
            WHERE a.date = ?
            ORDER BY a.time DESC
            """,
            (today_str,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_dashboard_stats() -> dict[str, Any]:
    today_str = date.today().strftime("%Y-%m-%d")
    with get_db() as conn:
        total_people = int(conn.execute("SELECT COUNT(*) FROM people").fetchone()[0])
        present_today = int(
            conn.execute("SELECT COUNT(*) FROM attendance WHERE date = ?", (today_str,)).fetchone()[0]
        )
        total_samples = int(conn.execute("SELECT COUNT(*) FROM face_samples").fetchone()[0])
        total_records = int(conn.execute("SELECT COUNT(*) FROM attendance").fetchone()[0])

        recent_rows = conn.execute(
            """
            SELECT a.date, a.time, a.confidence, a.status,
                   p.member_id, p.name, p.group_name
            FROM attendance a
            JOIN people p ON p.id = a.person_id
            ORDER BY a.date DESC, a.time DESC
            LIMIT 8
            """
        ).fetchall()

    return {
        "total_people": total_people,
        "present_today": present_today,
        "absent_today": max(0, total_people - present_today),
        "attendance_rate_today": round((present_today / total_people) * 100, 1) if total_people else 0.0,
        "total_samples": total_samples,
        "total_records": total_records,
        "recent_attendance": [dict(r) for r in recent_rows],
        "model": get_model_metadata(),
        "today": today_str,
    }


def get_monthly_report(year: int, month: int, group_name: str = "") -> dict[str, Any]:
    """Build a monthly attendance summary and day-by-day matrix."""
    days_in_month = calendar.monthrange(year, month)[1]
    month_prefix = f"{year:04d}-{month:02d}"
    start_date = f"{month_prefix}-01"
    end_date = f"{month_prefix}-{days_in_month:02d}"

    with get_db() as conn:
        if group_name:
            people = conn.execute(
                "SELECT id, member_id, name, group_name, email FROM people WHERE group_name = ? ORDER BY member_id ASC",
                (group_name,),
            ).fetchall()
        else:
            people = conn.execute(
                "SELECT id, member_id, name, group_name, email FROM people ORDER BY member_id ASC"
            ).fetchall()

        records = conn.execute(
            """
            SELECT a.person_id, a.date, a.time, a.confidence, a.status
            FROM attendance a
            WHERE a.date BETWEEN ? AND ?
            ORDER BY a.date ASC, a.time ASC
            """,
            (start_date, end_date),
        ).fetchall()

    active_dates = sorted({r["date"] for r in records})
    active_days = len(active_dates)

    attendance_map: dict[int, dict[int, dict[str, Any]]] = {}
    for r in records:
        pid = int(r["person_id"])
        day_num = int(r["date"].split("-")[2])
        attendance_map.setdefault(pid, {})[day_num] = dict(r)

    report_rows: list[dict[str, Any]] = []
    total_present_sum = 0
    for p in people:
        pid = int(p["id"])
        person_days = attendance_map.get(pid, {})
        present_days = len(person_days)
        total_present_sum += present_days
        absent_days = max(0, active_days - present_days)
        percentage = round((present_days / active_days) * 100, 1) if active_days > 0 else 0.0

        day_grid = {
            d: ("P" if d in person_days else ("A" if f"{month_prefix}-{d:02d}" in active_dates else "-"))
            for d in range(1, days_in_month + 1)
        }

        report_rows.append(
            {
                "id": pid,
                "member_id": p["member_id"],
                "name": p["name"],
                "group_name": p["group_name"],
                "email": p["email"],
                "present_days": present_days,
                "absent_days": absent_days,
                "percentage": percentage,
                "days": day_grid,
                "times": {d: person_days[d]["time"] for d in person_days},
            }
        )

    total_people = len(people)
    avg_attendance = (
        round((total_present_sum / (total_people * active_days)) * 100, 1)
        if total_people > 0 and active_days > 0
        else 0.0
    )

    return {
        "year": year,
        "month": month,
        "month_name": calendar.month_name[month],
        "days_in_month": days_in_month,
        "active_dates": active_dates,
        "active_days": active_days,
        "group_name": group_name,
        "total_people": total_people,
        "total_present_records": len(records),
        "avg_attendance": avg_attendance,
        "rows": report_rows,
        "detailed_records": [
            {
                "date": r["date"],
                "time": r["time"],
                "status": r["status"],
                "confidence": r["confidence"],
                "person_id": int(r["person_id"]),
            }
            for r in records
        ],
    }
