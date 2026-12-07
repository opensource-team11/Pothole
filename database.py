"""SQLite 저장소: 업로드된 신고(이미지, 위치, 분류 결과)를 보관한다."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime

DB_PATH = "potholes.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    filename    TEXT    NOT NULL,
    latitude    REAL,
    longitude   REAL,
    gps_source  TEXT,              -- browser / exif / manual / api
    is_pothole  INTEGER NOT NULL,  -- 1: 포트홀, 0: 정상
    confidence  REAL    NOT NULL,  -- 0~1
    method      TEXT    NOT NULL,  -- svm / heuristic
    status      TEXT    NOT NULL DEFAULT '접수',  -- 접수 / 처리중 / 완료
    memo        TEXT,
    created_at  TEXT    NOT NULL
);
"""


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with connect() as c:
        c.executescript(SCHEMA)


def add_report(filename, lat, lng, gps_source, is_pothole, confidence, method, memo=""):
    with connect() as c:
        cur = c.execute(
            "INSERT INTO reports (filename, latitude, longitude, gps_source, is_pothole,"
            " confidence, method, memo, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (filename, lat, lng, gps_source, int(is_pothole), float(confidence),
             method, memo, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        return cur.lastrowid


def list_reports(only_potholes=False):
    q = "SELECT * FROM reports"
    if only_potholes:
        q += " WHERE is_pothole = 1"
    q += " ORDER BY id DESC"
    with connect() as c:
        return [dict(r) for r in c.execute(q).fetchall()]


def get_report(rid):
    with connect() as c:
        r = c.execute("SELECT * FROM reports WHERE id = ?", (rid,)).fetchone()
        return dict(r) if r else None


def update_status(rid, status):
    with connect() as c:
        return c.execute("UPDATE reports SET status = ? WHERE id = ?", (status, rid)).rowcount


def delete_report(rid):
    with connect() as c:
        return c.execute("DELETE FROM reports WHERE id = ?", (rid,)).rowcount
