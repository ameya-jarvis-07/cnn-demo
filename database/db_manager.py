"""SQLite storage for identities, embeddings, non-image event history, and model metadata."""

import json
import sqlite3
from datetime import datetime, timezone

import numpy as np

from config import DATABASE_PATH


class Database:
    def __init__(self, path=DATABASE_PATH):
        self.path = str(path)
        self.initialize()

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self):
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS identities (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS embeddings (
                    id INTEGER PRIMARY KEY,
                    identity_id INTEGER NOT NULL REFERENCES identities(id) ON DELETE CASCADE,
                    vector BLOB NOT NULL,
                    dimension INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS detection_history (
                    id INTEGER PRIMARY KEY,
                    detected_at TEXT NOT NULL,
                    identity_name TEXT NOT NULL,
                    similarity REAL,
                    age_estimate REAL,
                    expression TEXT,
                    expression_confidence REAL
                );
                CREATE TABLE IF NOT EXISTS model_metadata (
                    model_name TEXT PRIMARY KEY,
                    metadata TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
            """)

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    def register_embedding(self, name, vector):
        name = " ".join(name.strip().split())
        if not name or len(name) > 100:
            raise ValueError("Enter a name between 1 and 100 characters.")
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError("The face embedding is invalid.")
        with self.connect() as db:
            row = db.execute("SELECT id FROM identities WHERE name = ?", (name,)).fetchone()
            if row:
                identity_id = row["id"]
            else:
                cursor = db.execute(
                    "INSERT INTO identities(name, created_at) VALUES (?, ?)", (name, self._now())
                )
                identity_id = cursor.lastrowid
            db.execute(
                "INSERT INTO embeddings(identity_id, vector, dimension, created_at) VALUES (?, ?, ?, ?)",
                (identity_id, vector.tobytes(), vector.size, self._now()),
            )

    def list_embeddings(self):
        with self.connect() as db:
            rows = db.execute("""
                SELECT i.name, e.vector, e.dimension FROM identities i
                JOIN embeddings e ON e.identity_id = i.id ORDER BY i.name
            """).fetchall()
        grouped = {}
        for row in rows:
            vector = np.frombuffer(row["vector"], dtype=np.float32, count=row["dimension"]).copy()
            grouped.setdefault(row["name"], []).append(vector)
        return list(grouped.items())

    def identities(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute("""
                SELECT i.id, i.name, i.created_at, COUNT(e.id) AS samples
                FROM identities i LEFT JOIN embeddings e ON e.identity_id = i.id
                GROUP BY i.id ORDER BY i.name
            """)]

    def delete_identity(self, identity_id):
        with self.connect() as db:
            db.execute("DELETE FROM identities WHERE id = ?", (identity_id,))

    def record_detection(self, identity, similarity, age, expression, expression_confidence):
        with self.connect() as db:
            db.execute("""
                INSERT INTO detection_history
                (detected_at, identity_name, similarity, age_estimate, expression, expression_confidence)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (self._now(), identity, similarity, age, expression, expression_confidence))

    def detection_history(self, limit=5000):
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM detection_history ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [dict(row) for row in rows]

    def detection_count(self):
        with self.connect() as db:
            return db.execute("SELECT COUNT(*) FROM detection_history").fetchone()[0]

    def set_model_metadata(self, model_name, metadata):
        with self.connect() as db:
            db.execute("""
                INSERT INTO model_metadata(model_name, metadata, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(model_name) DO UPDATE SET metadata=excluded.metadata, updated_at=excluded.updated_at
            """, (model_name, json.dumps(metadata), self._now()))

    def model_metadata(self, model_name=None):
        with self.connect() as db:
            if model_name is None:
                rows = db.execute("SELECT model_name, metadata, updated_at FROM model_metadata").fetchall()
            else:
                rows = db.execute(
                    "SELECT model_name, metadata, updated_at FROM model_metadata WHERE model_name = ?",
                    (model_name,),
                ).fetchall()
        return {
            row["model_name"]: {
                **json.loads(row["metadata"]),
                "updated_at": row["updated_at"],
            }
            for row in rows
        }
