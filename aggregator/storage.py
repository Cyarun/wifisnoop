"""
CSI data storage — SQLite for persistence, Redis for real-time
"""

import sqlite3
import json
import time
import logging
from pathlib import Path

from .config import DB_PATH

logger = logging.getLogger(__name__)


class CSIStorage:
    def __init__(self, db_path: str = DB_PATH):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript('''
            CREATE TABLE IF NOT EXISTS csi_frames (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                node_id INTEGER NOT NULL,
                rssi INTEGER,
                noise_floor INTEGER,
                channel INTEGER,
                num_subcarriers INTEGER,
                amplitude_json TEXT,
                phase_json TEXT
            );

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                event_type TEXT NOT NULL,
                confidence REAL,
                data_json TEXT
            );

            CREATE TABLE IF NOT EXISTS calibrations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                node_id INTEGER NOT NULL,
                baseline_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_frames_ts ON csi_frames(timestamp);
            CREATE INDEX IF NOT EXISTS idx_frames_node ON csi_frames(node_id);
            CREATE INDEX IF NOT EXISTS idx_events_ts ON events(timestamp);
        ''')
        self.conn.commit()

    def store_frame(self, timestamp: float, node_id: int, rssi: int,
                    noise_floor: int, channel: int, num_subcarriers: int,
                    amplitude: list, phase: list):
        self.conn.execute(
            'INSERT INTO csi_frames (timestamp, node_id, rssi, noise_floor, '
            'channel, num_subcarriers, amplitude_json, phase_json) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            (timestamp, node_id, rssi, noise_floor, channel,
             num_subcarriers, json.dumps(amplitude), json.dumps(phase))
        )

    def store_event(self, event_type: str, confidence: float,
                    data: dict | None = None):
        self.conn.execute(
            'INSERT INTO events (timestamp, event_type, confidence, data_json) '
            'VALUES (?, ?, ?, ?)',
            (time.time(), event_type, confidence,
             json.dumps(data) if data else None)
        )
        self.conn.commit()

    def get_recent_frames(self, node_id: int, seconds: float = 2.0):
        cutoff = time.time() - seconds
        cursor = self.conn.execute(
            'SELECT timestamp, amplitude_json, phase_json FROM csi_frames '
            'WHERE node_id = ? AND timestamp > ? ORDER BY timestamp',
            (node_id, cutoff)
        )
        return cursor.fetchall()

    def flush(self):
        self.conn.commit()

    def close(self):
        self.conn.commit()
        self.conn.close()
