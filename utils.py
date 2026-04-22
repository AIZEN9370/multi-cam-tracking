import numpy as np
import cv2
from scipy.spatial.distance import cosine
import sqlite3
import os

def calculate_cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two 1D vectors."""
    if vec1 is None or vec2 is None:
        return 0.0
    # Scipy's cosine computes distance. Similarity = 1 - distance
    if np.all(vec1 == 0) or np.all(vec2 == 0):
        return 0.0
    return 1.0 - cosine(vec1, vec2)

def crop_bbox(image, bbox):
    """Crop an image using a bounding box (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = map(int, bbox)
    h, w = image.shape[:2]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)
    
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]

def init_db(db_path="tracking_logs.db"):
    """Initialize a SQLite database for tracking logs."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tracking_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT,
            camera_id TEXT,
            timestamp REAL,
            x1 INTEGER,
            y1 INTEGER,
            x2 INTEGER,
            y2 INTEGER
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL,
            alert_type TEXT,
            person_id TEXT,
            camera_id TEXT,
            details TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_detection(db_path, person_id, camera_id, timestamp, bbox):
    """Log a detection into the database."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    x1, y1, x2, y2 = map(int, bbox)
    cursor.execute("""
        INSERT INTO tracking_log (person_id, camera_id, timestamp, x1, y1, x2, y2)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (str(person_id), str(camera_id), timestamp, x1, y1, x2, y2))
    conn.commit()
    conn.close()

def log_alert(db_path, timestamp, alert_type, person_id, camera_id, details):
    """Log an alert into the database."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO alerts (timestamp, alert_type, person_id, camera_id, details)
        VALUES (?, ?, ?, ?, ?)
    """, (timestamp, alert_type, str(person_id), str(camera_id), details))
    conn.commit()
    conn.close()
