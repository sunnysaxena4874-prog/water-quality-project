from pathlib import Path
import cv2
import sqlite3
import os

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"

image_path = DATASET_DIR / "image1.jpg"

img = cv2.imread(str(image_path))

if img is None:
    print(f"Image not found: {image_path}")
else:
    print("Image loaded successfully!")

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'database', 'water_quality.db')

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            ph REAL,
            turbidity REAL,
            do REAL,
            tds REAL,
            cond REAL,
            temp REAL,
            category TEXT
        )
    ''')
    conn.commit()
    conn.close()

def insert_prediction(data):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO predictions (filename, ph, turbidity, do, tds, cond, temp, category)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (data['filename'], data['ph'], data['turbidity'], data['do'], data['tds'], data['cond'], data['temp'], data['category']))
    conn.commit()
    conn.close()

def get_all_predictions():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM predictions ORDER BY timestamp DESC')
    rows = cursor.fetchall()
    conn.close()
    return rows