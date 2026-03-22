import os
import sys
import json
import sqlite3

def check():
    print("--- System Health Check ---")
    
    # 1. Models
    models = [
        ('models/buffalo_l/w600k_r50.onnx', 150), 
        ('models/buffalo_l/genderage.onnx', 1.5),
        ('yolov8n.pt', 5)
    ]
    
    all_models_ok = True
    for path_str, min_mb in models:
        path = os.path.normpath(path_str)
        if os.path.exists(path):
            size = os.path.getsize(path) / (1024*1024)
            if size < min_mb:
                print(f"[ERROR] Model {path} is suspiciously small ({size:.1f}MB). Likely corrupt.")
                all_models_ok = False
            else:
                print(f"[OK] Model {path} exists and is valid ({size:.1f}MB).")
        else:
            print(f"[MISSING] Model {path} not found.")
            all_models_ok = False

    # 2. Database
    try:
        db_path = "database/visitors.db"
        if not os.path.exists("database"): os.makedirs("database")
        conn = sqlite3.connect(db_path)
        conn.close()
        print(f"[OK] Database connection verified.")
    except Exception as e:
        print(f"[ERROR] Database error: {e}")

    # 3. Directories
    dirs = ["logs", "logs/entries", "web/templates", "app"]
    for d in dirs:
        if os.path.exists(d):
            print(f"[OK] Directory {d} exists.")
        else:
            print(f"[MISSING] Directory {d} not found.")

    if all_models_ok:
        print("FINAL_READY")
    else:
        print("STILL_DOWNLOADING")

if __name__ == "__main__":
    check()
