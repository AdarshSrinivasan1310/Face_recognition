import os
import cv2
import json
import time
import datetime
import numpy as np
from ultralytics import YOLO
from app.database import get_session, Visitor, Event
from app.recognizer import FaceIntelligence
from app.visitor_manager import VisitorManager
import logging

# Setup basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler("logs/events.log"), logging.StreamHandler()])
logger = logging.getLogger("SystemLog")

class FaceTrackerApp:
    def __init__(self, config_path="config.json"):
        with open(config_path, "r") as f:
            self.config = json.load(f)
        
        # Init components
        self.intelligence = FaceIntelligence(
            arcface_path='models/buffalo_l/w600k_r50.onnx',
            ga_path='models/buffalo_l/genderage.onnx'
        )
        self.visitor_manager = VisitorManager(
            db_url=self.config['logging']['db_path'],
            config=self.config
        )
        
        # Load YOLOv8 model (standardn is 10x faster for CPU)
        self.model = YOLO(self.config['detection']['model_path'])
        
        # Track Management
        self.active_tracks = {} 
        self.frame_count = 0
        
        # Thresholds
        self.frame_skip = self.config['detection']['frame_skip']
        self.exit_timeout_frames = self.config['tracking']['exit_timeout_frames']

    def is_valid_face(self, box, frame_shape):
        """Ensures the track is likely a face based on aspect ratio and minimal size"""
        x1, y1, x2, y2 = box
        w = x2 - x1
        h = y2 - y1
        if w < 50 or h < 50: return False # Ignore tiny/far faces
        aspect = w / h
        if aspect < 0.6 or aspect > 1.4: return False # Likely person box, not face box
        return True

    def run(self):
        source = self.config['source']['video_path']
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            logger.error(f"Failed to open source: {source}")
            return

        logger.info(f"Starting Intel Pipeline: {source}")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            self.frame_count += 1
            
            if self.frame_count % (self.frame_skip + 1) != 0: continue

            # Detect/Track with high-speed settings
            results = self.model.track(frame, persist=True, tracker=self.config['tracking']['tracker_type'], imgsz=320, verbose=False)
            
            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().numpy()
                
                for box, track_id in zip(boxes, track_ids):
                    track_id = int(track_id)
                    
                    if not self.is_valid_face(box, frame.shape): 
                        continue # Skip body/legs detections
                    
                    x1, y1, x2, y2 = [int(v) for v in box]
                    face_crop = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)].copy()

                    if track_id not in self.active_tracks:
                        # NEW TRACK (IDENTIFY)
                        embedding, gender, age = self.intelligence.analyze(face_crop)
                        if embedding is None: continue
                            
                        session = get_session(self.visitor_manager.engine)
                        try:
                            v_id, sim = self.visitor_manager.identify_face(embedding, session)
                            if v_id:
                                logger.info(f"Subject Re-Identified: {v_id} (confidence: {sim:.4f})")
                                self.visitor_manager.update_visit(v_id, session)
                            else:
                                v_id = self.visitor_manager.register_new_visitor(embedding, gender, age, session)
                                logger.info(f"Subject Auto-Registered: ID #{v_id} ({gender}, ~{age}yrs)")
                            
                            # Log Entry with high-quality crop
                            self.visitor_manager.log_event(v_id, "ENTRY", face_crop)
                            self.active_tracks[track_id] = {
                                "visitor_id": v_id,
                                "last_seen_frame": self.frame_count,
                                "last_crop": face_crop
                            }
                        finally:
                            session.close()
                    else:
                        self.active_tracks[track_id]["last_seen_frame"] = self.frame_count
                        self.active_tracks[track_id]["last_crop"] = face_crop
                    
                    # Visualization (if possible)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (99, 102, 241), 2)
                    cv2.putText(frame, f"V#{self.active_tracks[track_id].get('visitor_id', '?')}", 
                                (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (99, 102, 241), 2)

            # Exit Logic
            expired_ids = [t_id for t_id, info in self.active_tracks.items() 
                           if (self.frame_count - info["last_seen_frame"]) > self.exit_timeout_frames]
            for t_id in expired_ids:
                info = self.active_tracks[t_id]
                self.visitor_manager.log_event(info['visitor_id'], "EXIT", info['last_crop'])
                del self.active_tracks[t_id]

            # GUI Fallback
            if not self.config['tracking'].get('headless', False):
                try:
                    cv2.imshow("Intelligence Hub", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'): break
                except cv2.error:
                    logger.warning("GUI Window failed (headless fallback). Pipeline still running in background.")
                    self.config['tracking']['headless'] = True
            
        cap.release()
        cv2.destroyAllWindows()
        logger.info(f"Session Finished. Total Unique Subjects: {self.visitor_manager.get_unique_visitor_count()}")

if __name__ == "__main__":
    app = FaceTrackerApp()
    app.run()
