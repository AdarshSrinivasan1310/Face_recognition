import os
import datetime
from .database import Visitor, Event, get_session, init_db
from .recognizer import FaceIntelligence, compute_similarity_batch
import cv2
import numpy as np

class VisitorManager:
    def __init__(self, db_url="sqlite:///database/visitors.db", config=None):
        self.engine = init_db(db_url)
        self.config = config or {}
        self.similarity_threshold = self.config.get('recognition', {}).get('similarity_threshold', 0.6)
        self.log_path = self.config.get('logging', {}).get('image_store_path', 'logs/entries')
        
    def get_all_visitors_with_embeddings(self, session):
        visitors = session.query(Visitor).all()
        return [(v.id, v.get_embedding()) for v in visitors]

    def identify_face(self, embedding, session):
        db_entries = self.get_all_visitors_with_embeddings(session)
        if not db_entries:
            return None, 0.0
        
        # db_entries: List of (id, 512-d vector)
        ids = [x[0] for x in db_entries]
        embs = np.array([x[1] for x in db_entries])
        
        similarities = np.dot(embs, embedding)
        best_idx = np.argmax(similarities)
        if similarities[best_idx] >= self.similarity_threshold:
            return ids[best_idx], similarities[best_idx]
        return None, similarities[best_idx]

    def register_new_visitor(self, embedding, gender, age, session):
        visitor = Visitor(
            gender=gender,
            age=age,
            total_visits=1,
            last_seen=datetime.datetime.utcnow()
        )
        visitor.set_embedding(embedding)
        session.add(visitor)
        session.commit()
        return visitor.id

    def update_visit(self, visitor_id, session):
        visitor = session.query(Visitor).get(visitor_id)
        visitor.total_visits += 1
        visitor.last_seen = datetime.datetime.utcnow()
        session.commit()

    def log_event(self, visitor_id, event_type, image_crop, timestamp=None):
        session = get_session(self.engine)
        try:
            timestamp = timestamp or datetime.datetime.utcnow()
            date_str = timestamp.strftime('%Y-%m-%d')
            dir_path = os.path.join(self.log_path, date_str)
            os.makedirs(dir_path, exist_ok=True)
            
            time_str = timestamp.strftime('%H-%M-%S-%f')
            file_name = f"{visitor_id}_{event_type}_{time_str}.jpg"
            file_path = os.path.join(dir_path, file_name)
            
            cv2.imwrite(file_path, image_crop)
            
            relative_path = os.path.join(self.log_path, date_str, file_name).replace("\\", "/")
            event = Event(
                visitor_id=visitor_id,
                event_type=event_type,
                timestamp=timestamp,
                image_path=relative_path
            )
            session.add(event)
            session.commit()
            return relative_path
        finally:
            session.close()

    def get_unique_visitor_count(self):
        session = get_session(self.engine)
        try:
            return session.query(Visitor).count()
        finally:
            session.close()
