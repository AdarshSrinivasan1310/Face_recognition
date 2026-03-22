from sqlalchemy import Column, Integer, String, Float, LargeBinary, DateTime, ForeignKey, create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, session
import datetime
import numpy as np
import io

Base = declarative_base()

class Visitor(Base):
    __tablename__ = 'visitors'
    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    embedding = Column(LargeBinary)
    total_visits = Column(Integer, default=0)
    last_seen = Column(DateTime, default=datetime.datetime.utcnow)
    gender = Column(String, default="Unknown")
    age = Column(Integer, default=0)

    def set_embedding(self, emb_array):
        self.embedding = emb_array.tobytes()

    def get_embedding(self):
        return np.frombuffer(self.embedding, dtype=np.float32)

class Event(Base):
    __tablename__ = 'events'
    id = Column(Integer, primary_key=True)
    visitor_id = Column(Integer, ForeignKey('visitors.id'))
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    event_type = Column(String)  # 'ENTRY' or 'EXIT'
    image_path = Column(String)

def init_db(db_url="sqlite:///database/visitors.db"):
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)
    return engine

def get_session(engine):
    Session = sessionmaker(bind=engine)
    return Session()
