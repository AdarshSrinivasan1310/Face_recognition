import sys
import os
import json
import datetime
from flask import Flask, render_template, send_from_directory, jsonify
from sqlalchemy import desc, func

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.database import get_session, Visitor, Event, init_db

app = Flask(__name__, template_folder='templates')
LOGS_DIR = os.path.abspath("logs")
DB_URL = "sqlite:///database/visitors.db"
engine = init_db(DB_URL)

@app.route('/')
def index():
    session = get_session(engine)
    try:
        # Core Stats
        total_unique = session.query(Visitor).count()
        today = datetime.datetime.utcnow().date()
        total_today = session.query(Event).filter(func.date(Event.timestamp) == today, Event.event_type == 'ENTRY').count()
        
        # All Events for the Scrollable Audit Log
        events = session.query(Event).order_by(desc(Event.timestamp)).all()
        
        # Returning Visitors
        returning_count = session.query(Visitor).filter(Visitor.total_visits > 1).count()
        
        # All Visitors for Gallery (with first entry image)
        all_visitors = []
        visitors = session.query(Visitor).order_by(desc(Visitor.id)).all()
        for v in visitors:
            first_event = session.query(Event).filter(Event.visitor_id == v.id, Event.event_type == 'ENTRY').first()
            v.profile_image = first_event.image_path if first_event else f"logs/entries/{v.id}_ENTRY.jpg"
            all_visitors.append(v)
        
        return render_template('index.html', 
                             events=events, 
                             total_unique=total_unique, 
                             total_today=total_today,
                             returning_count=returning_count,
                             all_visitors=all_visitors)
    except Exception:
        # Graceful fallback for empty DB
        return render_template('index.html', events=[], total_unique=0, total_today=0, returning_count=0)
    finally:
        session.close()

@app.route('/logs/<path:subpath>')
def serve_logs(subpath):
    return send_from_directory(os.path.join(os.path.dirname(LOGS_DIR), "logs"), subpath)

@app.route('/api/analytics')
def analytics():
    session = get_session(engine)
    try:
        # Dummy data for chart if real data is sparse
        # In a real app, this would query timestamps
        hourly_data = session.query(
            func.strftime('%H', Event.timestamp).label('hour'),
            func.count(Event.id)
        ).filter(Event.event_type == 'ENTRY').group_by('hour').all()
        
        formatted_data = [{"hour": f"{h}:00", "count": c} for h, c in hourly_data]
        return jsonify(formatted_data)
    finally:
        session.close()

@app.route('/visitor/<int:vid>')
def visitor_profile(vid):
    session = get_session(engine)
    try:
        visitor = session.query(Visitor).get(vid)
        events = session.query(Event).filter(Event.visitor_id == vid).order_by(desc(Event.timestamp)).all()
        return render_template('profile.html', visitor=visitor, events=events)
    finally:
        session.close()

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)
