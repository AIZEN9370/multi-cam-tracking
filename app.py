import streamlit as st
import cv2
import time
import numpy as np
import os
import threading

# Import our custom modules
from detection import PersonDetector
from reid import FeatureExtractor
from tracking import MultiCameraTracker
from behavior_analysis import BehaviorAnalyzer
from utils import init_db, log_detection, log_alert

# Streamlit config
st.set_page_config(page_title="Intelligent Multi-Cam Tracking", layout="wide")

@st.cache_resource
def load_models():
    detector = PersonDetector("yolov8n.pt")
    extractor = FeatureExtractor()
    tracker = MultiCameraTracker(similarity_threshold=0.65)
    analyzer = BehaviorAnalyzer(db_path="tracking_logs.db", loiter_limit=10.0)
    init_db("tracking_logs.db")
    return detector, extractor, tracker, analyzer

detector, extractor, tracker, analyzer = load_models()

st.title("Intelligent Multi-Camera Person Tracking & Behavior Analysis System")

st.sidebar.header("Configuration")
cam_a_source = st.sidebar.text_input("Camera A Source", "0")  # 0 is usually local webcam
cam_b_source = st.sidebar.text_input("Camera B Source", "")    # Leave blank if no second cam
cam_c_source = st.sidebar.text_input("Camera C Source", "")    # Leave blank if no third cam

run_system = st.sidebar.checkbox("Start Tracking System")

# Layout
col_main, col_alerts = st.columns([3, 1])

with col_main:
    st.subheader("Live Camera Feeds")
    # Placeholders for video feeds
    cam_a_ph = st.empty()
    cam_b_ph = st.empty()
    cam_c_ph = st.empty()

with col_alerts:
    st.subheader("Behavior Alerts")
    alert_box = st.empty()
    st.subheader("Predictions")
    pred_box = st.empty()

def draw_annotations(image, bboxes, ids):
    """Draw bounding boxes and persistent IDs on the image."""
    for box, pid in zip(bboxes, ids):
        if pid == "Unknown": continue
        x1, y1, x2, y2 = map(int, box)
        # Draw box
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # Draw ID
        cv2.putText(image, str(pid), (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return image

if run_system:
    # Initialize captures
    def get_cap(src):
        if src == "": return None
        if src.isdigit(): return cv2.VideoCapture(int(src))
        return cv2.VideoCapture(src)
        
    cap_a = get_cap(cam_a_source)
    cap_b = get_cap(cam_b_source)
    cap_c = get_cap(cam_c_source)
    
    alert_history = []
    
    while run_system:
        current_time = time.time()
        preds = []
        
        # Helper to process one camera
        def process_cam(cap, cam_name, ph):
            if cap is not None and cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    # Detect
                    bboxes, confs = detector.detect(frame)
                    # Track
                    assigned_ids, timestamp = tracker.process_frame(cam_name, frame, bboxes, extractor)
                    # Annotate
                    annotated_frame = draw_annotations(frame.copy(), bboxes, assigned_ids)
                    # Convert to RGB for Streamlit
                    annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                    ph.image(annotated_frame, caption=cam_name, use_container_width=True)
                    
                    # Analyze & Log
                    for pid, box in zip(assigned_ids, bboxes):
                        log_detection("tracking_logs.db", pid, cam_name, timestamp, box)
                        alerts = analyzer.check_behavior(pid, cam_name, current_time)
                        if alerts:
                            for a in alerts:
                                log_alert("tracking_logs.db", current_time, "BEHAVIOR", pid, cam_name, a)
                                alert_history.insert(0, time.strftime("%H:%M:%S") + " - " + a)
                        
                    # Prediction
                    pred = analyzer.predict_next(cam_name)
                    if pred != "Unknown":
                        preds.append(f"{cam_name} -> {pred}")
                else:
                    # restart video loop if it's a file
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # Process each camera sequentially (for simplicity in Streamlit, threading could be used for speed)
        process_cam(cap_a, "CamA", cam_a_ph)
        process_cam(cap_b, "CamB", cam_b_ph)
        process_cam(cap_c, "CamC", cam_c_ph)
        
        # Update Alerts UI
        if alert_history:
            # Keep only last 10 alerts
            alert_history = alert_history[:10]
            alert_box.code("\n".join(alert_history))
            
        # Update Predictions UI
        if preds:
            pred_box.info("\n".join(preds))
            
        # Slight sleep to reduce CPU thrashing
        time.sleep(0.01)
        
    # Cleanup
    if cap_a: cap_a.release()
    if cap_b: cap_b.release()
    if cap_c: cap_c.release()
else:
    st.info("Check 'Start Tracking System' in the sidebar to begin.")
