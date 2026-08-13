"""Reliable Windows webcam fallback: OpenCV reads the camera directly.

Use this when the browser/WebRTC camera screen is blank. Stop with Ctrl+C in
the VS Code terminal. It does not need browser camera permission.
"""
from pathlib import Path
import cv2
import streamlit as st
from src.audio_player import LocalAudioPlayer
from src.emotion import EmotionRecognizer
from src.gestures import GestureRecognizer
from src.music import MusicRecommender
from src.video import VisionPipeline

st.set_page_config(page_title="Emotion-Aware Music Robot", page_icon="🤖", layout="wide")
st.title("🤖 Emotion-Aware Music Robot — Local Webcam")
st.caption("This version reads your laptop camera directly, avoiding browser camera/WebRTC issues.")

@st.cache_resource
def setup():
    music = MusicRecommender()
    player = LocalAudioPlayer()
    pipeline = VisionPipeline(EmotionRecognizer("models/emotion_model.keras"), GestureRecognizer(), player, music)
    return pipeline, music, player

if not Path("models/emotion_model.keras").exists():
    st.error("Model missing: put emotion_model.keras inside models/")
    st.stop()

with st.sidebar:
    camera_number = st.number_input("Camera number", min_value=0, max_value=5, value=0, step=1)
    min_confidence = st.slider("Music confidence", .30, .95, .30, .05)
    st.info("Open palm = full STOP (music, face detection, robot STOP command). Closed fist resumes. Index up/down = volume +/−; index right/left = next/previous song.")
    st.warning("To stop the webcam, press Ctrl+C in the VS Code terminal, then run this command again.")

if not st.button("Start laptop webcam", type="primary"):
    st.info("Click **Start laptop webcam**. Your live face should appear below.")
    st.stop()

pipeline, music, player = setup()
pipeline.min_confidence = min_confidence
cap = cv2.VideoCapture(int(camera_number), cv2.CAP_DSHOW)
if not cap.isOpened():
    st.error("Camera could not open. Close Camera/Zoom/Teams and try Camera number 1.")
    st.stop()

video = st.empty()
status = st.empty()
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            status.error("Camera returned no frame. Close other camera apps and restart.")
            break
        annotated = pipeline.process(frame)
        video.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)
        result = pipeline.last_emotion
        command = pipeline.last_command or "—"
        if result:
            track = music.recommend(result.label)
            status.success(f"Expression: {result.label.title()} ({result.confidence:.1%}) | Music: {track['title']} | Volume: {player.volume:.0%} | Gesture: {command}")
        else:
            if not pipeline.vision_active:
               status.error("SYSTEM STOPPED — make a closed fist to resume.")
            else:
               status.info(f"Show one face clearly. Latest gesture: {command}")
finally:
    cap.release()
