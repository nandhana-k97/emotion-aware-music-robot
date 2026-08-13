from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from src.emotion import EmotionRecognizer
from src.gestures import GestureRecognizer
from src.music import MusicRecommender
from src.video import VisionPipeline
from src.audio_player import LocalAudioPlayer

st.set_page_config(page_title="Emotion-Aware Music Robot", page_icon="🤖", layout="wide")
st.title("🤖 Emotion-Aware Music Robot")
st.caption("Expression recognition, gesture control and music recommendation for consented demos.")

@st.cache_resource
def get_music():
    return MusicRecommender()

@st.cache_resource
def get_player():
    return LocalAudioPlayer()

@st.cache_resource
def load_pipeline():
    return VisionPipeline(EmotionRecognizer("models/emotion_model.keras"), GestureRecognizer(), get_player(), get_music(), .30)

with st.sidebar:
    st.header("Controls")
    min_confidence = st.slider("Recommendation confidence", .30, .95, .60, .05)
    st.info("Open palm = full STOP (music, face detection, robot STOP command). Fist resumes. Index up/down = volume +/−; index right/left = next/previous song.")
    st.warning("Robot serial control is disabled in this starter dashboard. Enable it only after testing firmware and an emergency stop.")

if not Path("models/emotion_model.keras").exists():
    st.error("No trained model yet. Download data and run:")
    st.code("python -m training.train --data_dir data/fer2013 --epochs 20 --fine_tune_epochs 10", language="powershell")
    st.stop()

pipeline, recommender, player = load_pipeline(), get_music(), get_player()
pipeline.min_confidence = min_confidence
left, right = st.columns([3, 2])
with left:
    st.subheader("Live camera")
    try:
        from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
        import av
        class Processor(VideoProcessorBase):
            def __init__(self): self.pipeline = load_pipeline()
            def recv(self, frame):
                output = self.pipeline.process(frame.to_ndarray(format="bgr24"))
                return av.VideoFrame.from_ndarray(output, format="bgr24")
        webrtc_streamer(key="emotion-robot", mode=WebRtcMode.SENDRECV, video_processor_factory=Processor, media_stream_constraints={"video": True, "audio": False})
        st.caption("Click START, allow camera access, then keep your face visible. Music plays after a confident detection.")
    except Exception as exc:
        st.error(f"Webcam unavailable: {exc}")

with right:
    st.subheader("Current analysis")
    result = pipeline.last_emotion
    if result:
        st.metric("Detected expression", result.label.title(), f"{result.confidence:.1%} confidence")
        if result.confidence >= min_confidence:
            track = recommender.recommend(result.label)
            st.success(f"{track['title']}: {track['message']}")
            if track["path"].exists():
                if st.button("Play recommendation on laptop speakers"):
                    player.play_recommendation(track["path"])
                st.audio(str(track["path"]))
            else: st.info(f"Add a permitted music file: `{track['path']}`")
        else: st.info("Confidence is below your threshold; no music recommendation.")
    else:
        st.info("Show one clearly visible face to start expression analysis.")
    st.metric("Latest hand gesture", pipeline.last_command or "—")
    st.caption("Music: fist = play/pause; palm = stop; index up/down = volume +/−; index right/left = next/previous song.")
