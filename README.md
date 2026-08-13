# Emotion-Aware Music system

An educational Streamlit project that detects a facial expression, recommends a local music track, recognises simple MediaPipe hand gestures, and can send movement commands to an Arduino/ESP32 over serial.

> Important: a facial expression is not a reliable measurement of a person's inner emotional state. Treat the output as an interactive entertainment/wellbeing feature, never as a diagnosis or decision system.

## 1. Create the environment (VS Code terminal)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Select `.venv` as the VS Code Python interpreter.

## 2. Dataset and model training

Download the **FER-2013 folder version** from Kaggle and arrange it as below (class names must match):

```
data/fer2013/
  train/angry/ ...png
  train/disgust/ ...png
  ...
  test/neutral/ ...png
```

Dataset link: https://www.kaggle.com/datasets/pankaj4321/fer-2013-facial-expression-dataset

Train with transfer learning:

```powershell
python -m training.train --data_dir data/fer2013 --epochs 20 --fine_tune_epochs 10
```

The saved model is `models/emotion_model.keras`. It is intentionally ignored by Git. Metrics, plots and the classification report are written under `artifacts/`.

**About 90% accuracy:** FER-2013 is challenging, so a genuine held-out test accuracy above 90% is not a realistic promise. The published FER-2013 EfficientNetB2 result shown in the search literature is about 68.8%. CK+ is a small, posed-expression dataset where >90% is often attainable, but it will overstate webcam performance. For a stronger real-world model, pre-train/fine-tune on **AffectNet** (permission required) or RAF-DB, then evaluate on a subject-disjoint held-out set. Never mix duplicate people/images across splits.

## 3. Add your music

Put music you are allowed to play in `assets/music/` using the filenames in `config/music_map.json`, for example `happy.mp3` and `calm.mp3`. The dashboard displays a player; browser autoplay is intentionally not forced.

## 4. Run dashboard

```powershell
streamlit run app.py
```

If the browser live-camera box remains blank, use the Windows/OpenCV fallback instead. It reads the laptop webcam directly and avoids browser permission/WebRTC problems:

```powershell
streamlit run app_local_camera.py
```

Click **Start laptop webcam**. Stop it with `Ctrl+C` in the VS Code terminal.

For automatic speaker playback and music hand controls, install the newly added package after unpacking the project:

```powershell
pip install pygame
```

In **Live webcam** mode, a confident expression starts the mapped local track through the laptop speakers. A closed fist toggles play/pause; an open palm stops it. Remove your hand between repeated fist gestures.

Music gesture controls: index finger up/down changes the volume by 10%; index finger right/left selects the next/previous audio file in `assets/music/`. Remove your hand between repeated commands.

Safety stop: an open palm stops music, pauses facial-expression processing, and generates the `STOP` command for the robot controller. Make a closed fist to resume processing.

Use **Start webcam** for live vision (requires `streamlit-webrtc` and camera permission), or upload/capture one image for a lightweight fallback. Configure the serial port in the sidebar only after the microcontroller is connected.

## Robot protocol

The app sends one line per command: `FORWARD`, `BACKWARD`, `LEFT`, `RIGHT`, `STOP`. Make Arduino/ESP32 firmware read a newline-terminated string and drive the motor controller. Test with wheels lifted first.

The included starter firmware is `firmware/emotion_music_robot.ino`. It expects an L298N-style two-motor arrangement and must be adapted to your actual motor-driver pins before flashing.

## Project modules

| Module | Purpose |
|---|---|
| `training/` | data loading, augmentation, EfficientNet training, evaluation |
| `src/emotion.py` | face detection and CNN inference |
| `src/gestures.py` | MediaPipe landmarks to movement commands |
| `src/music.py` | emotion-to-track recommendation |
| `src/robot.py` | safe optional serial commands |
| `src/video.py` | shared annotated video-frame pipeline |
| `app.py` | Streamlit user interface |

## Quality targets

Report macro-F1, per-class recall, confusion matrix, and a live camera test—not accuracy alone. Improve generalisation with face alignment, class weights, balanced sampling, augmentation, and a calibration/rejection threshold. Collect consented, diverse local validation clips before a final demo.
