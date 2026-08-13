import cv2
from src.emotion import EmotionRecognizer
from src.gestures import GestureRecognizer

class VisionPipeline:
    def __init__(self, emotion: EmotionRecognizer, gestures: GestureRecognizer, audio_player=None, recommender=None, min_confidence=.30):
        self.emotion, self.gestures = emotion, gestures
        self.audio_player, self.recommender = audio_player, recommender
        self.min_confidence = min_confidence
        self.vision_active = True
        self.last_emotion = None
        self.last_command = None

    def process(self, frame):
        command = self.gestures.detect(frame)
        # Open palm is a full safety stop: it stops audio and pauses face
        # analysis. A closed fist resumes face analysis and toggles playback.
        if command == "STOP":
            self.vision_active = False
            self.last_emotion = None
        elif command == "MUSIC_TOGGLE" and not self.vision_active:
            self.vision_active = True
        result = self.emotion.predict(frame) if self.vision_active else None
        if result:
            self.last_emotion = result
            x, y, w, h = result.bbox
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 220, 0), 2)
            cv2.putText(frame, f"{result.label}: {result.confidence:.0%}", (x, max(25, y-10)), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,220,0), 2)
            if self.audio_player and self.recommender and result.confidence >= self.min_confidence:
                self.audio_player.play_recommendation(self.recommender.recommend(result.label)["path"])
        # Pass None too: this resets the gesture edge detector once the hand
        # is removed, allowing the next closed-fist gesture to toggle again.
        if self.audio_player:
            self.audio_player.handle_gesture(command)
        if command:
            self.last_command = command
            cv2.putText(frame, f"Gesture: {command}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, .8, (255,180,0), 2)
        if not self.vision_active:
            cv2.putText(frame, "SYSTEM STOPPED - closed fist to resume", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, .65, (0,0,255), 2)
        return frame
