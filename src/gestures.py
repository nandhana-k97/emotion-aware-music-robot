import cv2
import mediapipe as mp
import numpy as np

def distance(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


class GestureRecognizer:
    def __init__(self):
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.drawer = mp.solutions.drawing_utils
        self.connections = mp.solutions.hands.HAND_CONNECTIONS

    def detect(self, frame_bgr: np.ndarray) -> str | None:
        result = self.hands.process(
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        )

        if not result.multi_hand_landmarks:
            return None

        hand = result.multi_hand_landmarks[0]
        self.drawer.draw_landmarks(frame_bgr, hand, self.connections)
        p = hand.landmark

        tips, pips = (4, 8, 12, 16, 20), (3, 6, 10, 14, 18)
        raised = sum(p[t].y < p[q].y for t, q in zip(tips[1:], pips[1:]))

        if raised >= 4:
            return "STOP"

        

        index_extended = distance(p[8], p[0]) > distance(p[6], p[0]) * 1.35
        other_fingers_curled = all(
            distance(p[tip], p[0]) < distance(p[pip], p[0]) * 1.25
            for tip, pip in ((12, 10), (16, 14), (20, 18))
        )

        if index_extended and other_fingers_curled:
            dx = p[8].x - p[0].x
            dy = p[8].y - p[0].y

            if abs(dx) > abs(dy):
                return "NEXT_TRACK" if dx > 0 else "PREVIOUS_TRACK"

            return "VOLUME_DOWN" if dy > 0 else "VOLUME_UP"
        if raised == 0:
                return "MUSIC_TOGGLE"

        return None