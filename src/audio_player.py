"""Local speaker playback for the Streamlit demo."""
from pathlib import Path
import pygame

class LocalAudioPlayer:
    def __init__(self):
        pygame.mixer.init()
        self.current_path: Path | None = None
        self.paused = False
        self.last_gesture: str | None = None
        self.volume = .70
        pygame.mixer.music.set_volume(self.volume)

    def play_recommendation(self, path: Path) -> bool:
        if not path.exists(): return False
        if self.current_path != path:
            pygame.mixer.music.load(str(path)); pygame.mixer.music.set_volume(self.volume); pygame.mixer.music.play()
            self.current_path, self.paused = path, False
        return True

    def change_volume(self, amount: float):
        self.volume = max(0.0, min(1.0, self.volume + amount))
        pygame.mixer.music.set_volume(self.volume)

    def change_track(self, direction: int):
        if not self.current_path:
            return
        tracks = sorted(p for p in self.current_path.parent.iterdir() if p.suffix.lower() in {".mp3", ".wav", ".ogg"})
        if not tracks:
            return
        try: index = tracks.index(self.current_path)
        except ValueError: index = 0
        new_track = tracks[(index + direction) % len(tracks)]
        pygame.mixer.music.load(str(new_track)); pygame.mixer.music.set_volume(self.volume); pygame.mixer.music.play()
        self.current_path, self.paused = new_track, False

    def handle_gesture(self, command: str | None):
        if command == self.last_gesture: return
        self.last_gesture = command
        if command == "STOP":
            pygame.mixer.music.stop(); self.paused = False
        elif command == "MUSIC_TOGGLE" and self.current_path:
            if self.paused:
                pygame.mixer.music.unpause(); self.paused = False
            elif pygame.mixer.music.get_busy():
                pygame.mixer.music.pause(); self.paused = True
        elif command == "VOLUME_UP":
            self.change_volume(.10)
        elif command == "VOLUME_DOWN":
            self.change_volume(-.10)
        elif command == "NEXT_TRACK":
            self.change_track(1)
        elif command == "PREVIOUS_TRACK":
            self.change_track(-1)
