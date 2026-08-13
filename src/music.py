import json
from pathlib import Path

class MusicRecommender:
    def __init__(self, config_path="config/music_map.json", music_dir="assets/music"):
        self.mapping = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.music_dir = Path(music_dir)

    def recommend(self, emotion: str) -> dict:
        item = self.mapping.get(emotion, self.mapping["neutral"]).copy()
        item["path"] = self.music_dir / item["file"]
        return item
