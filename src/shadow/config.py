"""Tuned settings chosen by shadow.tune. Missing files mean defaults."""
import json

from .paths import CONFIGS


def tuned(name: str) -> dict:
    f = CONFIGS / f"{name}.json"
    return json.loads(f.read_text())["best"] if f.exists() else {}
