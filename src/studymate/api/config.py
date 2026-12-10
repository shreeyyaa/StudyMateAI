"""API settings, read from environment variables (all optional except the token in "model" role)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _list(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


@dataclass
class Settings:
    # app   = full StudyMate API (Study Mode + My Library), normally run locally next to the React UI
    # model = only the token-protected model endpoints, run on the Kaggle GPU and reached through a tunnel
    role: str = field(default_factory=lambda: os.environ.get("STUDYMATE_ROLE", "app"))
    db: str = field(default_factory=lambda: os.environ.get("STUDYMATE_DB", "mongodb"))          # mongodb | json
    mongodb_uri: str = field(default_factory=lambda: os.environ.get("STUDYMATE_MONGODB_URI",
                                                                    "mongodb://127.0.0.1:27017"))
    mongodb_db: str = field(default_factory=lambda: os.environ.get("STUDYMATE_MONGODB_DB", "studymate"))
    api_token: str = field(default_factory=lambda: os.environ.get("STUDYMATE_API_TOKEN", ""))
    cors_origins: list[str] = field(default_factory=lambda: _list(os.environ.get(
        "STUDYMATE_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")))

    def validate(self) -> None:
        if self.role not in ("app", "model"):
            raise ValueError(f"STUDYMATE_ROLE must be 'app' or 'model', not {self.role!r}")
        if self.db not in ("mongodb", "json"):
            raise ValueError(f"STUDYMATE_DB must be 'mongodb' or 'json', not {self.db!r}")
        if self.role == "model" and len(self.api_token) < 16:
            raise ValueError("model role needs STUDYMATE_API_TOKEN (at least 16 characters): it is reachable "
                             "from the internet through the tunnel")
