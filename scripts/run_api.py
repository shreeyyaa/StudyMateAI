"""Run the StudyMate AI FastAPI backend (model server for the Kaggle GPU; optional JSON API).

usage: python scripts/run_api.py [--host 127.0.0.1] [--port 8000]

Environment (all optional):
  STUDYMATE_DB=mongodb|json            default mongodb (STUDYMATE_MONGODB_URI, default mongodb://127.0.0.1:27017)
  STUDYMATE_LIBRARY_DIR                library folder (default <project>/library)
  STUDYMATE_REMOTE_URL / _TOKEN        Kaggle model server URL and access token (printed by the Kaggle notebook)
  STUDYMATE_ROLE=model + STUDYMATE_API_TOKEN   run as the model server (Kaggle GPU only)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the StudyMate AI API")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)

    import uvicorn

    from studymate.api.main import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main(sys.argv[1:])
