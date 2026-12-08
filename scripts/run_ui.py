"""Launch the StudyMate AI Gradio UI.

usage: python scripts/run_ui.py [--host 127.0.0.1] [--port 7860]

The UI does not load the model: generation and PDF/DOCX processing are not connected yet.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from studymate.ui.app import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv[1:])
