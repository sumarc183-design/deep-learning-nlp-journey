"""Entry point of the online demo (Streamlit Community Cloud).

Streamlit Cloud reads the dependency list placed next to the script it runs. This folder
therefore lets it use `streamlit_app/requirements.txt`, limited to what the offline
interface needs, instead of the full root `requirements.txt` (torch, transformers…).
The script simply runs the root `app.py` at each render.
"""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
