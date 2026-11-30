"""Point d'entrée de la démo en ligne (Streamlit Community Cloud).

Streamlit Cloud lit la liste de dépendances placée à côté du script lancé. Ce dossier
permet donc d'utiliser `streamlit_app/requirements.txt`, limité à ce dont l'interface
hors ligne a besoin, au lieu du `requirements.txt` complet de la racine (torch,
transformers…). Le script exécute simplement `app.py` de la racine à chaque rendu.
"""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
