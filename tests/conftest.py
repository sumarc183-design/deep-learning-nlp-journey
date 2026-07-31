import importlib.util
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def load_script():
    loaded_modules = []

    def _load(relative_path: str):
        path = PROJECT_ROOT / relative_path
        module_name = f"journey_test_{path.stem}_{len(loaded_modules)}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Impossible de charger {path}")

        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(path.parent))
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path.pop(0)
        loaded_modules.append(module)
        return module

    return _load
