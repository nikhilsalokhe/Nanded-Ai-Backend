import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    import main

    main._hits.clear()
    yield
