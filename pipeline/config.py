"""Shared configuration loader: reads space/themes.json so Python and browser JS never drift."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

CONFIG_PATH = Path(__file__).resolve().parent.parent / "space" / "themes.json"


@lru_cache(maxsize=1)
def load_shared_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)
