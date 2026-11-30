"""The service endpoints the runners call, from configs/endpoints.json.

Hosts and URLs only; keys stay in scripts/secrets.env.
"""

import json
from pathlib import Path
from typing import Dict

ENDPOINTS_FILE = Path(__file__).resolve().parents[2] / "configs" / "endpoints.json"


def endpoint(name: str) -> Dict[str, str]:
    """The entry `name` of the endpoints file."""
    endpoints = json.loads(ENDPOINTS_FILE.read_text())
    if name not in endpoints:
        raise KeyError(f"no endpoint {name!r} in {ENDPOINTS_FILE} (has: {', '.join(endpoints)})")
    return endpoints[name]
