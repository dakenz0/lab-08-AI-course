"""Store and restore a complete training session as a versioned JSON file."""

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from .training import Settings, Training

VERSION = 1


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def save_checkpoint(path: Path, run: Training) -> None:
    mask = legal_mask(run.env.params)
    settings = asdict(run.settings)
    if math.isinf(settings["half_life"]):
        settings["half_life"] = "inf"
    payload = {
        "settings": settings,
        "days_trained": run.days_trained,
        "q": run.q[mask].tolist(),
        "visits": run.visits[mask].tolist(),
        "shop": run.env.get_state(),
        "agent_rng": run.agent_rng.bit_generator.state,
    }
    checksum = hashlib.sha256(_json_bytes(payload)).hexdigest()
    data = _json_bytes({"version": VERSION, "payload": payload, "sha256": checksum})
    temp_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            temp.write(data)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _restore(payload: dict) -> Training:
    saved = payload["settings"].copy()
    if set(saved) != {"fee", "seed", "alpha", "half_life", "epsilon"}:
        raise ValueError("incomplete settings")
    if saved["half_life"] == "inf":
        saved["half_life"] = math.inf
    settings = Settings(**saved)
    env = InventoryEnv(ShopParams(order_fixed_cost=settings.fee))
    mask = legal_mask(env.params)
    legal_count = int(mask.sum())
    days = payload["days_trained"]
    if type(days) is not int or days < 0:
        raise ValueError("invalid day count")

    values = payload["q"]
    if (not isinstance(values, list) or len(values) != legal_count
            or not all(type(x) in (int, float) and math.isfinite(x) for x in values)):
        raise ValueError("invalid Q table")
    q = np.full(mask.shape, -np.inf)
    q[mask] = values

    counts = payload["visits"]
    if (not isinstance(counts, list) or len(counts) != legal_count
            or not all(type(x) is int and x >= 0 for x in counts) or sum(counts) != days):
        raise ValueError("invalid visit counts")
    visits = np.zeros(mask.shape, dtype=np.int64)
    visits[mask] = counts

    shop = payload["shop"]
    if (type(shop["stock"]) is not int or type(shop["day"]) is not int
            or shop["day"] != days % env.params.horizon or not isinstance(shop["rng"], dict)
            or (shop["day"] == 0 and shop["stock"] != env.params.start_stock)):
        raise ValueError("invalid shop state")
    env.set_state(shop)
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = payload["agent_rng"]
    return Training(settings, q, visits, env, agent_rng, days)


def load_checkpoint(path: Path) -> Training:
    raw = path.read_bytes()
    try:
        record = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("damaged checkpoint: invalid JSON") from exc
    if not isinstance(record, dict) or type(record.get("version")) is not int:
        raise ValueError("damaged checkpoint: missing or invalid format version")
    if record["version"] != VERSION:
        raise ValueError(f"unsupported checkpoint version {record['version']}")
    try:
        payload = record["payload"]
        checksum = hashlib.sha256(_json_bytes(payload)).hexdigest()
        if record["sha256"] != checksum:
            raise ValueError("checksum mismatch")
        return _restore(payload)
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError, RecursionError) as exc:
        raise ValueError(f"damaged checkpoint: {exc}") from exc
