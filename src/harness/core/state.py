"""Session state: the thing contracts and cycle detection reason about.

Hard rule: state must be JSON-serializable. That is what makes state hashing,
diffing, checkpointing and replay possible, so we enforce it at write time
instead of discovering it at checkpoint time.
"""
from __future__ import annotations

import copy
import hashlib
import json
import threading
from typing import Any

from harness.core.hashing import canonical_json


def state_hash(data: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def state_diff(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Shallow, top-level diff. Deterministic and small enough to store per step.

    Compares canonical JSON encodings so type changes like 0 -> False or 1 -> 1.0
    are never masked by Python's value equality (0 == False, 1 == True == 1.0).
    Keys in `set` are sorted for byte-deterministic trace output.
    """
    return {
        "set": {
            k: copy.deepcopy(after[k])
            for k in sorted(after)
            if k not in before or canonical_json(before[k]) != canonical_json(after[k])
        },
        "removed": sorted(k for k in before if k not in after),
    }


def apply_diff(data: dict[str, Any], diff: dict[str, Any]) -> dict[str, Any]:
    """Inverse of state_diff; used by replay to rebuild state at step N."""
    set_map = diff.get("set", {})
    removed = diff.get("removed", [])
    overlap = set(set_map) & set(removed)
    if overlap:
        raise ValueError(f"Invalid diff: keys present in both 'set' and 'removed': {sorted(overlap)}")

    out = copy.deepcopy(data)
    out.update(copy.deepcopy(set_map))
    for k in removed:
        if k not in out:
            raise ValueError(f"Invalid diff: cannot remove missing key {k!r}")
        del out[k]
    return out


class SessionState:
    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {}
        self._version = 0
        if initial:
            self.update(initial)

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return copy.deepcopy(self._data.get(key, default))

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._data

    def update(self, changes: dict[str, Any]) -> None:
        if not isinstance(changes, dict):
            raise TypeError(f"State changes must be a dict, got {type(changes).__name__}")
        # Round-trip through canonical_json so non-JSON-serializable values and NaNs
        # fail immediately and tuples/-0.0 match post-replay JSON state.
        normalized: dict[str, Any] = json.loads(canonical_json(changes))
        with self._lock:
            self._data.update(normalized)
            self._version += 1

    def delete(self, *keys: str) -> None:
        with self._lock:
            changed = False
            for key in keys:
                if key in self._data:
                    del self._data[key]
                    changed = True
            if changed:
                self._version += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)

    def hash(self) -> str:
        with self._lock:
            return state_hash(self._data)
