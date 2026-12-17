"""Canonical serialization and digest helpers.

Stable digests need a stable serialization: sorted keys, no insignificant
whitespace, non-JSON values stringified via ``default=str``.
"""

from __future__ import annotations

import hashlib
import json


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def digest_value(value: object) -> str:
    """SHA-256 of the canonical JSON form of ``value``."""
    return sha256_text(canonical_json(value))
