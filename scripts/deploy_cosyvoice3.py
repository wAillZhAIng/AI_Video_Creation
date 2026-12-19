"""Portable CosyVoice3 runtime contract helpers for ``scripts/run_cosyvoice3.py``.

Reads verified model component checksums from ``<manifest_root>/cosyvoice3.json``
(resolved via ``app.core.runtime_paths.manifest_root``) instead of hardcoding a
machine-specific path.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _SCRIPTS_DIR.parent / 'backend'
for _p in (str(_SCRIPTS_DIR), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.core.runtime_paths import manifest_root
from deployment_common import file_digest

CODE_COMMIT = '074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc'
MATCHA_COMMIT = 'dd9105b34bf2be2230f4aa1e4769fb586a3c824e'
REVISION = '29e01c4e8d000f4bcd70751be16fa94bf3d85a18'


def _load_files() -> list[tuple[str, int, str, str]]:
    manifest_path = manifest_root() / 'cosyvoice3.json'
    if not manifest_path.is_file():
        return []
    data = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    return [
        (c['role'], c['bytes'], 'sha256', c['sha256'])
        for c in data.get('components', [])
    ]


FILES = _load_files()


def digest(path: str | Path, algorithm: str = 'sha256') -> str:
    return file_digest(path, 'git-sha1' if algorithm == 'git_blob_sha1' else algorithm)


def environment() -> dict[str, str]:
    return {}
