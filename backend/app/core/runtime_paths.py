"""Portable locations for the separately installed GPU runtime and model weights.

Resolution order for the runtime root:
1. ``VIDEO_FACTORY_RUNTIME_ROOT``;
2. parent of ``VIDEO_FACTORY_RUNTIME_MANIFEST_ROOT``;
3. ``E:/VideoFactoryRuntime`` on Windows (historical default), else
   ``~/VideoFactoryRuntime``.

Model root: ``VIDEO_FACTORY_MODELS_ROOT``, else ``E:/Models`` on Windows, else
``~/Models``. Values are read at call time so tests and launchers can override them.
This module must stay import-light: scripts import it before any heavy dependency.
"""
from __future__ import annotations

import os
from pathlib import Path

IS_WINDOWS = os.name == 'nt'


def runtime_root() -> Path:
    explicit = os.getenv('VIDEO_FACTORY_RUNTIME_ROOT')
    if explicit:
        return Path(explicit).expanduser()
    manifests = os.getenv('VIDEO_FACTORY_RUNTIME_MANIFEST_ROOT')
    if manifests:
        return Path(manifests).expanduser().parent
    return Path('E:/VideoFactoryRuntime') if IS_WINDOWS else Path.home() / 'VideoFactoryRuntime'


def manifest_root() -> Path:
    manifests = os.getenv('VIDEO_FACTORY_RUNTIME_MANIFEST_ROOT')
    return Path(manifests).expanduser() if manifests else runtime_root() / 'manifests'


def models_root() -> Path:
    explicit = os.getenv('VIDEO_FACTORY_MODELS_ROOT')
    if explicit:
        return Path(explicit).expanduser()
    return Path('E:/Models') if IS_WINDOWS else Path.home() / 'Models'


def venv_python(env_dir: Path) -> Path:
    """Interpreter inside a virtual environment, for the current OS layout."""
    return Path(env_dir) / ('Scripts/python.exe' if IS_WINDOWS else 'bin/python')


def executable_name(name: str) -> str:
    """``ffmpeg`` -> ``ffmpeg.exe`` on Windows, unchanged elsewhere."""
    return f'{name}.exe' if IS_WINDOWS and not name.lower().endswith('.exe') else name
