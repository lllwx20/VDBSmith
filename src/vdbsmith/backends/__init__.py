"""Backend runtimes shipped with the package.

Importing this package registers them. A backend outside the package still needs no entry here:
its adapter is resolved by import path, and it simply has no ``--config/--prepare/--profile``
support unless it also registers a :class:`BackendRuntime`.
"""

from .registry import (
    BackendRuntime,
    ProbeContext,
    available_backends,
    register_backend,
    resolve_backend,
)

from . import milvus as _milvus  # noqa: F401  (registers "milvus")
from . import qdrant as _qdrant  # noqa: F401  (registers "qdrant")

__all__ = [
    "BackendRuntime",
    "ProbeContext",
    "available_backends",
    "register_backend",
    "resolve_backend",
]
