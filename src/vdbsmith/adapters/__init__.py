"""Backend registry.

Importing this package registers the shipped backends. A backend that lives outside this package
is resolved by import path instead (``resolve_adapter("my_package.backend:MyAdapter")``), so
adding one never means editing a table in here.
"""

from .base import (
    NEUTRAL_VOCABULARY,
    Adapter,
    AdapterError,
    LifecycleSpec,
    RangeSearchSpec,
    Vocabulary,
    available_adapters,
    bound_search_params,
    register_adapter,
    resolve_adapter,
)

# Importing the backend module runs its ``@register_adapter`` decorator. Backends that are not
# shipped here are not imported: a run names them with ``module:Class``.
from . import milvus as _milvus  # noqa: F401  (registers "milvus")
from . import qdrant as _qdrant  # noqa: F401  (registers "qdrant")

#: The shipped backends, by name. Prefer :func:`available_adapters` in new code, which also sees
#: backends registered after import.
ADAPTERS: dict[str, type[Adapter]] = available_adapters()

__all__ = [
    "ADAPTERS",
    "NEUTRAL_VOCABULARY",
    "Adapter",
    "AdapterError",
    "RangeSearchSpec",
    "Vocabulary",
    "available_adapters",
    "bound_search_params",
    "register_adapter",
    "resolve_adapter",
]
