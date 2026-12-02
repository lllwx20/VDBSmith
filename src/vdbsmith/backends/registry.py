"""Backend runtime registry: the data-plane counterpart of the adapter registry.

``adapters`` answers "how does a canonical query become a wire request?". This package answers the
other half: "how does a target get created, seeded, profiled and reached?". Keeping the two apart
is deliberate. An adapter is pure serialization and can be unit-tested without a server; a runtime
owns connection config, authentication and the setup/profiling HTTP calls. A backend that only
implements an adapter can still be driven with flags (``--vdb pkg:Class``), while the shipped
backends register a runtime and therefore support ``--config``, ``--prepare`` and ``--profile``.

Adding a backend means adding one adapter module and one runtime object; no generic module imports a
backend by name.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable

from ..adapters.base import Adapter


@dataclass(frozen=True)
class ProbeContext:
    """Connection facts a standalone probe needs, independent of the backend name."""

    base_url: str
    headers: dict[str, str]


@dataclass(frozen=True)
class BackendRuntime:
    """One backend's data-plane hooks.

    ``config_type`` must expose ``from_dict`` and the attributes ``uri``, ``token``, ``timeout``
    and the shared dataset fields (``collection``, ``vector_fields``, ``scalar_fields``, ...).
    ``preparer``/``profiler`` are classes with ``prepare()`` and ``profile()``/``text_profiles()``
    respectively, matching the existing Milvus classes. A backend without a data plane leaves them
    ``None`` and the CLI reports that instead of guessing.
    """

    name: str
    adapter: type[Adapter]
    config_type: type | None = None
    preparer: type | None = None
    profiler: type | None = None
    default_config: str | None = None
    #: Config file the CLI uses for a stateful write/read stage when ``--stateful-ops`` is set.
    default_state_config: str | None = None
    #: How the credential in ``config.token`` reaches the server. ``bearer`` is Milvus's
    #: ``Authorization: Bearer ...``; ``api-key`` is Qdrant's header.
    auth_style: str = "bearer"
    #: Schema variant names a scene can draw. Empty for backends without a scene implementation.
    schema_variants: tuple[str, ...] = ()
    #: ``(args, parser, make_engine, archive) -> exit code``; imported lazily by the backend module
    #: so the generic CLI never imports a backend's scene code.
    scene_runner: Callable[..., int] | None = None
    #: Schema/data-distribution matrix implementation for this backend.
    schema_matrix: type | None = None
    #: Stateful write/read backend for the statefuzz loop.
    state_backend: type | None = None
    #: Native feature probes a normal run can execute alongside the fuzz workload. The callable
    #: gets the parsed config and returns a JSON-serializable report.
    feature_probes: Callable[[Any], dict[str, Any]] | None = None

    def parse_config(self, document: dict[str, Any]) -> Any:
        if self.config_type is None:
            raise ValueError(f"backend {self.name!r} has no data-plane config")
        return self.config_type.from_dict(document)

    def target(self, config: Any) -> str:
        return str(getattr(config, "uri", "") or "")

    def timeout(self, config: Any) -> float:
        return float(getattr(config, "timeout", 10.0))

    def headers(self, config: Any) -> dict[str, str]:
        token = str(getattr(config, "token", "") or "")
        if not token:
            return {}
        if self.auth_style == "api-key":
            return {"api-key": token}
        return {"Authorization": f"Bearer {token}"}

    def probe_context(self, config: Any) -> ProbeContext:
        """The endpoint and auth header a standalone probe should use."""
        return ProbeContext(self.target(config), self.headers(config))

    def prepare(self, config: Any) -> dict[str, Any]:
        if self.preparer is None:
            raise ValueError(f"backend {self.name!r} has no preparer")
        return self.preparer(config).prepare()

    def profiler_for(self, config: Any) -> Any:
        if self.profiler is None:
            raise ValueError(f"backend {self.name!r} has no profiler")
        return self.profiler(config)

    def run_scene(
        self,
        args: Any,
        parser: Any,
        make_engine: Callable[..., Any],
        archive: Callable[..., Any],
    ) -> int:
        if self.scene_runner is None:
            raise ValueError(f"backend {self.name!r} has no scene implementation")
        return self.scene_runner(args, parser, make_engine, archive)

    def matrix(self, config: Any, **kwargs: Any) -> Any:
        """Build this backend's schema/data-distribution matrix runner."""
        if self.schema_matrix is None:
            raise ValueError(f"backend {self.name!r} has no schema matrix")
        return self.schema_matrix(config, **kwargs)

    def statefuzz_backend(self, config: Any) -> Any:
        """Build this backend's stateful write/read backend."""
        if self.state_backend is None:
            raise ValueError(f"backend {self.name!r} has no statefuzz backend")
        return self.state_backend(config)


_RUNTIMES: dict[str, BackendRuntime] = {}


def register_backend(runtime: BackendRuntime) -> BackendRuntime:
    """Register a runtime, refusing a silent overwrite of another backend's name."""
    if not runtime.name:
        raise ValueError("a backend runtime needs a non-empty name")
    existing = _RUNTIMES.get(runtime.name)
    if existing is not None and existing is not runtime:
        raise ValueError(f"backend {runtime.name!r} is already registered")
    _RUNTIMES[runtime.name] = runtime
    return runtime


def available_backends() -> dict[str, BackendRuntime]:
    """The registered runtimes, by name."""
    return dict(_RUNTIMES)


def resolve_backend(spec: str) -> BackendRuntime | None:
    """The runtime for a registered name, or an import-path adapter's runtime.

    The import path form mirrors :func:`vdbsmith.adapters.base.resolve_adapter`: a backend in its
    own package may expose a module-level ``BACKEND``/``RUNTIME`` object, or the module may call
    :func:`register_backend` at import time. In both cases ``--vdb my_package.backend:MyAdapter``
    also enables ``--config``/``--prepare``/``--profile`` without editing this package. A module
    that only defines an adapter returns ``None`` and the CLI stays on the flags-only path.
    """
    runtime = _RUNTIMES.get(spec)
    if runtime is not None:
        return runtime
    if ":" not in spec:
        return None
    module_name, _, attribute = spec.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    candidate = getattr(module, attribute, None)
    if isinstance(candidate, BackendRuntime):
        return register_backend(candidate)
    if isinstance(candidate, type):
        # The module may have registered its runtime through a decorator or a side effect; match
        # the adapter class rather than requiring a second name.
        for registered in _RUNTIMES.values():
            if registered.adapter is candidate:
                return registered
    for key in ("BACKEND", "RUNTIME", "BACKEND_RUNTIME"):
        candidate = getattr(module, key, None)
        if isinstance(candidate, BackendRuntime):
            return register_backend(candidate)
    return None
