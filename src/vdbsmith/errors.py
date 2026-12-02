"""Shared exception types.

``AdapterError`` lives here rather than in :mod:`vdbsmith.adapters.base` because the
expression layer needs to reject what a backend cannot express, and it must be able to do so
without importing the adapter package (which imports the expression layer).
"""


class AdapterError(ValueError):
    """A query cannot be expressed in a backend's wire format."""
