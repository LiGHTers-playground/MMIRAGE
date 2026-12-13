"""A name-to-object registry shared by loaders, processors and batch providers."""

from __future__ import annotations

from importlib import import_module
from typing import Callable, Dict, Generic, List, Optional, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Objects registered under names, with optional lazily imported built-ins.

    Args:
        kind: What is registered, for error messages (e.g. "processor").
        lazy: Built-in names mapped to ``"module:attribute"``. The module is
            imported the first time the name is looked up, so heavy
            implementations are only loaded when used.
        normalize: Applied to every name before it is stored or looked up.
    """

    def __init__(
        self,
        kind: str,
        lazy: Optional[Dict[str, str]] = None,
        normalize: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.kind = kind
        self._lazy: Dict[str, str] = dict(lazy or {})
        self._normalize = normalize or (lambda name: name)
        self._items: Dict[str, T] = {}

    def _key(self, name: str) -> str:
        key = self._normalize(name)
        if not key:
            raise ValueError(f"{self.kind} name must be a non-empty string")
        return key

    def register(self, name: str, value: T, *, override: bool = False) -> None:
        """Register ``value`` under ``name``.

        Registering the same object again is a no-op, so a module imported
        twice does not fail.

        Raises:
            ValueError: If another object is already registered under ``name``
                and ``override`` is false.
        """
        key = self._key(name)
        current = self._items.get(key)
        if current is not None and current is not value and not override:
            raise ValueError(
                f"{self.kind} '{key}' is already registered to {current!r}; "
                "pass override=True to replace it"
            )
        self._items[key] = value

    def get(self, name: str) -> T:
        """Return the object registered under ``name``, importing a built-in if needed.

        Raises:
            ValueError: If nothing is registered under ``name``, listing the
                names that are.
        """
        key = self._key(name)
        if key not in self._items and key in self._lazy:
            module_name, _, attribute = self._lazy[key].partition(":")
            self.register(key, getattr(import_module(module_name), attribute))
        if key not in self._items:
            raise ValueError(f"Unknown {self.kind} '{name}'. Available: {self.names()}")
        return self._items[key]

    def __contains__(self, name: str) -> bool:
        return self._normalize(name) in self._items

    def names(self) -> List[str]:
        """Registered and built-in names, sorted."""
        return sorted(set(self._items) | set(self._lazy))

    def clear(self) -> None:
        """Forget everything registered; built-ins come back on their next lookup."""
        self._items.clear()
