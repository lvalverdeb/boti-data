"""
Lifecycle helpers shared by the ``LifecycleCore`` compositions in boti-data.
"""

from __future__ import annotations

from typing import Any, cast

__all__ = ["ResourceLoggerMixin"]


class ResourceLoggerMixin:
    """``logger`` is a plain attribute bound to a wrapped resource's logger.

    ``LifecycleCore``'s GC finalizer cannot evaluate a property at leak time
    (the leak warning would go to the ``boti.core.lifecycle`` module logger
    instead), so the logger is a plain attribute that the host rebinds with
    :meth:`bind_logger`: before ``LifecycleCore.__init__()`` runs, whenever
    the resource it reads from changes, and after unpickling. A boti
    ``Logger`` holds a ``threading.Event`` and cannot travel in a pickle; the
    resource rebuilds its own and ``__setstate__`` rebinds to it.

    Place this mixin before ``PicklableLifecycleCoreMixin`` and implement
    :meth:`_resource_logger`.
    """

    logger: Any

    def _resource_logger(self) -> Any:
        """The logger of the resource this object currently wraps."""
        raise NotImplementedError

    def bind_logger(self) -> None:
        self.logger = self._resource_logger()

    def __getstate__(self) -> dict[str, Any]:
        state = cast(dict[str, Any], super().__getstate__())
        state.pop("logger", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)  # type: ignore[misc]
        self.bind_logger()
