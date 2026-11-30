"""Keep peak memory low on small instances."""

import ctypes
import functools
import gc
import sys
import threading
from typing import Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

_HEAVY_WORK = threading.RLock()
_libc: Any = None
if sys.platform.startswith("linux"):
    try:
        _libc = ctypes.CDLL("libc.so.6")
    except OSError:
        _libc = None


def release_memory() -> None:
    """Collect garbage and hand freed heap pages back to the OS (glibc only)."""
    gc.collect()
    if _libc is not None and hasattr(_libc, "malloc_trim"):
        _libc.malloc_trim(0)


def heavy_work(func: F) -> F:
    """Run whole-dataset work one request at a time so peaks never stack up."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with _HEAVY_WORK:
            try:
                return func(*args, **kwargs)
            finally:
                release_memory()

    return wrapper  # type: ignore[return-value]
