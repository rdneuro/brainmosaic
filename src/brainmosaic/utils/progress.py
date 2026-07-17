"""Rich progress-bar helpers with a silent fallback.

Use :func:`progress_bar` as a context manager yielding an ``advance`` callable::

    with progress_bar("Computing HKS", total=n_subjects) as advance:
        for s in subjects:
            ...
            advance()
"""
from __future__ import annotations
import contextlib
from typing import Callable, Iterable, Iterator, Optional, TypeVar

T = TypeVar("T")


@contextlib.contextmanager
def progress_bar(description: str, total: Optional[int] = None,
                 disable: bool = False) -> Iterator[Callable[[int], None]]:
    """Context manager yielding an ``advance(step=1)`` callable.

    Falls back to a no-op if ``rich`` is unavailable or ``disable`` is True.
    """
    if disable:
        yield lambda step=1: None
        return
    try:
        from rich.progress import (
            Progress, SpinnerColumn, BarColumn, TextColumn,
            TimeElapsedColumn, TimeRemainingColumn, MofNCompleteColumn,
        )
    except Exception:  # pragma: no cover
        yield lambda step=1: None
        return

    columns = [
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    ]
    with Progress(*columns, transient=False) as progress:
        task = progress.add_task(description, total=total)

        def advance(step: int = 1) -> None:
            progress.update(task, advance=step)

        yield advance


def track(iterable: Iterable[T], description: str = "Working",
          total: Optional[int] = None, disable: bool = False) -> Iterator[T]:
    """Thin wrapper around ``rich.progress.track`` with a plain fallback."""
    if disable:
        yield from iterable
        return
    try:
        from rich.progress import track as _rich_track
        yield from _rich_track(iterable, description=description, total=total)
    except Exception:  # pragma: no cover
        yield from iterable
