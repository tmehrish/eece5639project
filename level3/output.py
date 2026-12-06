from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def output_directory(output: str | Path) -> Iterator[Path]:
    """Reserve a fresh destination and publish its completed staging tree.

    Writers use the yielded directory, not the destination. References saved inside
    the tree must be relative, or explicitly name the final destination. A failed
    writer discards only its own staging tree and leaves the destination untouched.
    """
    destination = Path(output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_name(f".{destination.name}.level3.lock")
    try:
        with lock.open("x", encoding="utf-8"):
            pass
    except FileExistsError as exc:
        raise FileExistsError(f"output is already in use: {destination}; choose another output directory") from exc
    try:
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise FileExistsError(f"refusing to overwrite nonempty output {destination}")
        with TemporaryDirectory(prefix=f".{destination.name}.level3-", dir=destination.parent) as temporary:
            staging = Path(temporary)
            yield staging
            if destination.exists():
                if not destination.is_dir() or any(destination.iterdir()):
                    raise FileExistsError(f"refusing to overwrite nonempty output {destination}")
                destination.rmdir()
            staging.rename(destination)
    finally:
        lock.unlink()
