"""Immutable, generation-numbered sidecar directories shared by every compiled component.

A sidecar is a group of interdependent files (role permutations, event frames, object frames,
action models, ...) that is only meaningful as a whole. Each save writes a complete new directory::

    <brain>/<component>/.tmp-<uuid>/      being written; invisible to readers
    <brain>/<component>/gen-<NNNNNN>/     complete, verified, and never modified again

Which generation is active is recorded only in the brain's ``manifest.json``. Replacing that one
file therefore publishes all files of a generation at once, and a crash anywhere before it leaves
the previous generation active. Brains written before generations existed keep their files directly
in ``<brain>/<component>/``; those are read in place and never modified.

Readers pin the generations of their manifest with a shared ``flock`` on each directory. The kernel
drops the lock when the reader goes away, however it dies, so the writer can tell which superseded
generations are still needed without any bookkeeping on disk.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import uuid
import weakref
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar, Protocol, Self

import numpy as np

from monty_lang.storage.metadata import StorageCorruptionError, fsync_file

try:
    import fcntl
except ImportError:  # no advisory locks: superseded generations are then simply kept
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_GENERATION = re.compile(r"gen-(\d{6,})")
_STAGING_PREFIX = ".tmp-"


class MappedTables:
    """Shared lifetime rules of a store whose tables are NumPy arrays, usually memory-mapped.

    ``close`` lets go of the tables but never unmaps them: a mapping lives exactly as long as the
    arrays that view it, so data already handed to a caller stays valid.
    """

    _tables: ClassVar[tuple[str, ...]] = ()
    read_only: bool = True
    closed: bool = False

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            for name in self._tables:
                setattr(self, name, np.array(getattr(self, name)[:0]))

    def _require_open(self) -> None:
        if self.closed:
            raise ValueError(f"This {type(self).__name__} is closed.")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class Sidecar(Protocol):
    """What a component must provide to be stored in generations."""

    read_only: bool

    @classmethod
    def exists(cls, directory: str | Path) -> bool: ...

    @classmethod
    def open(cls, directory: str | Path, *, verify_crc: bool = ...) -> Any: ...

    def save(self, directory: str | Path) -> Any: ...


class GenerationPin:
    """Keeps a set of generation directories from being collected until released or dropped."""

    def __init__(self, directories: Mapping[str, Path]) -> None:
        self._releases: list[Callable[[], object]] = []
        try:
            for name, directory in directories.items():
                self._pin(name, directory)
        except BaseException:
            self.release()
            raise

    def _pin(self, name: str, directory: Path) -> None:
        try:
            fd = os.open(directory, os.O_RDONLY)
        except FileNotFoundError as exc:
            raise StorageCorruptionError(f"Missing {name} generation '{directory}'.") from exc
        except PermissionError:
            if fcntl is None:  # platforms that cannot open directories never collect either
                return
            raise
        self._releases.append(weakref.finalize(self, os.close, fd))
        if fcntl is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_SH)
            except OSError:
                logger.debug("No advisory locks for '%s'", directory)
        if not directory.is_dir():  # collected between reading the manifest and locking
            raise StorageCorruptionError(f"Missing {name} generation '{directory}'.")

    def release(self) -> None:
        for release in self._releases:
            release()
        self._releases.clear()


class SidecarGenerations:
    """Writes, finds, pins, and collects the generation directories below one brain directory."""

    def __init__(self, root: Path, *, sync: bool) -> None:
        self.root = root
        self.sync = sync

    def locate(self, name: str, generation: str | None, kind: type[Sidecar]) -> Path | None:
        """Directory of a component: its generation, else legacy flat files, else ``None``."""
        flat = self.root / name
        if generation is not None:
            return flat / generation
        return flat if kind.exists(flat) else None

    def write(
        self,
        name: str,
        save: Callable[[Path], object],
        kind: type[Sidecar],
        *,
        after: str | None = None,
        fault_hook: Callable[[str], None] = lambda step: None,
    ) -> str:
        """Write one complete, verified, durable generation and return its name.

        Nothing refers to it until the caller publishes a manifest that does. Numbers only grow,
        also past ``after``, so a name never stands for two different contents.
        """
        parent = self.root / name
        parent.mkdir(parents=True, exist_ok=True)
        staging = parent / f"{_STAGING_PREFIX}{uuid.uuid4().hex}"
        staging.mkdir()
        try:
            save(staging)
            if self.sync:
                for path in (*staging.rglob("*"), staging):
                    fsync_file(path)
            kind.open(staging, verify_crc=True)
            fault_hook("sidecar_staged")
            taken = [_number(entry.name) for entry in parent.iterdir()]
            generation = f"gen-{max([*taken, _number(after or '')]) + 1:06d}"
            os.rename(staging, parent / generation)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        if self.sync:
            fsync_file(parent)
        fault_hook("sidecar_renamed")
        return generation

    def pin(self, generations: Mapping[str, str]) -> GenerationPin:
        return GenerationPin({name: self.root / name / gen for name, gen in generations.items()})

    def collect(self, name: str, keep: str | None) -> None:
        """Delete staging leftovers and every generation except ``keep`` that no reader pins.

        Only the single writer may call this, so a staging directory found here is abandoned.
        Legacy flat files are not touched.
        """
        parent = self.root / name
        if not parent.is_dir():
            return
        for entry in list(parent.iterdir()):
            if entry.name.startswith(_STAGING_PREFIX):
                shutil.rmtree(entry, ignore_errors=True)
            elif entry.name != keep and _number(entry.name):
                self._remove_unpinned(entry)

    @staticmethod
    def _remove_unpinned(directory: Path) -> None:
        if fcntl is None:
            return
        try:
            fd = os.open(directory, os.O_RDONLY)
        except OSError:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            logger.debug("Keeping '%s': a reader still uses it", directory)
        else:
            shutil.rmtree(directory, ignore_errors=True)
        finally:
            os.close(fd)


def _number(name: str) -> int:
    """The number of a generation directory; 0 for any other name."""
    match = _GENERATION.fullmatch(name)
    return int(match[1]) if match else 0


def copy_flat_files(source: Path, target: Path) -> None:
    """Copy a legacy flat component. Copied, not linked, because flat files are not immutable."""
    for entry in source.iterdir():
        if entry.is_file() and entry.suffix != ".tmp":
            shutil.copyfile(entry, target / entry.name)


__all__ = ["GenerationPin", "MappedTables", "Sidecar", "SidecarGenerations", "copy_flat_files"]
