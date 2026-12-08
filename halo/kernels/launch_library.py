"""C sources compiled once per launch: the compiler starts in the background when the owner imports, writing into a fresh
temporary directory so no launch reuses another's library, and the library loads through ctypes on first use."""

from __future__ import annotations

import atexit
import ctypes
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_FLAGS = ("-O3", "-march=native", "-shared", "-fPIC")  # built and run on the same host
_GENERATE_AND_COMPILE = (
    "import os, runpy, sys; script, out, *gcc = sys.argv[1:]; "
    "sys.argv = [script, out]; runpy.run_path(script, run_name='__main__'); os.execv(gcc[0], gcc)"
)


def _map_library(path: Path) -> tuple[ctypes.CDLL, int | None]:
    """The library at ``path`` through ctypes, and the memory file it maps from when ``path`` sits on a ``noexec``
    mount, such as the tmpfs ``/tmp`` of ``docker run --read-only --tmpfs /tmp``, where the loader refuses to map it.
    The memory file stays open: the loader hands back an already loaded library whose path matches."""
    if not os.statvfs(path.parent).f_flag & os.ST_NOEXEC:
        return ctypes.CDLL(str(path)), None
    memory = os.memfd_create(path.name)
    try:
        with open(memory, "wb", closefd=False) as copy:
            copy.write(path.read_bytes())
        return ctypes.CDLL(f"/proc/self/fd/{memory}"), memory
    except OSError:
        os.close(memory)
        raise


class LaunchLibrary:
    """``source`` compiling from construction. ``load`` returns it with ``signatures`` (name -> restype, argtypes) set,
    or ``None`` when no C compiler is on PATH or the host maps no compiled library, so the owner keeps its Python path;
    a failed compile raises."""

    def __init__(
        self,
        source: Path,
        signatures: dict[str, tuple[Any, list[Any]]],
        *,
        header: tuple[str, Path] | None = None,
    ) -> None:
        self._source = source
        self._signatures = signatures
        self._lock = threading.Lock()
        self._library: ctypes.CDLL | None = None
        self._memory: int | None = None
        self._process: subprocess.Popen | None = None
        self._path: Path | None = None
        compiler = shutil.which("gcc") or shutil.which("cc")
        if compiler is None:
            logger.warning(f"No C compiler on PATH: {source.name} is not built, and its owner keeps its Python path.")
            return
        self._path = Path(tempfile.mkdtemp(prefix="halo-launch-library-")) / f"{source.stem}.so"
        if header is None:
            command = [compiler, *_FLAGS, "-o", str(self._path), str(source), "-lpthread"]
        else:
            name, script = header
            include = self._path.parent / name
            gcc = [compiler, *_FLAGS, "-I", str(self._path.parent), "-o", str(self._path), str(source), "-lpthread"]
            command = [sys.executable, "-c", _GENERATE_AND_COMPILE, str(script), str(include), *gcc]
        self._process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        atexit.register(self._cleanup)

    def _cleanup(self) -> None:
        with self._lock:
            proc = self._process
            path = self._path
            if proc is not None:
                self._process = None
                try:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=2)
                except Exception:
                    proc.kill()
                    proc.wait()
                finally:
                    if proc.stderr is not None:
                        proc.stderr.close()
            if path is not None and path.parent.exists():
                shutil.rmtree(path.parent, ignore_errors=True)

    def load(self) -> ctypes.CDLL | None:
        with self._lock:
            if self._process is not None:
                try:
                    _, errors = self._process.communicate()
                    if self._process.returncode:
                        raise RuntimeError(
                            f"Compiling {self._source.name} failed ({self._process.returncode}): {errors.decode()[-2000:]}"
                        )
                    library, self._memory = _map_library(self._path)
                except OSError as error:
                    logger.warning(f"Loading {self._source.name} failed ({error}): its owner keeps its Python path.")
                    library = None
                finally:
                    if self._path is not None:
                        shutil.rmtree(self._path.parent, ignore_errors=True)
                    self._process = None
                if library is not None:
                    for name, (restype, argtypes) in self._signatures.items():
                        function = getattr(library, name)
                        function.restype = restype
                        function.argtypes = argtypes
                self._library = library
            return self._library
