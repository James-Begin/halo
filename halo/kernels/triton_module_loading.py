"""Triton's compiled modules, its driver's utilities and each kernel's launcher, loaded from a memory file where the
Triton cache sits on a ``noexec`` mount. A read-only ``HF_HOME`` sends the cache to the temporary directory, which
``docker run --read-only --tmpfs /tmp`` mounts ``noexec``, and there the loader refuses to map a module."""

import importlib.machinery
import importlib.util
import os
from pathlib import Path
from types import ModuleType

import triton.runtime.build

_load_module_from_cache = triton.runtime.build._load_module_from_path

# Each copy's descriptor stays open: the loader hands back an already loaded module whose path matches, and a closed
# descriptor's number, and so its path, would go to the next copy.
_memory_files: list[int] = []


def _load_module(name: str, path: str) -> ModuleType:
    if not os.statvfs(os.path.dirname(path)).f_flag & os.ST_NOEXEC:
        return _load_module_from_cache(name, path)
    memory = os.memfd_create(os.path.basename(path))
    _memory_files.append(memory)
    with open(memory, "wb", closefd=False) as copy:
        copy.write(Path(path).read_bytes())
    origin = f"/proc/self/fd/{memory}"
    spec = importlib.util.spec_from_file_location(
        name, origin, loader=importlib.machinery.ExtensionFileLoader(name, origin)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def patch_triton_module_loading() -> None:
    """Triton loads each compiled module from a memory file where its cache directory is mounted ``noexec``, and from
    the cache elsewhere. Idempotent."""
    triton.runtime.build._load_module_from_path = _load_module
