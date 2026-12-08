"""``LaunchLibrary`` maps its build from a memory file where the temporary directory is mounted ``noexec``, and a host
that maps no compiled library leaves the owner on its Python path."""

import ctypes
import logging
import os
from types import SimpleNamespace

import pytest

from halo.kernels import launch_library
from halo.kernels.launch_library import LaunchLibrary

_SIGNATURES = {"answer": (ctypes.c_int, [])}


def _source(directory, value):
    path = directory / f"answer_{value}.c"
    path.write_text(f"int answer(void) {{ return {value}; }}\n")
    return path


def test_a_noexec_temporary_directory_maps_each_library_from_its_own_memory_file(tmp_path, monkeypatch):
    statvfs = os.statvfs
    monkeypatch.setattr(
        launch_library.os, "statvfs", lambda path: SimpleNamespace(f_flag=statvfs(path).f_flag | os.ST_NOEXEC)
    )
    first = LaunchLibrary(_source(tmp_path, 1), _SIGNATURES).load()
    second = LaunchLibrary(_source(tmp_path, 2), _SIGNATURES).load()
    assert first._name.startswith("/proc/self/fd/") and second._name.startswith("/proc/self/fd/")
    # A memory file closed after the first load would hand its descriptor, and so its path, to the second.
    assert (first.answer(), second.answer()) == (1, 2)


def test_a_library_the_host_cannot_map_leaves_the_owner_on_its_python_path(tmp_path, monkeypatch, caplog):
    def refuse(name, *args, **kwargs):
        raise OSError(f"{name}: failed to map segment from shared object")

    monkeypatch.setattr(launch_library.ctypes, "CDLL", refuse)
    library = LaunchLibrary(_source(tmp_path, 3), _SIGNATURES)
    with caplog.at_level(logging.WARNING, logger=launch_library.__name__):
        assert library.load() is None
    assert "failed to map segment" in caplog.text and "Python path" in caplog.text
    assert not library._path.parent.exists()
    assert library.load() is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
