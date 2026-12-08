"""Triton loads each compiled module from a memory file where its cache directory is mounted ``noexec`` and from the
cache elsewhere, and a training run's setup turns that on before anything compiles."""

import ast
import inspect
import os
from types import SimpleNamespace

import pytest
import triton.runtime.build

from halo.entrypoints.run_setup import configure_training_run
from halo.kernels import triton_module_loading
from halo.kernels.triton_module_loading import patch_triton_module_loading

_SOURCE = """#include <Python.h>
static PyObject *answer(PyObject *self, PyObject *args) {{ return PyLong_FromLong({value}); }}
static PyMethodDef methods[] = {{{{"answer", answer, METH_NOARGS, NULL}}, {{NULL, NULL, 0, NULL}}}};
static struct PyModuleDef module = {{PyModuleDef_HEAD_INIT, "halo_probe", NULL, -1, methods}};
PyMODINIT_FUNC PyInit_halo_probe(void) {{ return PyModule_Create(&module); }}
"""


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A Triton cache of the test's own, and Triton's loader put back after the test."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(triton.runtime.build, "_load_module_from_path", triton.runtime.build._load_module_from_path)
    patch_triton_module_loading()
    return tmp_path / "cache"


def test_a_noexec_cache_loads_each_module_from_its_own_memory_file(cache, monkeypatch):
    statvfs = os.statvfs
    monkeypatch.setattr(
        triton_module_loading.os, "statvfs", lambda path: SimpleNamespace(f_flag=statvfs(path).f_flag | os.ST_NOEXEC)
    )
    first = triton.runtime.build.compile_module_from_src(_SOURCE.format(value=1), "halo_probe")
    second = triton.runtime.build.compile_module_from_src(_SOURCE.format(value=2), "halo_probe")
    assert first.__file__.startswith("/proc/self/fd/") and second.__file__.startswith("/proc/self/fd/")
    # A memory file closed after the first load would hand its descriptor, and so its path, to the second.
    assert (first.answer(), second.answer()) == (1, 2)


def test_an_executable_cache_keeps_loading_from_the_cache(cache):
    module = triton.runtime.build.compile_module_from_src(_SOURCE.format(value=3), "halo_probe")
    assert module.__file__.startswith(str(cache)) and module.answer() == 3


def test_the_run_setup_turns_it_on_before_anything_can_compile():
    calls = {
        node.func.id
        for node in ast.walk(ast.parse(inspect.getsource(configure_training_run)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "patch_triton_module_loading" in calls, f"configure_training_run calls {sorted(calls)}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
