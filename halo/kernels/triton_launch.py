"""Triton kernels launched past ``JITFunction.run`` once a call's specialization has compiled. Triton's own path binds,
specializes and hashes every argument on each launch, about 7 us of host time over the 4 us launch itself, which a
host-bound step pays on thousands of small kernels."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from triton import knobs
from triton.runtime import driver

_INT32_MIN, _INT32_END, _UINT64_START = -(2**31), 2**31, 2**63
# Arguments Triton specializes on their value alone, which hash by value.
_VALUE_ARGS = (type(None), bool, str, torch.dtype, tl.dtype, tl.constexpr)


class _UncachedArgument(TypeError):
    """An argument whose specialization the key cannot read, such as a tensor descriptor."""


def _other_key(arg):
    if isinstance(arg, torch.Tensor):
        return arg.dtype, (arg.data_ptr() & 15) == 0
    if isinstance(arg, _VALUE_ARGS):
        return arg
    if isinstance(arg, int):
        return int, arg == 1, (arg & 15) == 0, _INT32_MIN <= arg < _INT32_END, arg < _UINT64_START
    if isinstance(arg, float):
        return float
    if isinstance(arg, tuple):
        return tuple, *_key(arg, [False] * len(arg))
    raise _UncachedArgument(type(arg).__name__)


def _key(args, constexprs) -> tuple:
    """At least what Triton specializes each argument on: a constexpr's value, a tensor's dtype and 16-byte alignment,
    an int's width, whether it is 1 and whether 16 divides it."""
    return tuple(
        [
            arg
            if constexpr
            else (arg.dtype, (arg.data_ptr() & 15) == 0)
            if type(arg) is torch.Tensor
            else (arg == 1, (arg & 15) == 0, _INT32_MIN <= arg < _INT32_END, arg < _UINT64_START)
            if type(arg) is int
            else float
            if type(arg) is float
            else _other_key(arg)
            for arg, constexpr in zip(args, constexprs, strict=False)
        ]
    )


class _Launch:
    """One compiled specialization and, for each parameter past the call's positional arguments, its keyword or its
    default: ``(True, name)`` or ``(False, value)``."""

    __slots__ = ("kernel", "names", "tail")

    def __init__(self, kernel, names: tuple[str, ...], tail: tuple[tuple[bool, object], ...]):
        self.kernel = kernel
        self.names = names
        self.tail = tail


class CachedLaunchKernel:
    """``fn[grid](*args, **kwargs)`` as Triton runs it, compiling through ``fn`` on a call whose argument key it has
    not seen and launching the compiled kernel directly after. Every other attribute is ``fn``'s."""

    def __init__(self, fn: triton.runtime.JITFunction):
        self.fn = fn
        # Per device, the launches planned against one of Triton's per-device caches, dropped with it.
        self._launches: dict[int, tuple[object, dict[tuple, _Launch]]] = {}
        self._constexprs = [param.is_constexpr for param in fn.params]
        # Keywords past the parameters are launch options such as num_warps, which select a binary by value too.
        self._runtime_names = {param.name for param in fn.params if not param.is_constexpr}

    def __getattr__(self, name):
        return getattr(self.fn, name)

    def __getitem__(self, grid):
        return functools.partial(self._run, grid)

    def _run(self, grid, *args, **kwargs):
        # A pre-run hook or a stage-inspection pipeline runs inside Triton's launch path, so either takes that path.
        if torch.compiler.is_compiling() or self.fn.pre_run_hooks or knobs.runtime.add_stages_inspection_hook:
            return self.fn[grid](*args, **kwargs)
        device = torch.cuda.current_device()
        try:
            key = (
                _key(args, self._constexprs),
                *kwargs,
                _key(kwargs.values(), [name not in self._runtime_names for name in kwargs]),
            )
            launch = self._device_launches(device).get(key)
        except (_UncachedArgument, TypeError):  # TypeError: an unhashable constexpr
            return self.fn[grid](*args, **kwargs)
        if launch is None:
            kernel = self.fn[grid](*args, **kwargs)
            if kernel is not None:
                self._device_launches(device)[key] = self._plan(kernel, device, args, kwargs)
            return kernel
        values = (
            (*args, *[kwargs[item] if keyword else item for keyword, item in launch.tail]) if launch.tail else args
        )
        if callable(grid):
            grid = grid(dict(zip(launch.names, values, strict=True)))
        stream = driver.active.get_current_stream(device)
        kernel = launch.kernel
        enter, exit_ = knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook
        # Triton's hook chains are never None, so its launcher builds launch metadata and calls both into Python on
        # every launch; empty chains run nothing, and None skips that.
        if not (enter is None or enter.calls or exit_ is None or exit_.calls):
            enter = exit_ = None
        kernel.run(
            grid[0],
            grid[1] if len(grid) > 1 else 1,
            grid[2] if len(grid) > 2 else 1,
            stream,
            kernel.function,
            kernel.packed_metadata,
            None if enter is None else kernel.launch_metadata(grid, stream, *values),
            enter,
            exit_,
            *values,
        )
        return kernel

    def _device_launches(self, device: int) -> dict[tuple, _Launch]:
        """The launches still backed by Triton's cache: a cleared one compiles again, and so does this."""
        caches = self.fn.device_caches.get(device)
        held = self._launches.get(device)
        if held is None or held[0] is not caches:
            held = self._launches[device] = (caches, {})
        return held[1]

    def _plan(self, kernel, device: int, args: tuple, kwargs: dict) -> _Launch:
        binder = self.fn.device_caches[device][4]
        bound, _, _ = binder(*args, **kwargs)
        # Positional arguments bind the leading parameters in order.
        tail = tuple(
            (name in kwargs, name if name in kwargs else value) for name, value in list(bound.items())[len(args) :]
        )
        return _Launch(kernel, tuple(bound), tail)


def cached_launch(fn: triton.runtime.JITFunction) -> CachedLaunchKernel:
    return CachedLaunchKernel(fn)
