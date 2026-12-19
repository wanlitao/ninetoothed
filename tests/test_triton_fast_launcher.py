import sys
import types
from types import SimpleNamespace

import pytest

import ninetoothed.backends.materializers.triton as triton_materializer
import ninetoothed.compiler.runtime as runtime
from ninetoothed.backends.materializers._triton_fast_launch import (
    try_build_fast_launcher,
)
from ninetoothed.ir import LaunchABI, LaunchBinding

_fake_fast_kernel = None


def _fast_generated_launch(x, out, _ninetoothed_num_warps=4):
    _fake_fast_kernel[(x.shape[0],)](
        x,
        out,
        BLOCK=1,
        num_warps=_ninetoothed_num_warps,
    )

    return out


class _FakeTensor:
    def __init__(self, shape, *, data_ptr=1000):
        self.shape = tuple(shape)
        self.dtype = "float32"
        self.device = "cuda:0"
        self._data_ptr = data_ptr

    def stride(self):
        result = []
        stride = 1

        for size in reversed(self.shape):
            result.append(stride)
            stride *= size

        return tuple(reversed(result))

    def data_ptr(self):
        return self._data_ptr

    def storage_offset(self):
        return 0


class _FakeCompiledKernel:
    launch_enter_hook = None
    launch_exit_hook = None

    def __init__(self):
        self.calls = []
        self.fail_next = False
        self.function = 12345
        self.packed_metadata = b"metadata"
        self.src = object()

    def run(self, *args):
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("Fast launch failed.")

        self.calls.append(args)

        return "kernel-finished"


class _FakeJitKernel:
    arg_names = ("x", "out", "BLOCK")
    constexprs = (2,)
    pre_run_hooks = ()

    def __init__(self):
        self.runner_calls = []
        self.compiled = _FakeCompiledKernel()

    def __getitem__(self, grid):
        def runner(*args, **kwargs):
            self.runner_calls.append((grid, args, kwargs))

            return self.compiled

        return runner


def _install_fake_triton(monkeypatch, *, version="3.2.0", stream=777):
    class Driver:
        def get_current_device(self):
            return 0

        def get_current_stream(self, device):
            del device

            return stream

    triton_module = types.ModuleType("triton")
    triton_module.__path__ = []
    triton_module.__version__ = version
    runtime_module = types.ModuleType("triton.runtime")
    runtime_module.__path__ = []
    driver_module = types.ModuleType("triton.runtime.driver")
    driver_module.driver = SimpleNamespace(active=Driver())
    runtime_module.driver = driver_module
    triton_module.runtime = runtime_module
    monkeypatch.setitem(sys.modules, "triton", triton_module)
    monkeypatch.setitem(sys.modules, "triton.runtime", runtime_module)
    monkeypatch.setitem(sys.modules, "triton.runtime.driver", driver_module)


def _build_launch(monkeypatch):
    kernel = _FakeJitKernel()
    monkeypatch.setattr(sys.modules[__name__], "_fake_fast_kernel", kernel)
    abi = LaunchABI(
        public_args=("x", "out"),
        kernel_args=(
            LaunchBinding(name="x", kind="tensor", source="x"),
            LaunchBinding(name="out", kind="tensor", source="out"),
        ),
        outputs=("out",),
    )
    prepare = triton_materializer._triton_prepare_invocation(
        _fast_generated_launch,
        kernel,
    )
    wrapped = runtime._runtime_wrapper(
        _fast_generated_launch,
        abi,
        specs=(),
        prepare_invocation=prepare,
    )

    return runtime._verified_runtime_launch(wrapped), kernel


def test_prepared_invocation_uses_fast_launcher_after_first_call(monkeypatch):
    _install_fake_triton(monkeypatch)
    launch, kernel = _build_launch(monkeypatch)
    x1 = _FakeTensor((4,), data_ptr=1000)
    out1 = _FakeTensor((4,), data_ptr=2000)

    assert launch(x1, out1) is out1
    assert len(kernel.runner_calls) == 1
    assert kernel.compiled.calls == []

    x2 = _FakeTensor((4,), data_ptr=3000)
    out2 = _FakeTensor((4,), data_ptr=4000)

    assert launch(x2, out2) is out2
    assert len(kernel.runner_calls) == 1
    assert kernel.compiled.calls == [
        (4, 1, 1, 777, 12345, b"metadata", None, None, None, x2, out2)
    ]


def test_fast_launcher_falls_back_when_launch_hooks_are_active(monkeypatch):
    _install_fake_triton(monkeypatch)
    launch, kernel = _build_launch(monkeypatch)
    x1 = _FakeTensor((4,), data_ptr=1000)
    out1 = _FakeTensor((4,), data_ptr=2000)

    assert launch(x1, out1) is out1

    monkeypatch.setattr(
        _FakeCompiledKernel,
        "launch_enter_hook",
        staticmethod(lambda metadata: None),
    )
    x2 = _FakeTensor((4,), data_ptr=3000)
    out2 = _FakeTensor((4,), data_ptr=4000)

    assert launch(x2, out2) is out2
    assert len(kernel.runner_calls) == 2
    assert kernel.compiled.calls == []

    monkeypatch.setattr(_FakeCompiledKernel, "launch_enter_hook", None)
    x3 = _FakeTensor((4,), data_ptr=5000)
    out3 = _FakeTensor((4,), data_ptr=6000)

    assert launch(x3, out3) is out3
    assert len(kernel.runner_calls) == 2
    assert kernel.compiled.calls == [
        (4, 1, 1, 777, 12345, b"metadata", None, None, None, x3, out3)
    ]


def test_fast_launcher_failure_falls_back_and_disables_launcher(monkeypatch):
    _install_fake_triton(monkeypatch)
    launch, kernel = _build_launch(monkeypatch)
    x1 = _FakeTensor((4,), data_ptr=1000)
    out1 = _FakeTensor((4,), data_ptr=2000)

    assert launch(x1, out1) is out1
    kernel.compiled.fail_next = True
    x2 = _FakeTensor((4,), data_ptr=3000)
    out2 = _FakeTensor((4,), data_ptr=4000)

    assert launch(x2, out2) is out2
    assert len(kernel.runner_calls) == 2
    assert kernel.compiled.calls == []

    x3 = _FakeTensor((4,), data_ptr=5000)
    out3 = _FakeTensor((4,), data_ptr=6000)

    assert launch(x3, out3) is out3
    assert len(kernel.runner_calls) == 3
    assert kernel.compiled.calls == []


def test_fast_launcher_requires_supported_triton_version(monkeypatch):
    _install_fake_triton(monkeypatch, version="3.1.0")
    launch, kernel = _build_launch(monkeypatch)
    x1 = _FakeTensor((4,), data_ptr=1000)
    out1 = _FakeTensor((4,), data_ptr=2000)

    assert launch(x1, out1) is out1

    x2 = _FakeTensor((4,), data_ptr=3000)
    out2 = _FakeTensor((4,), data_ptr=4000)

    assert launch(x2, out2) is out2
    assert len(kernel.runner_calls) == 2
    assert kernel.compiled.calls == []


def test_try_build_fast_launcher_validates_kernel_metadata(monkeypatch):
    _install_fake_triton(monkeypatch)
    kernel = _FakeJitKernel()
    compiled = _FakeCompiledKernel()
    positional = (("positional", 0), ("positional", 1))
    keyword = (("BLOCK", ("literal", 1)), ("num_warps", ("literal", 4)))
    launcher = try_build_fast_launcher(
        kernel,
        (4,),
        positional,
        keyword,
        compiled,
    )

    assert launcher is not None

    missing_kernel = SimpleNamespace(pre_run_hooks=())
    assert (
        try_build_fast_launcher(
            missing_kernel,
            (4,),
            positional,
            keyword,
            compiled,
        )
        is None
    )
    assert (
        try_build_fast_launcher(
            kernel,
            (4,),
            (("positional", 0),),
            keyword,
            compiled,
        )
        is None
    )
    assert (
        try_build_fast_launcher(
            kernel,
            (4,),
            positional,
            keyword,
            None,
        )
        is None
    )
    x = _FakeTensor((4,))
    out = _FakeTensor((4,))
    launcher.invoke((x, out), {})
    assert compiled.calls[-1] == (
        4,
        1,
        1,
        777,
        12345,
        b"metadata",
        None,
        None,
        None,
        x,
        out,
    )
