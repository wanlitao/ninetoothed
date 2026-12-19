import sys
from types import SimpleNamespace

import pytest

import ninetoothed.backends.materializers.triton as triton_materializer
import ninetoothed.compiler.runtime as runtime
from ninetoothed.ir import LaunchABI, LaunchBinding

_rebind_test_kernel = None
_pair_test_kernel = None
_tuned_kernel_a = None
_tuned_kernel_b = None


def _contiguous_stride(shape):
    result = []
    stride = 1

    for size in reversed(shape):
        result.append(stride)
        stride *= size

    return tuple(reversed(result))


class _FakeTensor:
    _counter = 0

    def __init__(
        self,
        shape,
        *,
        stride=None,
        dtype="float32",
        device="cuda:0",
        data_ptr=None,
        storage_offset=0,
    ):
        type(self)._counter += 1
        self.shape = tuple(shape)
        self._stride = tuple(
            stride if stride is not None else _contiguous_stride(shape)
        )
        self.dtype = dtype
        self.device = device
        self._data_ptr = (
            10000 * type(self)._counter if data_ptr is None else data_ptr
        )
        self._storage_offset = storage_offset

    def stride(self, dim=None):
        if dim is not None:
            return self._stride[dim]

        return self._stride

    def data_ptr(self):
        return self._data_ptr

    def storage_offset(self):
        return self._storage_offset

    def element_size(self):
        return 4

    def numel(self):
        result = 1

        for size in self.shape:
            result *= size

        return result


class _FakeScalarTensor:
    _counter = 0

    def __init__(self, value, *, dtype="int64", device="cuda:0"):
        type(self)._counter += 1
        self.value = value
        self.shape = ()
        self.dtype = dtype
        self.device = device
        self._data_ptr = 10000 * type(self)._counter

    def stride(self, dim=None):
        return ()

    def data_ptr(self):
        return self._data_ptr

    def storage_offset(self):
        return 0

    def element_size(self):
        return 8

    def numel(self):
        return 1

    def item(self):
        return self.value


class _RecordingKernel:
    def __init__(self):
        self.launches = []
        self.bound_grids = []

    def __getitem__(self, grid):
        self.bound_grids.append(grid)

        def launch(*args, **kwargs):
            self.launches.append((tuple(args), dict(kwargs), grid))

        return launch


def _rebind_generated_launch(value, size, _ninetoothed_num_warps=4):
    if size <= 0:
        raise ValueError("Size must be positive.")

    _rebind_test_kernel[(size,)](
        value,
        size,
        BLOCK=1,
        num_warps=_ninetoothed_num_warps,
    )

    return value


def _scalar_generated_launch(value, scale, _ninetoothed_num_warps=4):
    _rebind_test_kernel[(value.shape[0],)](
        value,
        scale,
        BLOCK=1,
        num_warps=_ninetoothed_num_warps,
    )

    return value


def _pair_generated_launch(value, output, _ninetoothed_num_warps=4):
    _pair_test_kernel[(output.shape[0],)](
        value,
        output,
        BLOCK=1,
        num_warps=_ninetoothed_num_warps,
    )

    return output


def _tuned_launch_a(value, output, _ninetoothed_num_warps=4):
    _tuned_kernel_a[(output.shape[0],)](
        value,
        output,
        BLOCK=1,
        num_warps=_ninetoothed_num_warps,
    )

    return output


def _tuned_launch_b(value, output, _ninetoothed_num_warps=4):
    _tuned_kernel_b[(output.shape[0],)](
        value,
        output,
        BLOCK=1,
        num_warps=_ninetoothed_num_warps,
    )

    return output


class _FakeTuner:
    def __init__(self, candidates, key_function, *, selected_index=None):
        self._funcs = tuple(candidates)
        self._best_func = {}
        self._key_function = key_function
        self._selected_index = selected_index
        self.calls = 0

    def _make_arg_key(self, args, kwargs):
        return self._key_function(args, kwargs)

    def __call__(self, *args, **kwargs):
        self.calls += 1

        for candidate in self._funcs:
            candidate(*args, **kwargs)

        key = self._make_arg_key(args, kwargs)
        selected = self._funcs[
            self._selected_index if self._selected_index is not None else 0
        ]
        self._best_func[key] = selected

        return selected(*args, **kwargs)


def _verified_direct_fixture(monkeypatch):
    kernel = _RecordingKernel()
    monkeypatch.setattr(sys.modules[__name__], "_rebind_test_kernel", kernel)
    counts = {"public": 0, "bound": 0}
    original_public = runtime._public_values
    original_bound = runtime._bound_values

    def public(*args, **kwargs):
        counts["public"] += 1

        return original_public(*args, **kwargs)

    def bound(*args, **kwargs):
        counts["bound"] += 1

        return original_bound(*args, **kwargs)

    monkeypatch.setattr(runtime, "_public_values", public)
    monkeypatch.setattr(runtime, "_bound_values", bound)
    abi = LaunchABI(
        public_args=("value",),
        kernel_args=(
            LaunchBinding(name="value", kind="tensor", source="value"),
            LaunchBinding(name="size", kind="shape", source="value", dim=0),
        ),
        outputs=("value",),
    )
    prepare = triton_materializer._triton_prepare_invocation(
        _rebind_generated_launch,
        kernel,
    )
    wrapped = runtime._runtime_wrapper(
        _rebind_generated_launch,
        abi,
        specs=(),
        prepare_invocation=prepare,
    )
    launch = runtime._verified_runtime_launch(wrapped)

    return launch, counts, kernel


def _scalar_direct_fixture(monkeypatch):
    kernel = _RecordingKernel()
    monkeypatch.setattr(sys.modules[__name__], "_rebind_test_kernel", kernel)
    counts = {"public": 0}
    original_public = runtime._public_values

    def public(*args, **kwargs):
        counts["public"] += 1

        return original_public(*args, **kwargs)

    monkeypatch.setattr(runtime, "_public_values", public)
    abi = LaunchABI(
        public_args=("value", "scale"),
        kernel_args=(
            LaunchBinding(name="value", kind="tensor", source="value"),
            LaunchBinding(name="scale", kind="constexpr", source="scale"),
        ),
        outputs=("value",),
    )
    prepare = triton_materializer._triton_prepare_invocation(
        _scalar_generated_launch,
        kernel,
    )
    wrapped = runtime._runtime_wrapper(
        _scalar_generated_launch,
        abi,
        specs=(),
        prepare_invocation=prepare,
    )
    launch = runtime._verified_runtime_launch(wrapped)

    return launch, counts, kernel


def _tuned_direct_fixture(monkeypatch, *, selected_index=0):
    kernel_a = _RecordingKernel()
    kernel_b = _RecordingKernel()
    monkeypatch.setattr(sys.modules[__name__], "_tuned_kernel_a", kernel_a)
    monkeypatch.setattr(sys.modules[__name__], "_tuned_kernel_b", kernel_b)
    abi = LaunchABI(
        public_args=("value", "output"),
        kernel_args=(
            LaunchBinding(
                name="value",
                kind="tensor",
                source="value",
                access="read",
            ),
            LaunchBinding(
                name="output",
                kind="tensor",
                source="output",
                access="write",
            ),
        ),
        outputs=("output",),
    )
    compilation = SimpleNamespace(
        launch_abi=abi,
        kernel=SimpleNamespace(tensors=()),
    )

    def candidate(function, kernel):
        prepare = triton_materializer._triton_prepare_invocation(function, kernel)

        return runtime._runtime_wrapper(
            function,
            abi,
            specs=(),
            prepare_invocation=prepare,
        )

    candidates = (
        candidate(_tuned_launch_a, kernel_a),
        candidate(_tuned_launch_b, kernel_b),
    )
    tuner = _FakeTuner(
        candidates,
        lambda args, kwargs: triton_materializer._triton_specialization_key(
            compilation,
            args,
            kwargs,
        ),
        selected_index=selected_index,
    )
    handle = SimpleNamespace(_selected_tuning_candidate=None)
    launch = triton_materializer._tuned_runtime_launch(
        tuner,
        dict(zip(candidates, ({"id": "first"}, {"id": "second"}))),
        handle,
        compilation,
    )

    return launch, tuner, handle, kernel_a, kernel_b


def test_verified_runtime_rebinds_new_tensor_without_repreparing(monkeypatch):
    launch, counts, kernel = _verified_direct_fixture(monkeypatch)
    first = _FakeTensor((4,))
    second = _FakeTensor((4,), data_ptr=777777, storage_offset=3)

    assert launch(first) is first
    assert launch(second) is second
    assert counts["public"] == 1
    assert counts["bound"] == 1
    assert kernel.launches[0][0][0] is first
    assert kernel.launches[1][0][0] is second
    assert kernel.launches[0][2] == (4,)
    assert kernel.launches[1][2] == (4,)


@pytest.mark.parametrize(
    ("field", "value", "expected_public_calls"),
    (
        ("shape", (4, 1), 2),
        ("_stride", (2,), 2),
        ("dtype", "float16", 2),
        ("device", "cuda:1", 2),
        ("_data_ptr", 123456789, 1),
        ("_storage_offset", 9, 1),
    ),
)
def test_verified_runtime_rebind_tracks_metadata_regardless_of_pointer(
    monkeypatch, field, value, expected_public_calls
):
    launch, counts, kernel = _verified_direct_fixture(monkeypatch)
    first = _FakeTensor((4,))
    second = _FakeTensor((4,))
    setattr(second, field, value)

    if field == "shape":
        second._stride = _contiguous_stride(value)

    assert launch(first) is first
    assert launch(second) is second
    assert counts["public"] == expected_public_calls
    assert kernel.launches[-1][0][0] is second


def test_verified_runtime_rebinds_scalar_tensor_and_checks_value(monkeypatch):
    launch, counts, kernel = _scalar_direct_fixture(monkeypatch)
    value = _FakeTensor((4,))
    first_scale = _FakeScalarTensor(2)
    second_scale = _FakeScalarTensor(2)

    assert launch(value, first_scale) is value
    assert launch(value, second_scale) is value
    assert counts["public"] == 1
    assert kernel.launches[0][0][1] == 2
    assert kernel.launches[1][0][1] == 2

    changed_scale = _FakeScalarTensor(3)

    assert launch(value, changed_scale) is value
    assert counts["public"] == 2
    assert kernel.launches[2][0][1] == 3


def test_verified_runtime_revalidates_bindings_on_rebind(monkeypatch):
    kernel = _RecordingKernel()
    monkeypatch.setattr(sys.modules[__name__], "_pair_test_kernel", kernel)
    validated = []

    def validate(public):
        validated.append((public["value"], public["output"]))

        if public["value"] is public["output"]:
            raise ValueError("Layout transfer storage overlaps.")

    abi = LaunchABI(
        public_args=("value", "output"),
        kernel_args=(
            LaunchBinding(name="value", kind="tensor", source="value"),
            LaunchBinding(name="output", kind="tensor", source="output"),
        ),
        outputs=("output",),
    )
    prepare = triton_materializer._triton_prepare_invocation(
        _pair_generated_launch,
        kernel,
    )
    wrapped = runtime._runtime_wrapper(
        _pair_generated_launch,
        abi,
        specs=(),
        prepare_invocation=prepare,
        validate_bindings=validate,
    )
    launch = runtime._verified_runtime_launch(wrapped)
    first_value = _FakeTensor((4,), data_ptr=1000)
    first_output = _FakeTensor((4,), data_ptr=2000)

    assert launch(first_value, first_output) is first_output
    assert len(validated) == 1

    second_value = _FakeTensor((4,), data_ptr=3000)
    second_output = _FakeTensor((4,), data_ptr=4000)

    assert launch(second_value, second_output) is second_output
    assert validated[-1] == (second_value, second_output)
    assert kernel.launches[-1][0] == (second_value, second_output)

    aliased = _FakeTensor((4,), data_ptr=5000)

    with pytest.raises(ValueError, match="overlaps"):
        launch(aliased, aliased)

    assert validated[-1] == (aliased, aliased)


def test_verified_runtime_does_not_reuse_non_triton_direct_plan(monkeypatch):
    captured = []
    prepared_values = []
    abi = LaunchABI(
        public_args=("value",),
        kernel_args=(LaunchBinding(name="value", kind="tensor", source="value"),),
        outputs=("value",),
    )

    def prepare_invocation(values, _static_values, _call_sources):
        prepared_values.append(values)

        def invoke(_current_values, _args, _kwargs):
            captured.append(values[0])

        invoke.requires_values = False

        return invoke

    wrapped = runtime._runtime_wrapper(
        lambda _value: None,
        abi,
        specs=(),
        prepare_invocation=prepare_invocation,
    )
    launch = runtime._verified_runtime_launch(wrapped)
    first = _FakeTensor((4,))
    second = _FakeTensor((4,))

    assert launch(first) is first
    assert launch(second) is second
    assert len(prepared_values) == 2
    assert captured == [first, second]


def test_triton_invocation_plan_rebindable_matches_requires_values(monkeypatch):
    kernel = _RecordingKernel()
    monkeypatch.setattr(sys.modules[__name__], "_rebind_test_kernel", kernel)
    prepare = triton_materializer._triton_prepare_invocation(
        _rebind_generated_launch,
        kernel,
    )
    literal_plan = prepare(("pointer", 4), ("pointer", 4), (None, None))
    value = _FakeTensor((4,))
    unbound_plan = prepare(
        (value, 4),
        (None, 4),
        (("positional", 0), None),
    )
    requires_values_plan = prepare((value, 4), None, None)

    assert literal_plan.rebindable
    assert unbound_plan.rebindable
    assert not unbound_plan.requires_values
    assert requires_values_plan.requires_values
    assert not requires_values_plan.rebindable


def test_tuned_runtime_rebinds_new_tensors_without_retuning(monkeypatch):
    launch, tuner, handle, kernel_a, kernel_b = _tuned_direct_fixture(
        monkeypatch,
        selected_index=1,
    )
    first_value = _FakeTensor((4,), data_ptr=1000)
    first_output = _FakeTensor((4,), data_ptr=2000)

    assert launch(first_value, first_output) is first_output
    assert tuner.calls == 1
    assert handle._selected_tuning_candidate == {"id": "second"}
    kernel_a.launches.clear()
    kernel_b.launches.clear()
    second_value = _FakeTensor((4,), data_ptr=7000, storage_offset=2)
    second_output = _FakeTensor((4,), data_ptr=9000, storage_offset=4)

    assert launch(second_value, second_output) is second_output
    assert tuner.calls == 1
    assert handle._selected_tuning_candidate == {"id": "second"}
    assert kernel_a.launches == []
    assert kernel_b.launches[-1][0] == (second_value, second_output)


def test_tuned_runtime_rebind_does_not_cross_alias_selection(monkeypatch):
    launch, tuner, handle, kernel_a, kernel_b = _tuned_direct_fixture(
        monkeypatch,
        selected_index=1,
    )
    first_value = _FakeTensor((4,), data_ptr=1000)
    first_output = _FakeTensor((4,), data_ptr=2000)

    assert launch(first_value, first_output) is first_output
    assert tuner.calls == 1
    assert handle._selected_tuning_candidate == {"id": "second"}
    kernel_a.launches.clear()
    kernel_b.launches.clear()
    aliased = _FakeTensor((4,), data_ptr=5000)

    assert launch(aliased, aliased) is aliased
    assert tuner.calls == 1
    assert handle._selected_tuning_candidate == {"id": "first"}
    assert kernel_b.launches == []
    assert kernel_a.launches[-1][0] == (aliased, aliased)

def test_verified_runtime_signature_hit_runs_dynamic_validator_only(monkeypatch):
    kernel = _RecordingKernel()
    monkeypatch.setattr(sys.modules[__name__], "_pair_test_kernel", kernel)
    static_calls = []
    dynamic_calls = []

    def validate_static(public):
        static_calls.append((public["value"], public["output"]))

    def validate_dynamic(public):
        dynamic_calls.append((public["value"], public["output"]))

        if public["value"] is public["output"]:
            raise ValueError("Dynamic overlap.")

    abi = LaunchABI(
        public_args=("value", "output"),
        kernel_args=(
            LaunchBinding(name="value", kind="tensor", source="value"),
            LaunchBinding(name="output", kind="tensor", source="output"),
        ),
        outputs=("output",),
    )
    prepare = triton_materializer._triton_prepare_invocation(
        _pair_generated_launch,
        kernel,
    )
    wrapped = runtime._runtime_wrapper(
        _pair_generated_launch,
        abi,
        specs=(),
        prepare_invocation=prepare,
        validate_bindings=validate_static,
        validate_dynamic=validate_dynamic,
    )
    launch = runtime._verified_runtime_launch(wrapped)
    first = (_FakeTensor((4,), data_ptr=1000), _FakeTensor((4,), data_ptr=2000))

    assert launch(*first) is first[1]
    assert len(static_calls) == 1
    assert dynamic_calls == []

    second = (_FakeTensor((4,), data_ptr=3000), _FakeTensor((4,), data_ptr=4000))

    assert launch(*second) is second[1]
    assert len(static_calls) == 1
    assert dynamic_calls == [second]
    assert kernel.launches[-1][0] == second

    aliased = _FakeTensor((4,), data_ptr=5000)

    with pytest.raises(ValueError, match="Dynamic overlap"):
        launch(aliased, aliased)

    assert len(static_calls) == 1
    assert dynamic_calls[-1] == (aliased, aliased)

    reshaped = (_FakeTensor((8,)), _FakeTensor((8,)))

    assert launch(*reshaped) is reshaped[1]
    assert len(static_calls) == 2
    assert len(dynamic_calls) == 2
    assert kernel.launches[-1][0] == reshaped


def test_runtime_signature_template_matches_verified_contract_digest():
    abi = LaunchABI(
        public_args=("value", "scale"),
        kernel_args=(
            LaunchBinding(name="value", kind="tensor", source="value"),
            LaunchBinding(name="scale", kind="constexpr", source="scale"),
        ),
        outputs=("value",),
    )
    template = runtime._RuntimeSignatureTemplate.from_abi(abi)
    value = _FakeTensor((4,))
    scale = _FakeScalarTensor(2)
    positional = template.signature((value, scale), {})
    keyword = template.signature((value,), {"scale": scale})

    assert positional is not None
    assert keyword is not None
    assert positional != keyword
    assert positional == template.signature(
        (_FakeTensor((4,), data_ptr=42), _FakeScalarTensor(2)),
        {},
    )
    assert positional != template.signature((value, _FakeScalarTensor(3)), {})
    assert template.signature((value, scale, 1), {}) is None

    guard = runtime._VerifiedRuntimeCall.from_call(abi, (value, scale), {})

    assert guard.signature((value, scale), {}) == positional


def test_tuned_runtime_signature_hit_skips_full_alias_signature(monkeypatch):
    calls = []
    original = triton_materializer._runtime_alias_signature

    def counting_alias_signature(abi, public):
        calls.append(public)

        return original(abi, public)

    monkeypatch.setattr(
        triton_materializer,
        "_runtime_alias_signature",
        counting_alias_signature,
    )
    launch, tuner, handle, kernel_a, kernel_b = _tuned_direct_fixture(
        monkeypatch,
        selected_index=1,
    )
    first_value = _FakeTensor((4,), data_ptr=1000)
    first_output = _FakeTensor((4,), data_ptr=2000)

    assert launch(first_value, first_output) is first_output
    assert len(calls) == 1
    assert tuner.calls == 1
    kernel_b.launches.clear()
    second_value = _FakeTensor((4,), data_ptr=7000, storage_offset=2)
    second_output = _FakeTensor((4,), data_ptr=9000, storage_offset=4)

    assert launch(second_value, second_output) is second_output
    assert len(calls) == 1
    assert tuner.calls == 1
    assert kernel_b.launches[-1][0] == (second_value, second_output)

    aliased = _FakeTensor((4,), data_ptr=11000)

    assert launch(aliased, aliased) is aliased
    assert len(calls) == 2
    assert tuner.calls == 1
    assert handle._selected_tuning_candidate == {"id": "first"}
    assert kernel_a.launches[-1][0] == (aliased, aliased)
