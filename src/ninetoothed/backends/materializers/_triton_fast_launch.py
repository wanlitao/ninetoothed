"""Low-level Triton launch shortcuts for prepared runtime invocation plans."""

import sys

_SUPPORTED_TRITON_VERSION_PREFIX = "3.2"


class TritonFastLauncher:
    """Invoke a compiled Triton kernel without the Python JIT dispatch path."""

    __slots__ = ("_compiled_cls", "_invoke")

    def __init__(self, invoke, compiled_cls):
        self._invoke = invoke
        self._compiled_cls = compiled_cls

    def hooks_active(self):
        return (
            getattr(self._compiled_cls, "launch_enter_hook", None) is not None
            or getattr(self._compiled_cls, "launch_exit_hook", None) is not None
        )

    def invoke(self, args, kwargs):
        return self._invoke(args, kwargs)


def _load_active_triton_driver():
    triton = sys.modules.get("triton")

    if triton is None:
        try:
            import triton
        except Exception:  # noqa: BLE001
            return None

    version = str(getattr(triton, "__version__", ""))

    if not version.startswith(_SUPPORTED_TRITON_VERSION_PREFIX):
        return None

    try:
        from triton.runtime.driver import driver
    except Exception:  # noqa: BLE001
        return None

    active = getattr(driver, "active", None)

    if active is None:
        return None

    if not callable(getattr(active, "get_current_device", None)) or not callable(
        getattr(active, "get_current_stream", None)
    ):
        return None

    return active


def _is_compiled_kernel(candidate):
    if candidate is None:
        return False

    try:
        if not callable(getattr(candidate, "run", None)):
            return False

        return all(
            hasattr(candidate, attribute)
            for attribute in ("function", "packed_metadata", "src")
        )
    except Exception:  # noqa: BLE001
        return False


def _normalize_grid(grid):
    if isinstance(grid, int) and not isinstance(grid, bool):
        return (grid, 1, 1)

    if isinstance(grid, (tuple, list)) and 1 <= len(grid) <= 3:
        try:
            values = tuple(int(value) for value in grid)
        except (TypeError, ValueError):
            return None

        if len(values) == 1:
            return (values[0], 1, 1)

        if len(values) == 2:
            return (values[0], values[1], 1)

        return values

    return None


def _build_fast_invoke(
    launcher,
    grid_values,
    active_driver,
    function,
    packed_metadata,
    slots,
):
    namespace = {
        "_launcher": launcher,
        "_grid_0": grid_values[0],
        "_grid_1": grid_values[1],
        "_grid_2": grid_values[2],
        "_driver": active_driver,
        "_function": function,
        "_packed_metadata": packed_metadata,
    }
    expressions = []

    for index, slot in enumerate(slots):
        kind = slot[0]

        if kind == "positional":
            expressions.append(f"_args[{slot[1]!r}]")
        elif kind == "keyword":
            expressions.append(f"_kwargs[{slot[1]!r}]")
        else:
            name = f"_literal_{index}"
            namespace[name] = slot[1]
            expressions.append(name)

    arguments = ", ".join(
        part
        for part in (
            "_grid_0",
            "_grid_1",
            "_grid_2",
            "_stream",
            "_function",
            "_packed_metadata",
            "None",
            "None",
            "None",
            ", ".join(expressions),
        )
        if part
    )
    source = (
        "def invoke(_args, _kwargs):\n"
        "    _device = _driver.get_current_device()\n"
        "    _stream = _driver.get_current_stream(_device)\n"
        f"    _launcher({arguments})\n"
    )
    exec(compile(source, "<ninetoothed-triton-fast-launch>", "exec"), namespace)

    return namespace["invoke"]


def try_build_fast_launcher(
    jit_kernel,
    grid,
    positional_slots,
    keyword_slots,
    compiled_kernel,
):
    """Build a direct launcher when the runtime and kernel layout are supported."""

    if jit_kernel is None or not _is_compiled_kernel(compiled_kernel):
        return None

    if getattr(jit_kernel, "pre_run_hooks", ()):
        return None

    active_driver = _load_active_triton_driver()

    if active_driver is None:
        return None

    try:
        grid_values = _normalize_grid(grid)

        if grid_values is None:
            return None

        arg_names = tuple(getattr(jit_kernel, "arg_names", ()))
        constexpr_indices = getattr(jit_kernel, "constexprs", None)

        if not arg_names or constexpr_indices is None:
            return None

        if len(positional_slots) > len(arg_names):
            return None

        constexpr_set = {int(index) for index in constexpr_indices}
        keyword_by_name = dict(keyword_slots)
        slots = []

        for index, name in enumerate(arg_names):
            if index in constexpr_set:
                continue

            if index < len(positional_slots):
                slot = positional_slots[index]
            else:
                slot = keyword_by_name.get(name)

                if slot is None:
                    return None

            if not isinstance(slot, tuple) or not slot:
                return None

            if slot[0] not in {"positional", "keyword", "literal"}:
                return None

            slots.append(slot)

        compiled_cls = type(compiled_kernel)

        if (
            getattr(compiled_cls, "launch_enter_hook", None) is not None
            or getattr(compiled_cls, "launch_exit_hook", None) is not None
        ):
            return None

        launcher = getattr(compiled_kernel, "run", None)
        function = getattr(compiled_kernel, "function", None)

        if not callable(launcher) or function is None:
            return None

        packed_metadata = getattr(compiled_kernel, "packed_metadata", None)
        invoke = _build_fast_invoke(
            launcher,
            grid_values,
            active_driver,
            function,
            packed_metadata,
            tuple(slots),
        )
    except Exception:  # noqa: BLE001
        return None

    return TritonFastLauncher(invoke, compiled_cls)
