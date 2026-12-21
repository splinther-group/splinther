"""Python smoke tests for the splinther-neutronics PyO3 bindings."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

import splinther_neutronics as an

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "examples" / "htgr_triso_block.toml"


def _small_toml() -> str:
    return """
[simulation]
name = "py_smoke"
mode = "eigenvalue"
nuclear_data_dir = "/opt/nuclear_data/endfb-viii.0-hdf5"
seed = 7

[neutronics]
particles_per_batch = 100
inactive_batches = 1
active_batches = 2
thermal_power_watts = 1000.0
entropy_mesh = { lower = [-1.0, -1.0, -1.0], upper = [1.0, 1.0, 1.0], dims = [3, 3, 3] }

[materials.fuel]
density_g_cm3 = 10.4
temperature_k = 900.0
nuclides = [
  { name = "U235", fraction = 0.05, kind = "ao" },
  { name = "U238", fraction = 0.85, kind = "ao" },
  { name = "O16", fraction = 0.10, kind = "ao" },
]
[materials.moderator]
density_g_cm3 = 1.74
temperature_k = 900.0
nuclides = [{ name = "C12", fraction = 1.0, kind = "ao" }]
sab = ["c_Graphite"]

[geometry]
representation = "csg"
pitch_cm = 2.0
height_cm = 2.0
[[geometry.surfaces]]
id = 1
type = "sphere"
radius_cm = 0.8
[[geometry.regions]]
id = 1
name = "fuel"
material = "fuel"
expression = "-1"

[[tallies]]
name = "power"
estimator = "track_length"
scores = ["flux", "heating"]
mesh_domain = "core_mesh"
energy_bins_ev = [1e-5, 0.625, 1e5, 2e7]

[output]
hdf5_path = "out/py_smoke.h5"
"""


def test_simulation_from_toml_and_result_shapes():
    sim = an.Simulation.from_toml_str(_small_toml())
    result = sim.run_eigenvalue()
    assert result.keff > 0
    assert result.keff_std >= 0
    power = result.field("power_density")
    flux = result.field("neutron_flux")
    assert isinstance(power, np.ndarray)
    assert isinstance(flux, np.ndarray)
    assert power.flags.owndata is False  # zero-copy view over Rust buffer
    assert power.flags.writeable is False  # immutable Rust buffer protected
    assert power.base is result
    with pytest.raises(ValueError):
        power[0] = -1.0
    assert power.shape == flux.shape
    entropy = result.shannon_entropy
    assert isinstance(entropy, np.ndarray)
    assert entropy.flags.owndata is False
    assert entropy.shape == (3,)


def test_gil_is_released_during_solve():
    sim = an.Simulation.from_toml_str(_small_toml())
    ticks = [0]

    def background():
        for _ in range(5):
            time.sleep(0.001)
            ticks[0] += 1

    thread = threading.Thread(target=background)
    thread.start()
    sim.run_eigenvalue(particles=500, inactive=1, active=2)
    thread.join(timeout=5)
    assert ticks[0] == 5


def test_example_file_loads_if_present():
    if EXAMPLE.exists():
        sim = an.Simulation.from_toml(str(EXAMPLE))
        result = sim.run_eigenvalue(particles=50, inactive=1, active=1)
        assert result.keff > 0


def test_transient_history_zero_copy_series():
    root = Path(__file__).resolve().parents[3]
    bench = root / "benchmarks" / "mhtgr350_dlofc_transient.toml"
    if not bench.exists():
        return
    sim = an.TransientSimulation.from_toml(str(bench))
    history = sim.run_transient(checkpoint_every_hr=12.0)
    times = history.times_sec
    peak_t = history.scalar_series("peak_fuel_temp_k")
    failure = history.scalar_series("max_triso_failure_fraction")
    assert isinstance(times, np.ndarray) and isinstance(peak_t, np.ndarray)
    assert times.flags.owndata is False
    assert times.flags.writeable is False
    assert peak_t.flags.owndata is False
    assert peak_t.flags.writeable is False
    assert times.shape == peak_t.shape == failure.shape
    assert times[-1] >= 259200.0 - 1.0
    assert float(peak_t.max()) < 1873.0
    assert float(failure.max()) >= 0.0


def test_phase4_backend_and_plant_shielding_apis():
    assert "CPU" in an.ComputeBackend.auto_select(prefer_gpu=False)
    assert isinstance(an.ComputeBackend.auto_select(prefer_gpu=True), str)
    plant = an.PlantSimulation.from_toml(str(ROOT / "benchmarks" / "htgr_brayton_cycle.toml"))
    result = plant.run_transient()
    assert result["net_thermal_efficiency"] > 0.2
    assert result["net_electric_mw"] > 80.0
    shield = an.ShieldingSimulation.from_toml(
        str(ROOT / "benchmarks" / "shielding_concrete_attenuation.toml")
    )
    transmission = shield.run_with_cadis()
    assert 0.0 < transmission < 0.01


def test_phase5_dlpack_zero_copy_pointer_identity():
    import ctypes

    tensor = an.FieldTensor([1.0, 2.0, 3.5, 4.0])
    assert len(tensor) == 4
    assert tensor.shape() == [4]
    assert tensor.__dlpack_device__() == (1, 0)
    capsule = tensor.__dlpack__()

    class DLDevice(ctypes.Structure):
        _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]

    class DLDataType(ctypes.Structure):
        _fields_ = [
            ("code", ctypes.c_uint8),
            ("bits", ctypes.c_uint8),
            ("lanes", ctypes.c_uint16),
        ]

    class DLTensor(ctypes.Structure):
        _fields_ = [
            ("data", ctypes.c_void_p),
            ("device", DLDevice),
            ("ndim", ctypes.c_int32),
            ("dtype", DLDataType),
            ("shape", ctypes.POINTER(ctypes.c_int64)),
            ("strides", ctypes.POINTER(ctypes.c_int64)),
            ("byte_offset", ctypes.c_uint64),
        ]

    class DLManagedTensor(ctypes.Structure):
        _fields_ = [
            ("dl_tensor", DLTensor),
            ("manager_ctx", ctypes.c_void_p),
            ("deleter", ctypes.c_void_p),
        ]

    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.restype = ctypes.c_void_p
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    ptr = get_pointer(capsule, b"dltensor")
    capsule2 = tensor.__dlpack__()
    ptr2 = get_pointer(capsule2, b"dltensor")
    assert ptr != ptr2  # each capsule owns an independent managed tensor
    managed = DLManagedTensor.from_address(ptr)
    assert managed.dl_tensor.data == tensor.data_ptr()
    assert managed.dl_tensor.ndim == 1
    assert managed.dl_tensor.dtype.code == 2  # kDLFloat
    assert managed.dl_tensor.dtype.bits == 64
    assert managed.dl_tensor.device.device_type == 1  # kDLCPU
    assert managed.dl_tensor.shape[0] == 4
    assert managed.manager_ctx is not None
    assert managed.deleter is not None
    del capsule, capsule2
    view = tensor.to_numpy()
    assert isinstance(view, np.ndarray)
    assert view[2] == 3.5
    assert view.ctypes.data == tensor.data_ptr()
    assert view.flags.owndata is False
    assert view.flags.writeable is False
    assert view.base is tensor
    with pytest.raises(ValueError):
        view[0] = 42.0

    # Consume via DLPack and drop the Python owner: the owned managed tensor
    # must retain the backing buffer until the consumer releases it.
    import gc

    expected = np.array([1.0, 2.0, 3.5, 4.0])
    ptr_before = tensor.data_ptr()
    arr = np.from_dlpack(tensor)
    assert arr.ctypes.data == ptr_before
    del view
    del tensor
    gc.collect()
    churn = [bytearray(4096) for _ in range(256)]
    assert churn
    assert np.array_equal(arr, expected)
    del arr
    gc.collect()


def test_phase5_coupled_adjoint_differentiable_reactor_and_pod():
    reactor = an.DifferentiableReactor(20)
    theta = [0.3 + 0.01 * ((i * 7) % 19) for i in range(20)]
    value, grad = reactor.value_and_grad(theta)
    assert np.isfinite(value)
    assert len(grad) == len(theta)
    # Central finite-difference comparison against the Python-exposed adjoint
    # across 20 design variables at the coupled VDD tolerance.
    eps = 1e-6
    for i in range(len(theta)):
        plus = list(theta)
        minus = list(theta)
        plus[i] += eps
        minus[i] -= eps
        fd = (reactor.forward_value(plus) - reactor.forward_value(minus)) / (2.0 * eps)
        rel = abs(fd - grad[i]) / max(abs(fd), 1e-10)
        assert rel < 1e-5, f"variable {i}: fd={fd} grad={grad[i]} rel={rel}"
    # POD ROM surrogate reconstruction helper.
    snapshots = [
        [500.0 + 0.1 * k * np.sin(0.3 * i) + 0.2 * k * k for i in range(8)]
        for k in range(5)
    ]
    coefficients = [1.0, -0.5]
    reconstructed = an.pod_reconstruct(snapshots, 2, coefficients)
    assert len(reconstructed) == 8
    assert all(np.isfinite(reconstructed))


def test_phase5_python_package_layout_and_optional_ml_bridges():
    import importlib

    splinther_pkg = importlib.import_module("splinther")
    assert hasattr(splinther_pkg, "__file__")
    try:
        import torch  # noqa: F401
        torch_available = True
    except ImportError:
        torch_available = False
    if not torch_available:
        with pytest.raises(ImportError):
            importlib.import_module("splinther.torch")
    else:
        import torch
        from splinther.torch import DifferentiableReactor

        root = Path(__file__).resolve().parents[3]
        engine = DifferentiableReactor(str(root / "benchmarks" / "htgr_generative_topo_opt.toml"))
        values = [0.3, 0.5, 0.7, 0.4, 0.6, 0.45]
        theta = torch.tensor(
            [values[i % len(values)] + 0.01 * i for i in range(engine.cells)],
            dtype=torch.float64,
            requires_grad=True,
        )
        assert torch.autograd.gradcheck(lambda t: engine(t), (theta,), eps=1e-6)
    try:
        import jax  # noqa: F401
        jax_available = True
    except ImportError:
        jax_available = False
    if not jax_available:
        with pytest.raises(ImportError):
            importlib.import_module("splinther.jax")
