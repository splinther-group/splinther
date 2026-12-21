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
    assert power.base is result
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
    assert peak_t.flags.owndata is False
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
