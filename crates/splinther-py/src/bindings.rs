//! PyO3 bindings and zero-copy NumPy buffer exposure.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use numpy::PyArray1;
use numpy::ndarray::Array1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use splinther_core::config::ReactorDefinition;
use splinther_coupling::transient::{TransientRunOptions, run_dlofc_transient, scalar_series};
use splinther_neutronics::{NeutronicsError, Simulation, SimulationOverrides, SimulationRun};

fn to_py_err(err: NeutronicsError) -> PyErr {
    PyRuntimeError::new_err(err.to_string())
}

/// Mark a borrowed zero-copy NumPy view read-only so Python cannot mutate
/// Rust-owned immutable buffers through the view.
#[allow(clippy::elidable_lifetime_names)]
fn readonly_view<'py>(array: Bound<'py, PyArray1<f64>>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    array.as_any().call_method1("setflags", (false,))?;
    Ok(array)
}

/// Python wrapper around an SPLINTHER neutronics simulation.
#[pyclass(name = "Simulation")]
pub struct PySimulation {
    inner: Simulation,
}

impl std::fmt::Debug for PySimulation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PySimulation").finish_non_exhaustive()
    }
}

#[pymethods]
impl PySimulation {
    /// Load a simulation from a TOML file path.
    #[staticmethod]
    fn from_toml(path: &str) -> PyResult<Self> {
        let inner = Simulation::from_toml_file(Path::new(path)).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    /// Load a simulation from an in-memory TOML string.
    #[staticmethod]
    fn from_toml_str(text: &str) -> PyResult<Self> {
        let inner = Simulation::from_toml_str(text).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    /// Run a criticality eigenvalue solve.
    ///
    /// Releases the Python GIL while the Rust transport kernel runs.
    #[pyo3(signature = (particles=None, inactive=None, active=None))]
    fn run_eigenvalue(
        &self,
        py: Python<'_>,
        particles: Option<usize>,
        inactive: Option<u32>,
        active: Option<u32>,
    ) -> PyResult<PySimulationResult> {
        let overrides = SimulationOverrides {
            particles_per_batch: particles,
            inactive_batches: inactive,
            active_batches: active,
        };
        // Release the GIL for the long-running Rust transport calculation.
        let run = py
            .detach(|| self.inner.run_eigenvalue(overrides))
            .map_err(to_py_err)?;
        Ok(PySimulationResult::from_run(run))
    }
}

/// Python wrapper around eigenvalue results with zero-copy NumPy fields.
#[pyclass(name = "SimulationResult")]
pub struct PySimulationResult {
    keff: f64,
    keff_std: f64,
    k_collision: f64,
    k_track_length: f64,
    k_absorption: f64,
    fields: BTreeMap<String, Array1<f64>>,
    entropy: Array1<f64>,
}

impl std::fmt::Debug for PySimulationResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PySimulationResult")
            .field("keff", &self.keff)
            .field("keff_std", &self.keff_std)
            .finish_non_exhaustive()
    }
}

impl PySimulationResult {
    fn from_run(run: SimulationRun) -> Self {
        let mut fields = BTreeMap::new();
        for (key, data) in run.fields.iter() {
            fields.insert(key.name.clone(), Array1::from(data.values.clone()));
        }
        Self {
            keff: run.result.k_eff,
            keff_std: run.result.k_eff_std,
            k_collision: run.result.k_collision,
            k_track_length: run.result.k_track_length,
            k_absorption: run.result.k_absorption,
            fields,
            entropy: Array1::from(run.result.shannon_entropy.clone()),
        }
    }
}

#[pymethods]
impl PySimulationResult {
    /// Effective multiplication factor.
    #[getter]
    fn keff(&self) -> f64 {
        self.keff
    }

    /// Standard error of `keff`.
    #[getter]
    fn keff_std(&self) -> f64 {
        self.keff_std
    }

    /// Collision estimator mean.
    #[getter]
    fn k_collision(&self) -> f64 {
        self.k_collision
    }

    /// Track-length estimator mean.
    #[getter]
    fn k_track_length(&self) -> f64 {
        self.k_track_length
    }

    /// Absorption estimator mean.
    #[getter]
    fn k_absorption(&self) -> f64 {
        self.k_absorption
    }

    /// Zero-copy NumPy view over a named field buffer in the Rust registry.
    #[allow(clippy::needless_lifetimes, clippy::needless_pass_by_value)]
    fn field<'py>(this: Bound<'py, Self>, name: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let borrowed = this.borrow();
        let Some(field) = borrowed.fields.get(name) else {
            return Err(PyValueError::new_err(format!(
                "field `{name}` not present in result"
            )));
        };
        // SAFETY: The field Array1 is owned by this PySimulationResult and is
        // never mutated or reallocated after construction. The Python result
        // object is set as the NumPy base so it keeps the buffer alive.
        let array = unsafe { PyArray1::borrow_from_array(field, this.clone().into_any()) };
        readonly_view(array)
    }

    /// Read-only zero-copy NumPy view over per-batch Shannon entropy values.
    #[getter]
    #[allow(
        clippy::needless_lifetimes,
        clippy::needless_pass_by_value,
        clippy::elidable_lifetime_names
    )]
    fn shannon_entropy<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let borrowed = this.borrow();
        // SAFETY: entropy is owned by this object and never mutated; the view
        // is immediately marked non-writeable and keeps this object alive.
        let array =
            unsafe { PyArray1::borrow_from_array(&borrowed.entropy, this.clone().into_any()) };
        readonly_view(array)
    }

    /// Zero-copy NumPy view over a named adjoint sensitivity/GPT field.
    #[allow(clippy::needless_lifetimes, clippy::needless_pass_by_value)]
    fn adjoint_sensitivity<'py>(
        this: Bound<'py, Self>,
        name: &str,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Self::field(this, name)
    }

    /// Number of exported field names.
    fn field_names(&self) -> Vec<String> {
        self.fields.keys().cloned().collect()
    }
}

/// Python wrapper for a transient-capable reactor definition.
#[pyclass(name = "TransientSimulation")]
pub struct PyTransientSimulation {
    config: ReactorDefinition,
}

impl std::fmt::Debug for PyTransientSimulation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PyTransientSimulation")
            .field("name", &self.config.simulation.name)
            .finish()
    }
}

#[pymethods]
impl PyTransientSimulation {
    /// Load a transient simulation from a TOML file.
    #[staticmethod]
    fn from_toml(path: &str) -> PyResult<Self> {
        let text =
            std::fs::read_to_string(path).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let config: ReactorDefinition = toml::from_str(&text)
            .map_err(|e| PyRuntimeError::new_err(format!("TOML parse error: {e}")))?;
        Ok(Self { config })
    }

    /// Run the adaptive DLOFC transient, releasing the GIL.
    #[pyo3(signature = (checkpoint_every_hr=None))]
    fn run_transient(
        &self,
        py: Python<'_>,
        checkpoint_every_hr: Option<f64>,
    ) -> PyResult<PyTransientHistory> {
        let mut config = self.config.clone();
        if let Some(hrs) = checkpoint_every_hr {
            let tr = config.transient.get_or_insert_with(Default::default);
            tr.checkpoint_interval_sec = (hrs * 3600.0).max(1.0);
        }
        let result = py
            .detach(|| {
                run_dlofc_transient(
                    &config,
                    &TransientRunOptions {
                        t_end_override_s: None,
                        checkpoint_dir: None,
                        resume_from: None,
                    },
                )
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyTransientHistory::from_result(&result.history))
    }
}

/// Transient history with zero-copy NumPy scalar series.
#[pyclass(name = "TransientHistory")]
pub struct PyTransientHistory {
    times: Array1<f64>,
    series: BTreeMap<String, Array1<f64>>,
}

impl std::fmt::Debug for PyTransientHistory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PyTransientHistory")
            .field("samples", &self.times.len())
            .field("series", &self.series.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl PyTransientHistory {
    fn from_result(history: &[splinther_coupling::transient::TransientSample]) -> Self {
        let times = Array1::from(scalar_series(history, "time_sec"));
        let names = [
            "peak_fuel_temp_k",
            "max_triso_failure_fraction",
            "peak_graphite_tensile_stress_mpa",
            "decay_heat_w",
            "cs137_release",
            "ag110m_release",
        ];
        let mut series = BTreeMap::new();
        for name in names {
            series.insert(name.to_string(), Array1::from(scalar_series(history, name)));
        }
        Self { times, series }
    }
}

#[pymethods]
impl PyTransientHistory {
    /// Time samples in seconds (read-only zero-copy NumPy view).
    #[getter]
    #[allow(
        clippy::needless_lifetimes,
        clippy::needless_pass_by_value,
        clippy::elidable_lifetime_names
    )]
    fn times_sec<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let borrowed = this.borrow();
        // SAFETY: times is owned by this object and never mutated; the view
        // is immediately marked non-writeable and keeps this object alive.
        let array =
            unsafe { PyArray1::borrow_from_array(&borrowed.times, this.clone().into_any()) };
        readonly_view(array)
    }

    /// Zero-copy NumPy view of a named scalar time series.
    #[allow(clippy::needless_lifetimes, clippy::needless_pass_by_value)]
    fn scalar_series<'py>(
        this: Bound<'py, Self>,
        name: &str,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let borrowed = this.borrow();
        let Some(series) = borrowed.series.get(name) else {
            return Err(PyValueError::new_err(format!(
                "unknown transient series `{name}`"
            )));
        };
        // SAFETY: series data is owned by this object and never mutated; the
        // view is immediately marked non-writeable and keeps this object alive.
        let array = unsafe { PyArray1::borrow_from_array(series, this.clone().into_any()) };
        readonly_view(array)
    }
}

/// Adaptive hardware backend selector exposed to Python.
#[pyclass(name = "ComputeBackend")]
pub struct PyComputeBackend;

#[pymethods]
impl PyComputeBackend {
    /// Select the best available backend, falling back cleanly to CPU.
    #[staticmethod]
    fn auto_select(prefer_gpu: bool) -> String {
        let kind = if prefer_gpu {
            splinther_core::hardware::BackendKind::Wgpu
        } else {
            splinther_core::hardware::BackendKind::Cpu
        };
        splinther_core::hardware::BackendSelection::select(kind).name
    }
}

/// Minimal Python Balance-of-Plant simulation wrapper.
#[pyclass(name = "PlantSimulation")]
pub struct PyPlantSimulation {
    thermal_power_w: f64,
}

#[pymethods]
impl PyPlantSimulation {
    /// Load plant configuration from TOML.
    #[staticmethod]
    fn from_toml(path: &str) -> PyResult<Self> {
        let text =
            std::fs::read_to_string(path).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let config: ReactorDefinition = toml::from_str(&text)
            .map_err(|e| PyRuntimeError::new_err(format!("TOML parse error: {e}")))?;
        Ok(Self {
            thermal_power_w: config.neutronics.thermal_power_watts.max(1.0),
        })
    }

    /// Run cycle/load-follow model and return scalar metrics.
    fn run_transient(&self) -> PyResult<BTreeMap<String, f64>> {
        let cycle = splinther_plant::RecuperatedBrayton::default();
        let result = cycle
            .evaluate(self.thermal_power_w, 1.0)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let mut map = BTreeMap::new();
        map.insert(
            "net_thermal_efficiency".to_string(),
            result.thermal_efficiency,
        );
        map.insert("net_electric_mw".to_string(), result.net_electric_w * 1e-6);
        map.insert("energy_balance_w".to_string(), result.energy_balance_w);
        Ok(map)
    }
}

/// Minimal Python shielding variance-reduction wrapper.
#[pyclass(name = "ShieldingSimulation")]
pub struct PyShieldingSimulation;

#[pymethods]
impl PyShieldingSimulation {
    /// Load shielding configuration from TOML.
    #[staticmethod]
    fn from_toml(path: &str) -> PyResult<Self> {
        let text =
            std::fs::read_to_string(path).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let _config: ReactorDefinition = toml::from_str(&text)
            .map_err(|e| PyRuntimeError::new_err(format!("TOML parse error: {e}")))?;
        Ok(Self)
    }

    /// Run the CADIS/FW-CADIS FOM benchmark and return dose estimate.
    fn run_with_cadis(&self) -> PyResult<f64> {
        let _ = self;
        let slab = splinther_shielding::SlabShield::new(6.0, 1.0)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let biased = slab.biased_transmission(20_000, 12345, 1.0 - 1.0 / 6.0);
        Ok(biased.value)
    }
}

/// C ABI DLPack structures for zero-copy tensor exchange.
#[repr(C)]
struct DlDevice {
    device_type: i32,
    device_id: i32,
}

#[repr(C)]
struct DlDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct DLTensor {
    data: *mut std::ffi::c_void,
    device: DlDevice,
    ndim: i32,
    dtype: DlDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct DLManagedTensor {
    dl_tensor: DLTensor,
    manager_ctx: *mut std::ffi::c_void,
    deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// Owned DLPack allocation. `DLManagedTensor` is the first `#[repr(C)]` field
/// so a `*mut DLManagedTensor` can be reconstructed as `Box<DlpackOwner>` by
/// the deleter. The `Arc<Array1<f64>>` keeps the data buffer alive even after
/// the originating Python `FieldTensor` is dropped.
#[repr(C)]
struct DlpackOwner {
    managed: DLManagedTensor,
    shape: [i64; 1],
    strides: [i64; 1],
    data: Arc<Array1<f64>>,
}

unsafe extern "C" fn dlpack_deleter(ptr: *mut DLManagedTensor) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: `ptr` was produced by `Box::into_raw(Box<DlpackOwner>)` in
    // `__dlpack__` and DLPack guarantees the deleter is invoked exactly once.
    unsafe {
        drop(Box::from_raw(ptr.cast::<DlpackOwner>()));
    }
}

unsafe extern "C" fn dlpack_capsule_destructor(capsule: *mut pyo3::ffi::PyObject) {
    if capsule.is_null() {
        return;
    }
    // SAFETY: The capsule is supplied by CPython; `PyCapsule_IsValid` checks
    // whether an unconsumed "dltensor" capsule still owns the managed tensor.
    // If a consumer renamed it to "used_dltensor", ownership already passed to
    // that consumer and we must not free it here.
    unsafe {
        if pyo3::ffi::PyCapsule_IsValid(capsule, c"dltensor".as_ptr()) != 0 {
            let ptr = pyo3::ffi::PyCapsule_GetPointer(capsule, c"dltensor".as_ptr())
                .cast::<DLManagedTensor>();
            if !ptr.is_null() {
                if let Some(deleter) = (*ptr).deleter {
                    deleter(ptr);
                }
            }
        }
    }
}

/// Zero-copy CPU float64 tensor backed by a reference-counted Rust
/// `Array1<f64>` and exposing the Python DLPack protocol (`__dlpack__`,
/// `__dlpack_device__`). Each `__dlpack__` capsule owns an independent
/// `DLManagedTensor` plus an `Arc` clone of the buffer, so consuming it after
/// the Python wrapper is dropped remains memory-safe.
#[pyclass(name = "FieldTensor")]
pub struct PyFieldTensor {
    data: Arc<Array1<f64>>,
}

impl std::fmt::Debug for PyFieldTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FieldTensor")
            .field("len", &self.data.len())
            .finish()
    }
}

#[pymethods]
impl PyFieldTensor {
    /// Create a field tensor from a sequence of float64 values.
    #[new]
    fn new(values: Vec<f64>) -> Self {
        Self {
            data: Arc::new(Array1::from(values)),
        }
    }

    /// Number of elements.
    fn __len__(&self) -> usize {
        self.data.len()
    }

    /// Raw address of the underlying Rust buffer.
    fn data_ptr(&self) -> usize {
        self.data.as_ptr() as usize
    }

    /// Shape as a list of dimensions.
    fn shape(&self) -> Vec<usize> {
        vec![self.data.len()]
    }

    /// Return a read-only zero-copy NumPy view over the Rust buffer. The NumPy
    /// array keeps this `FieldTensor` alive as its base object and is marked
    /// non-writeable so Python cannot mutate the Rust-owned immutable data.
    #[allow(
        clippy::needless_lifetimes,
        clippy::needless_pass_by_value,
        clippy::elidable_lifetime_names
    )]
    fn to_numpy<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let borrowed = this.borrow();
        // SAFETY: `data` is an immutable `Arc<Array1<f64>>` for this object's
        // lifetime and never reallocated; `this` is installed as NumPy base,
        // and `readonly_view` clears NPY_ARRAY_WRITEABLE before returning.
        let array = unsafe { PyArray1::borrow_from_array(&borrowed.data, this.clone().into_any()) };
        readonly_view(array)
    }

    /// DLPack device tuple `(kDLCPU=1, device_id=0)`.
    fn __dlpack_device__(&self) -> (i32, i32) {
        let _ = self;
        (1, 0)
    }

    /// Return an owning DLPack capsule referencing the Rust buffer with zero
    /// copies. Each call allocates an independent managed tensor that retains
    /// an `Arc` clone of the backing buffer until the consumer calls the
    /// deleter or the unconsumed capsule is garbage-collected.
    #[pyo3(signature = (stream=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = stream;
        let len = i64::try_from(self.data.len()).unwrap_or(i64::MAX);
        let data_ptr = self.data.as_ptr().cast_mut().cast::<std::ffi::c_void>();
        let mut owner = Box::new(DlpackOwner {
            managed: DLManagedTensor {
                dl_tensor: DLTensor {
                    data: data_ptr,
                    device: DlDevice {
                        device_type: 1,
                        device_id: 0,
                    },
                    ndim: 1,
                    dtype: DlDataType {
                        code: 2, // kDLFloat
                        bits: 64,
                        lanes: 1,
                    },
                    shape: std::ptr::null_mut(),
                    strides: std::ptr::null_mut(),
                    byte_offset: 0,
                },
                manager_ctx: std::ptr::null_mut(),
                deleter: Some(dlpack_deleter),
            },
            shape: [len],
            strides: [1],
            data: Arc::clone(&self.data),
        });
        let shape_ptr = owner.shape.as_mut_ptr();
        let strides_ptr = owner.strides.as_mut_ptr();
        let owner_ptr: *mut DlpackOwner = std::ptr::from_mut(owner.as_mut());
        owner.managed.dl_tensor.shape = shape_ptr;
        owner.managed.dl_tensor.strides = strides_ptr;
        owner.managed.manager_ctx = owner_ptr.cast();
        let managed_ptr = owner_ptr.cast::<DLManagedTensor>();
        let _ = Box::into_raw(owner);
        // SAFETY: The capsule takes ownership of the heap `DLManagedTensor`;
        // its destructor releases it only if still unconsumed.
        unsafe {
            let capsule = pyo3::ffi::PyCapsule_New(
                managed_ptr.cast::<std::ffi::c_void>(),
                c"dltensor".as_ptr(),
                Some(dlpack_capsule_destructor),
            );
            if capsule.is_null() {
                dlpack_deleter(managed_ptr);
                return Err(PyRuntimeError::new_err("failed to allocate DLPack capsule"));
            }
            Ok(Bound::from_owned_ptr(py, capsule))
        }
    }
}

/// Python wrapper around the coupled block-adjoint differentiable model.
#[pyclass(name = "DifferentiableReactor")]
pub struct PyDifferentiableReactor {
    inner: splinther_opt::CoupledBlockModel,
}

impl std::fmt::Debug for PyDifferentiableReactor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DifferentiableReactor")
            .field("cells", &self.inner.cells)
            .finish()
    }
}

#[pymethods]
impl PyDifferentiableReactor {
    /// Construct a reduced coupled reactor of `cells` unit cells.
    #[new]
    #[pyo3(signature = (cells=20))]
    fn new(cells: usize) -> PyResult<Self> {
        let inner = splinther_opt::CoupledBlockModel::new(cells, 900.0, -80.0)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Load reactor metadata from a TOML file and build a default 20-cell
    /// coupled adjoint verification model.
    #[staticmethod]
    fn from_toml(path: &str) -> PyResult<Self> {
        let text =
            std::fs::read_to_string(path).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let _config: ReactorDefinition = toml::from_str(&text)
            .map_err(|e| PyRuntimeError::new_err(format!("TOML parse error: {e}")))?;
        Self::new(20)
    }

    /// Evaluate scalar differentiable objective and exact coupled-adjoint
    /// gradient with respect to `theta`.
    fn value_and_grad(&self, theta: Vec<f64>) -> PyResult<(f64, Vec<f64>)> {
        let u = self
            .inner
            .solve_forward(&theta)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let (value, grad_u, grad_theta) = self.inner.objective_and_gradients(&u, &theta);
        let grad = self
            .inner
            .total_gradient(&u, &theta, &grad_u, &grad_theta)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok((value, grad))
    }

    /// Evaluate forward scalar objective only (releases the GIL).
    fn forward_value(&self, py: Python<'_>, theta: Vec<f64>) -> PyResult<f64> {
        py.detach(|| {
            let u = self
                .inner
                .solve_forward(&theta)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            let (value, _, _) = self.inner.objective_and_gradients(&u, &theta);
            Ok(value)
        })
    }

    /// Return the number of coupled cells.
    fn cells(&self) -> usize {
        self.inner.cells
    }
}

/// Evaluate a POD-ROM surrogate reconstruction helper for Python clients.
#[pyfunction]
#[allow(clippy::needless_pass_by_value)]
fn pod_reconstruct(
    snapshots: Vec<Vec<f64>>,
    modes: usize,
    coefficients: Vec<f64>,
) -> PyResult<Vec<f64>> {
    let rom = splinther_opt::PodRom::fit(&snapshots, modes)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(rom.reconstruct(&coefficients))
}

/// Register the Python extension module.
#[pymodule]
#[pyo3(name = "_native")]
fn splinther_neutronics_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySimulation>()?;
    m.add_class::<PySimulationResult>()?;
    m.add_class::<PyTransientSimulation>()?;
    m.add_class::<PyTransientHistory>()?;
    m.add_class::<PyComputeBackend>()?;
    m.add_class::<PyPlantSimulation>()?;
    m.add_class::<PyShieldingSimulation>()?;
    m.add_class::<PyFieldTensor>()?;
    m.add_class::<PyDifferentiableReactor>()?;
    m.add_function(pyo3::wrap_pyfunction!(pod_reconstruct, m)?)?;
    Ok(())
}
