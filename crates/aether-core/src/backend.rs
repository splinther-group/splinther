//! Adaptive compute backend abstraction.
//!
//! Phase 0 ships the default [`CpuBackend`] powered by `rayon`. Feature-gated
//! GPU (`gpu-wgpu`, `gpu-cuda`) and MPI (`hpc-mpi`) backends are planned for
//! Phase 4 and will implement the same [`ComputeBackend`] trait.

use rayon::prelude::*;

/// Abstraction over execution hardware.
///
/// Feature flags reserved for future acceleration: `cpu` (default),
/// `gpu-wgpu`, `gpu-cuda`, `hpc-mpi`.
pub trait ComputeBackend: Send + Sync {
    /// Human-readable backend identifier (e.g. `"CPU-Rayon-16T"`).
    fn name(&self) -> &str;

    /// Number of logical parallel execution lanes / threads.
    fn concurrency(&self) -> usize;

    /// Parallel map over `0..len` for embarrassingly parallel loops such as
    /// particle batches.
    ///
    /// The closure is passed as a trait object so this trait remains
    /// dyn-compatible for `&dyn ComputeBackend` coupling traits.
    fn parallel_for(&self, len: usize, f: &(dyn Fn(usize) + Sync + Send));

    /// Parallel map-reduce over `0..len` returning the sum of `f(i)`.
    ///
    /// The default implementation uses [`ComputeBackend::parallel_for`] with a
    /// mutex-protected accumulator; [`CpuBackend`] overrides it with `rayon`'s
    /// lock-free reduction for deterministic performance.
    fn parallel_sum(&self, len: usize, f: &(dyn Fn(usize) -> f64 + Sync + Send)) -> f64 {
        let total = std::sync::Mutex::new(0.0_f64);
        self.parallel_for(len, &|i| {
            let value = f(i);
            if let Ok(mut guard) = total.lock() {
                *guard += value;
            }
        });
        total.into_inner().unwrap_or(0.0)
    }
}

/// Default CPU backend backed by `rayon`'s global thread pool or a dedicated
/// pool when constructed with [`CpuBackend::with_threads`].
#[derive(Debug, Clone)]
pub struct CpuBackend {
    name: String,
    threads: usize,
    pool: Option<std::sync::Arc<rayon::ThreadPool>>,
}

impl CpuBackend {
    /// Create a CPU backend using `rayon`'s current global thread pool.
    #[must_use]
    pub fn new() -> Self {
        let threads = rayon::current_num_threads().max(1);
        Self {
            name: format!("CPU-Rayon-{threads}T"),
            threads,
            pool: None,
        }
    }

    /// Create a CPU backend with an explicit dedicated rayon pool size.
    ///
    /// Useful for deterministic thread-count tests and HPC job pinning.
    #[must_use]
    pub fn with_threads(threads: usize) -> Self {
        let threads = threads.max(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .ok()
            .map(std::sync::Arc::new);
        Self {
            name: format!("CPU-Rayon-{threads}T"),
            threads,
            pool,
        }
    }

    /// Create a CPU backend with an explicit descriptive name.
    #[must_use]
    pub fn with_name(name: impl Into<String>) -> Self {
        let mut backend = Self::new();
        backend.name = name.into();
        backend
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ComputeBackend for CpuBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn concurrency(&self) -> usize {
        self.threads
    }

    fn parallel_for(&self, len: usize, f: &(dyn Fn(usize) + Sync + Send)) {
        if let Some(pool) = &self.pool {
            pool.install(|| (0..len).into_par_iter().for_each(f));
        } else {
            (0..len).into_par_iter().for_each(f);
        }
    }

    fn parallel_sum(&self, len: usize, f: &(dyn Fn(usize) -> f64 + Sync + Send)) -> f64 {
        if let Some(pool) = &self.pool {
            pool.install(|| (0..len).into_par_iter().map(f).sum())
        } else {
            (0..len).into_par_iter().map(f).sum()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn cpu_backend_parallel_for_visits_every_index() {
        let backend = CpuBackend::new();
        let hits = (0..1000).map(|_| AtomicU64::new(0)).collect::<Vec<_>>();
        backend.parallel_for(hits.len(), &|i| {
            hits[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        assert!(backend.concurrency() >= 1);
        assert!(backend.name().starts_with("CPU-Rayon-"));
    }

    #[test]
    fn cpu_backend_parallel_sum_matches_serial() {
        let backend = CpuBackend::new();
        let n = 10_000;
        let expected: f64 = (0..n).map(|i| i as f64 * 0.5).sum();
        let parallel = backend.parallel_sum(n, &|i| i as f64 * 0.5);
        assert!((parallel - expected).abs() < 1e-6);
    }
}
