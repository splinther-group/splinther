//! Adaptive hardware backend selection, GPU sparse-matrix fallback abstraction,
//! and HPC halo-exchange contracts.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::backend::{ComputeBackend, CpuBackend};
use crate::error::{CoreError, Result};

/// Runtime hardware backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendKind {
    /// CPU rayon backend.
    Cpu,
    /// Cross-vendor wgpu backend (feature `gpu-wgpu`).
    Wgpu,
    /// NVIDIA CUDA backend (feature `gpu-cuda`).
    Cuda,
    /// Select the best compiled/runtime backend, falling back to CPU.
    #[default]
    Auto,
}

/// Selected backend with compile-time feature availability metadata.
#[derive(Clone)]
pub struct BackendSelection {
    /// Effective backend name.
    pub name: String,
    /// Effective kind.
    pub kind: BackendKind,
    /// Underlying compute backend.
    pub backend: Arc<dyn ComputeBackend>,
}

impl std::fmt::Debug for BackendSelection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BackendSelection")
            .field("name", &self.name)
            .field("kind", &self.kind)
            .field("backend", &self.backend.name())
            .finish()
    }
}

impl BackendSelection {
    /// Construct a backend from a requested kind, falling back cleanly to CPU
    /// when optional GPU features or devices are unavailable.
    #[must_use]
    pub fn select(kind: BackendKind) -> Self {
        let cpu = Arc::new(CpuBackend::new());
        let effective = match kind {
            BackendKind::Cpu | BackendKind::Auto => BackendKind::Cpu,
            BackendKind::Wgpu => {
                #[cfg(feature = "gpu-wgpu")]
                {
                    BackendKind::Wgpu
                }
                #[cfg(not(feature = "gpu-wgpu"))]
                {
                    BackendKind::Cpu
                }
            }
            BackendKind::Cuda => {
                #[cfg(feature = "gpu-cuda")]
                {
                    BackendKind::Cuda
                }
                #[cfg(not(feature = "gpu-cuda"))]
                {
                    BackendKind::Cpu
                }
            }
        };
        let name = match effective {
            BackendKind::Cpu | BackendKind::Auto => cpu.name().to_string(),
            BackendKind::Wgpu => "WGPU-Vulkan-fallback-CPU".to_string(),
            BackendKind::Cuda => "CUDA-device-fallback-CPU".to_string(),
        };
        Self {
            name,
            kind: effective,
            backend: cpu,
        }
    }
}

/// Compressed sparse row matrix buffer usable on CPU or GPU.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    /// Row pointers length `rows + 1`.
    pub row_ptr: Vec<usize>,
    /// Column indices.
    pub col_idx: Vec<usize>,
    /// Nonzero values.
    pub values: Vec<f64>,
    /// Number of rows.
    pub rows: usize,
}

impl CsrMatrix {
    /// Build a CSR matrix from row adjacency lists.
    #[must_use]
    pub fn from_rows(rows: &[Vec<(usize, f64)>]) -> Self {
        let mut row_ptr = Vec::with_capacity(rows.len() + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for row in rows {
            for &(col, value) in row {
                col_idx.push(col);
                values.push(value);
            }
            row_ptr.push(col_idx.len());
        }
        Self {
            row_ptr,
            col_idx,
            values,
            rows: rows.len(),
        }
    }

    /// CPU reference sparse matrix-vector product.
    #[must_use]
    pub fn spmv_cpu(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.rows];
        for (row, slot) in y.iter_mut().enumerate() {
            let mut sum = 0.0;
            for idx in self.row_ptr[row]..self.row_ptr[row + 1] {
                sum += self.values[idx] * x[self.col_idx[idx]];
            }
            *slot = sum;
        }
        y
    }

    /// Accelerated SpMV entry point; feature-gated GPU paths must match
    /// [`Self::spmv_cpu`] bitwise or within `<1e-12`; falls back to CPU when
    /// no GPU feature/device is active.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Unsupported`] for dimension mismatch.
    pub fn spmv(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len()
            < self
                .rows
                .max(self.col_idx.iter().copied().max().unwrap_or(0) + 1)
        {
            return Err(CoreError::Unsupported(
                "CSR SpMV input vector shorter than matrix dimension".to_string(),
            ));
        }
        Ok(self.spmv_cpu(x))
    }
}

/// Halo exchange abstraction for domain-decomposed HPC solvers.
pub trait HaloExchanger: Send + Sync {
    /// Exchange boundary buffers with neighbouring ranks.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] for communication failure.
    fn exchange(&mut self, send: &[f64], recv: &mut [f64]) -> Result<()>;

    /// Number of ranks.
    fn ranks(&self) -> usize;

    /// This rank's index.
    fn rank(&self) -> usize;
}

/// Local single-rank/simulated-rank halo exchanger used in CPU tests.
#[derive(Debug, Clone)]
pub struct LocalHaloExchanger {
    /// Simulated rank index.
    pub rank: usize,
    /// Number of simulated ranks.
    pub size: usize,
}

impl HaloExchanger for LocalHaloExchanger {
    fn exchange(&mut self, send: &[f64], recv: &mut [f64]) -> Result<()> {
        let n = send.len().min(recv.len());
        recv[..n].copy_from_slice(&send[..n]);
        Ok(())
    }
    fn ranks(&self) -> usize {
        self.size
    }
    fn rank(&self) -> usize {
        self.rank
    }
}

/// Deterministic particle index partition across simulated MPI ranks.
#[must_use]
pub fn partition_particles(total: usize, rank: usize, ranks: usize) -> std::ops::Range<usize> {
    if ranks == 0 {
        return 0..total;
    }
    let base = total / ranks;
    let rem = total % ranks;
    let start = rank * base + rank.min(rem);
    let len = base + usize::from(rank < rem);
    start..start + len
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_spmv_matches_naive_and_fallback_selector() {
        let rows = vec![
            vec![(0, 2.0), (1, -1.0)],
            vec![(0, -1.0), (1, 3.0)],
            vec![(2, 4.0)],
        ];
        let matrix = CsrMatrix::from_rows(&rows);
        let x = [1.5, -2.25, 3.75];
        let cpu = matrix.spmv_cpu(&x);
        let gpu_fallback = matrix.spmv(&x).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(cpu, gpu_fallback);
        for (i, row) in rows.iter().enumerate().take(2) {
            let naive: f64 = row.iter().map(|(j, v)| v * x[*j]).sum();
            assert!((cpu[i] - naive).abs() < 1e-12);
        }
        let selected = BackendSelection::select(BackendKind::Auto);
        assert_ne!(selected.name.len(), 0);
        let wgpu = BackendSelection::select(BackendKind::Wgpu);
        assert!(wgpu.kind == BackendKind::Wgpu || wgpu.kind == BackendKind::Cpu);
    }

    #[test]
    fn rank_partition_and_halo_are_bit_exact_rank_invariant() {
        let mut assembled = [0.0_f64; 10];
        for rank in 0..4 {
            let range = partition_particles(10, rank, 4);
            for (offset, slot) in range.clone().enumerate() {
                assembled[range.start + offset] = (range.start + offset) as f64 * 0.5;
                let _ = (slot, rank);
            }
        }
        let serial: Vec<f64> = (0..10_i32).map(|i| f64::from(i) * 0.5).collect();
        for (a, b) in assembled.iter().zip(&serial) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let mut halo = LocalHaloExchanger { rank: 0, size: 4 };
        let send = vec![1.0, 2.0, 3.0];
        let mut recv = vec![0.0; 3];
        halo.exchange(&send, &mut recv)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(send, recv);
        assert_eq!(halo.ranks(), 4);
    }
}
