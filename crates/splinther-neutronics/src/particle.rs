//! Struct-of-Arrays (SoA) particle bank for CPU/GPU-friendly transport.

use glam::DVec3;

/// A banked neutron produced by fission.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BankedNeutron {
    /// Birth position in centimetres.
    pub position: DVec3,
    /// Unit direction vector.
    pub direction: DVec3,
    /// Energy in eV.
    pub energy_ev: f64,
    /// Statistical weight.
    pub weight: f64,
}

impl BankedNeutron {
    /// Construct a banked neutron.
    #[must_use]
    pub fn new(position: DVec3, direction: DVec3, energy_ev: f64, weight: f64) -> Self {
        Self {
            position,
            direction,
            energy_ev,
            weight,
        }
    }
}

/// SoA storage for active particles.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParticleBank {
    /// Particle x coordinates in centimetres.
    pub pos_x: Vec<f64>,
    /// Particle y coordinates in centimetres.
    pub pos_y: Vec<f64>,
    /// Particle z coordinates in centimetres.
    pub pos_z: Vec<f64>,
    /// Direction x components.
    pub dir_x: Vec<f64>,
    /// Direction y components.
    pub dir_y: Vec<f64>,
    /// Direction z components.
    pub dir_z: Vec<f64>,
    /// Particle energies in eV.
    pub energy_ev: Vec<f64>,
    /// Particle statistical weights.
    pub weight: Vec<f64>,
    /// Alive flags.
    pub alive: Vec<bool>,
    /// Stable particle identifiers for RNG seeding.
    pub particle_id: Vec<u64>,
}

impl ParticleBank {
    /// Create an empty bank with capacity for `capacity` particles.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            pos_x: Vec::with_capacity(capacity),
            pos_y: Vec::with_capacity(capacity),
            pos_z: Vec::with_capacity(capacity),
            dir_x: Vec::with_capacity(capacity),
            dir_y: Vec::with_capacity(capacity),
            dir_z: Vec::with_capacity(capacity),
            energy_ev: Vec::with_capacity(capacity),
            weight: Vec::with_capacity(capacity),
            alive: Vec::with_capacity(capacity),
            particle_id: Vec::with_capacity(capacity),
        }
    }

    /// Number of stored particles.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pos_x.len()
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pos_x.is_empty()
    }

    /// Clear all stored particles while retaining allocations.
    pub fn clear(&mut self) {
        self.pos_x.clear();
        self.pos_y.clear();
        self.pos_z.clear();
        self.dir_x.clear();
        self.dir_y.clear();
        self.dir_z.clear();
        self.energy_ev.clear();
        self.weight.clear();
        self.alive.clear();
        self.particle_id.clear();
    }

    /// Append a particle.
    pub fn push(&mut self, neutron: &BankedNeutron, particle_id: u64) {
        self.pos_x.push(neutron.position.x);
        self.pos_y.push(neutron.position.y);
        self.pos_z.push(neutron.position.z);
        let dir = neutron.direction.normalize_or_zero();
        self.dir_x.push(dir.x);
        self.dir_y.push(dir.y);
        self.dir_z.push(dir.z);
        self.energy_ev.push(neutron.energy_ev);
        self.weight.push(neutron.weight);
        self.alive.push(true);
        self.particle_id.push(particle_id);
    }

    /// Reconstruct a banked neutron by index.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<BankedNeutron> {
        Some(BankedNeutron {
            position: DVec3::new(
                *self.pos_x.get(index)?,
                *self.pos_y.get(index)?,
                *self.pos_z.get(index)?,
            ),
            direction: DVec3::new(
                *self.dir_x.get(index)?,
                *self.dir_y.get(index)?,
                *self.dir_z.get(index)?,
            ),
            energy_ev: *self.energy_ev.get(index)?,
            weight: *self.weight.get(index)?,
        })
    }

    /// Build a contiguous source vector from the SoA bank.
    #[must_use]
    pub fn to_source(&self) -> Vec<BankedNeutron> {
        (0..self.len())
            .filter_map(|i| if self.alive[i] { self.get(i) } else { None })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soa_round_trip_and_clear() {
        let mut bank = ParticleBank::with_capacity(4);
        let n = BankedNeutron::new(DVec3::new(1.0, 2.0, 3.0), DVec3::X, 2.0e6, 1.0);
        bank.push(&n, 99);
        assert_eq!(bank.len(), 1);
        assert!(!bank.is_empty());
        assert_eq!(bank.get(0), Some(n));
        assert_eq!(bank.particle_id[0], 99);
        assert!(bank.alive[0]);
        let source = bank.to_source();
        assert_eq!(source, vec![n]);
        bank.clear();
        assert!(bank.is_empty());
        assert_eq!(bank.len(), 0);
    }
}
