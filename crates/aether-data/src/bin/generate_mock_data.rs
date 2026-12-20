//! Generate tiny synthetic OpenMC-style HDF5 nuclear data fixtures for CI.
//!
//! Usage: `cargo run -p aether-data --bin generate_mock_data -- [out_dir]`
//! The default output directory is `crates/aether-data/tests/fixtures`.

#![allow(
    clippy::doc_markdown,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::unreadable_literal
)]

use std::path::{Path, PathBuf};
use std::str::FromStr;

use hdf5::File;
use hdf5::types::VarLenUnicode;
use hdf5_metno as hdf5;

const TEMPERATURES: [f64; 4] = [294.0, 600.0, 900.0, 1200.0];
const N_ENERGY: usize = 160;

fn string_attr(
    location: &hdf5::Location,
    name: &str,
    value: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let unicode = VarLenUnicode::from_str(value)?;
    let attr = location
        .new_attr::<VarLenUnicode>()
        .shape(())
        .create(name)?;
    attr.write_scalar(&unicode)?;
    Ok(())
}

fn energy_grid() -> Vec<f64> {
    let log_min = 1e-5_f64.ln();
    let log_max = 2.0e7_f64.ln();
    (0..N_ENERGY)
        .map(|i| {
            let frac = i as f64 / (N_ENERGY - 1) as f64;
            (log_min + frac * (log_max - log_min)).exp()
        })
        .collect()
}

fn xs_values(nuclide: &str, mt: i32, energy: &[f64], temperature: f64) -> Vec<f64> {
    let a = match nuclide {
        "U235" => 1.4,
        "U238" => 2.0,
        "O16" => 1.2,
        "He4" => 0.7,
        _ => 1.0,
    };
    let temp_factor = 1.0 + 0.01 * ((temperature - 900.0) / 900.0);
    energy
        .iter()
        .map(|&e| {
            let inv_sqrt = 1.0 / e.sqrt();
            let thermal = if e < 1.0 { 5.0 / (0.0253 + e) } else { 0.0 };
            let raw = match mt {
                1 => 12.0 * a + 15.0 * a * inv_sqrt + thermal,
                2 => 8.0 * a + 4.0 * a * inv_sqrt,
                18 => {
                    if nuclide == "U235" {
                        5.0 + 180.0 * inv_sqrt + 0.6 * thermal
                    } else if nuclide == "U238" {
                        0.05 + 0.6 * inv_sqrt + 0.02 * thermal
                    } else {
                        0.001
                    }
                }
                102 => 0.4 * a + 12.0 * a * inv_sqrt + 0.3 * thermal,
                _ => 0.01,
            };
            (raw * temp_factor).max(1e-6)
        })
        .collect()
}

fn write_nuclide(
    out_dir: &Path,
    name: &str,
    awr: f64,
    reactions: &[i32],
) -> Result<(), Box<dyn std::error::Error>> {
    let path = out_dir.join(format!("{name}.h5"));
    let file = File::create(&path)?;
    string_attr(&file, "filetype", "nuclide")?;
    string_attr(&file, "nuclide", name)?;
    let awr_attr = file
        .new_attr::<f64>()
        .shape(())
        .create("atomic_weight_ratio")?;
    awr_attr.write_scalar(&awr)?;
    let temp_ds = file
        .new_dataset::<f64>()
        .shape([TEMPERATURES.len()])
        .create("temperatures")?;
    temp_ds.write_raw(&TEMPERATURES)?;

    let energy = energy_grid();
    let reactions_group = file.create_group("reactions")?;
    for (idx, &mt) in reactions.iter().enumerate() {
        let group = reactions_group.create_group(&format!("reaction_{:03}", idx + 1))?;
        let mt_attr = group.new_attr::<i32>().shape(()).create("MT")?;
        mt_attr.write_scalar(&mt)?;
        let grid_ds = group
            .new_dataset::<f64>()
            .shape([N_ENERGY])
            .create("grid")?;
        grid_ds.write_raw(&energy)?;
        let mut xs_flat: Vec<f64> = Vec::with_capacity(TEMPERATURES.len() * N_ENERGY);
        for &temp in &TEMPERATURES {
            xs_flat.extend(xs_values(name, mt, &energy, temp));
        }
        let xs_ds = group
            .new_dataset::<f64>()
            .shape([TEMPERATURES.len(), N_ENERGY])
            .create("xs")?;
        xs_ds.write_raw(&xs_flat)?;
    }

    if matches!(name, "U235" | "U238") {
        let nu_group = file.create_group("nu_fission")?;
        let nu_energy = nu_group
            .new_dataset::<f64>()
            .shape([N_ENERGY])
            .create("energy")?;
        nu_energy.write_raw(&energy)?;
        let nu: Vec<f64> = energy
            .iter()
            .map(|&e| {
                if name == "U235" {
                    2.43 + 0.1 / e.sqrt()
                } else {
                    2.55 + 0.2 / e.sqrt()
                }
            })
            .collect();
        let nu_ds = nu_group
            .new_dataset::<f64>()
            .shape([N_ENERGY])
            .create("nu")?;
        nu_ds.write_raw(&nu)?;
    }

    println!("wrote {}", path.display());
    Ok(())
}

fn write_sab(out_dir: &Path, name: &str) -> Result<(), Box<dyn std::error::Error>> {
    let path = out_dir.join(format!("{name}.h5"));
    let file = File::create(&path)?;
    string_attr(&file, "filetype", "thermal_scatt")?;
    string_attr(&file, "name", name)?;
    let temp_ds = file
        .new_dataset::<f64>()
        .shape([TEMPERATURES.len()])
        .create("temperatures")?;
    temp_ds.write_raw(&TEMPERATURES)?;
    let energy = energy_grid();
    let grid_ds = file
        .new_dataset::<f64>()
        .shape([N_ENERGY])
        .create("energy")?;
    grid_ds.write_raw(&energy)?;
    let xs: Vec<f64> = energy
        .iter()
        .map(|&e| {
            if e < 1.0 {
                4.8 + 2.0 / (0.0253 + e)
            } else {
                4.8
            }
        })
        .collect();
    let xs_ds = file
        .new_dataset::<f64>()
        .shape([N_ENERGY])
        .create("inelastic_xs")?;
    xs_ds.write_raw(&xs)?;
    println!("wrote {}", path.display());
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = std::env::args().nth(1).map_or_else(
        || PathBuf::from("crates/aether-data/tests/fixtures"),
        PathBuf::from,
    );
    std::fs::create_dir_all(&out_dir)?;

    write_nuclide(&out_dir, "U235", 233.0248, &[1, 2, 18, 102])?;
    write_nuclide(&out_dir, "U238", 236.0058, &[1, 2, 18, 102])?;
    write_nuclide(&out_dir, "O16", 15.8574, &[1, 2, 102])?;
    write_nuclide(&out_dir, "C12", 11.8969, &[1, 2, 102])?;
    write_nuclide(&out_dir, "He4", 3.9682, &[1, 2])?;
    write_sab(&out_dir, "c_Graphite")?;
    Ok(())
}
