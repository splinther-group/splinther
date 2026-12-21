//! Integration tests against tiny committed synthetic OpenMC-style fixtures.

use std::path::PathBuf;

use splinther_data::{
    FractionKind, HeliumEos, Material, MaterialSpec, NuclideFraction, NuclideLibrary,
};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
}

#[test]
fn loads_three_nuclides_and_graphite_sab() {
    let dir = fixtures_dir();
    let mut library = NuclideLibrary::new();
    for name in ["U235", "U238", "C12"] {
        library
            .load_nuclide_file(&dir.join(format!("{name}.h5")))
            .unwrap_or_else(|e| panic!("load {name}: {e}"));
    }
    library
        .load_sab_file(&dir.join("c_Graphite.h5"))
        .unwrap_or_else(|e| panic!("load sab: {e}"));

    assert!(library.len() >= 3);
    let u235 = library
        .get("U235")
        .unwrap_or_else(|| panic!("U235 missing"));
    assert!(u235.is_fissionable());
    assert_eq!(u235.temperatures.len(), 4);
    assert!((u235.temperatures[2] - 900.0).abs() < 1e-12);

    let sigma_t = u235
        .microscopic_xs(1, 0.0253, 900.0)
        .unwrap_or_else(|e| panic!("xs: {e}"));
    assert!(sigma_t > 0.0 && sigma_t.is_finite());

    // Nuclear data values should increase slightly with temperature broadening
    // in our synthetic model, and lookup must be finite everywhere.
    let low_t = u235
        .microscopic_xs(1, 1.0, 294.0)
        .unwrap_or_else(|e| panic!("xs: {e}"));
    let high_t = u235
        .microscopic_xs(1, 1.0, 1200.0)
        .unwrap_or_else(|e| panic!("xs: {e}"));
    assert!(high_t > low_t);

    let sab = library
        .get_sab("c_Graphite")
        .unwrap_or_else(|| panic!("sab missing"));
    assert_eq!(sab.name, "c_Graphite");
    assert_eq!(sab.energy.len(), 160);
}

#[test]
fn material_macroscopic_xs_and_helium_eos() {
    let dir = fixtures_dir();
    let mut library = NuclideLibrary::new();
    for name in ["U235", "U238", "O16", "C12", "He4"] {
        library
            .load_nuclide_file(&dir.join(format!("{name}.h5")))
            .unwrap_or_else(|e| panic!("load {name}: {e}"));
    }

    let spec = MaterialSpec {
        name: "graphite_matrix".to_string(),
        density_g_cm3: Some(1.74),
        temperature_k: 900.0,
        nuclides: vec![NuclideFraction {
            name: "C12".to_string(),
            fraction: 1.0,
            kind: FractionKind::Atom,
        }],
        sab: vec!["c_Graphite".to_string()],
    };
    let material = Material::from_spec(spec, &library).unwrap_or_else(|e| panic!("material: {e}"));
    let n_c = material.atom_densities()[0].1;
    // Graphite atom density at 1.74 g/cm3 is ~8.73e-2 atoms/(b cm).
    assert!((n_c - 0.087_3).abs() / 0.087_3 < 0.001, "n_c={n_c}");
    let sigma_t = material
        .macroscopic_xs(&library, 1, 0.0253, 900.0)
        .unwrap_or_else(|e| panic!("macro: {e}"));
    let micro = library
        .get("C12")
        .unwrap_or_else(|| panic!("C12 missing"))
        .microscopic_xs(1, 0.0253, 900.0)
        .unwrap_or_else(|e| panic!("micro: {e}"));
    assert!((sigma_t - n_c * micro).abs() < 1e-10);

    // Weight-fraction compact normalization check.
    let compact = MaterialSpec {
        name: "triso_compact".to_string(),
        density_g_cm3: Some(1.75),
        temperature_k: 1100.0,
        nuclides: vec![
            NuclideFraction {
                name: "U235".to_string(),
                fraction: 0.015,
                kind: FractionKind::Weight,
            },
            NuclideFraction {
                name: "U238".to_string(),
                fraction: 0.085,
                kind: FractionKind::Weight,
            },
            NuclideFraction {
                name: "O16".to_string(),
                fraction: 0.014,
                kind: FractionKind::Weight,
            },
            NuclideFraction {
                name: "C12".to_string(),
                fraction: 0.886,
                kind: FractionKind::Weight,
            },
        ],
        sab: vec!["c_Graphite".to_string()],
    };
    let compact_mat =
        Material::from_spec(compact, &library).unwrap_or_else(|e| panic!("compact: {e}"));
    assert!(compact_mat.total_atom_density() > 0.0);
    let sigma = compact_mat
        .macroscopic_xs(&library, 1, 1.0, 900.0)
        .unwrap_or_else(|e| panic!("compact macro: {e}"));
    assert!(sigma > 0.0 && sigma.is_finite());

    let rho = HeliumEos::density(7.0, 850.0).unwrap_or_else(|e| panic!("eos: {e}"));
    assert!((rho - 3.92).abs() / 3.92 < 0.005, "rho={rho}");
}
