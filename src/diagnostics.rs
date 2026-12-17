//! Mesh-spacing regularity and shifted-force Yukawa truncation diagnostics.
//!
//! Directly instruments the quantitative caveats documented in `README.md`:
//! - Minimum pairwise node separation `min_{i<j} r_{ij}` (coincidence / collapse detector),
//! - Nearest-neighbor distance distribution (`mean`, `std`, coefficient of variation `cv`),
//! - Shifted-force complete-monotonicity truncation bound `exp(-kappa * rc)`,
//! - Total Yukawa pair energy over all `(i, j)` pairs within cutoff `rc`.

use crate::potential::Yukawa;

/// Quantitative spacing and potential diagnostics for a 2D mesh node set.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshQualityReport {
    pub num_nodes: usize,
    pub min_pair_distance: f64,
    pub nn_mean_distance: f64,
    pub nn_std_distance: f64,
    pub nn_spacing_cv: f64,
    pub total_yukawa_energy: f64,
    pub cutoff_monotonicity_bound: f64,
}

/// Compute exact 2D mesh spacing uniformity and Yukawa energy diagnostics.
///
/// Expects flat interleaved coordinates `[x0, y0, x1, y1, ...]`. Returns `Err` if
/// `coords.len()` is odd, has fewer than 2 nodes, or contains non-finite values.
pub fn analyze_mesh_quality(coords: &[f64], yukawa: &Yukawa) -> Result<MeshQualityReport, &'static str> {
    if coords.len() % 2 != 0 {
        return Err("coords length must be even ([x0, y0, ...])");
    }
    let n = coords.len() / 2;
    if n < 2 {
        return Err("at least 2 nodes are required to compute pairwise diagnostics");
    }
    if !coords.iter().all(|v| v.is_finite()) {
        return Err("all node coordinates must be finite");
    }
    if !yukawa.kappa.is_finite() || !yukawa.rc.is_finite() || yukawa.kappa <= 0.0 || yukawa.rc <= 0.0 {
        return Err("Yukawa parameters kappa and rc must be finite and positive");
    }

    let mut min_pair = f64::INFINITY;
    let mut nn_dists = vec![f64::INFINITY; n];
    let mut total_energy = 0.0;

    for i in 0..n {
        let (xi, yi) = (coords[2 * i], coords[2 * i + 1]);
        for j in (i + 1)..n {
            let dx = xi - coords[2 * j];
            let dy = yi - coords[2 * j + 1];
            let r = (dx * dx + dy * dy).sqrt();
            if r < min_pair {
                min_pair = r;
            }
            if r < nn_dists[i] {
                nn_dists[i] = r;
            }
            if r < nn_dists[j] {
                nn_dists[j] = r;
            }
            if r > 0.0 && r < yukawa.rc {
                total_energy += yukawa.pair(r).0;
            }
        }
    }

    let nn_mean = nn_dists.iter().sum::<f64>() / (n as f64);
    let nn_var = nn_dists
        .iter()
        .map(|&d| (d - nn_mean) * (d - nn_mean))
        .sum::<f64>()
        / (n as f64);
    let nn_std = nn_var.sqrt();
    let nn_cv = if nn_mean > 0.0 { nn_std / nn_mean } else { f64::INFINITY };

    Ok(MeshQualityReport {
        num_nodes: n,
        min_pair_distance: min_pair,
        nn_mean_distance: nn_mean,
        nn_std_distance: nn_std,
        nn_spacing_cv: nn_cv,
        total_yukawa_energy: total_energy,
        cutoff_monotonicity_bound: (-yukawa.kappa * yukawa.rc).exp(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regular_equilateral_triangle_has_zero_spacing_cv_and_exact_cutoff_bound() {
        let s = 1.0_f64;
        let coords = [0.0, 0.0, s, 0.0, 0.5 * s, 0.5 * 3.0_f64.sqrt() * s];
        let y = Yukawa { kappa: 2.0, rc: 10.0 };
        let rep = analyze_mesh_quality(&coords, &y).unwrap();

        assert_eq!(rep.num_nodes, 3);
        assert!((rep.min_pair_distance - 1.0).abs() < 1e-12);
        assert!((rep.nn_mean_distance - 1.0).abs() < 1e-12);
        assert!(rep.nn_spacing_cv < 1e-12);
        assert!(rep.total_yukawa_energy > 0.0);
        assert!((rep.cutoff_monotonicity_bound - (-20.0_f64).exp()).abs() < 1e-15);
    }

    #[test]
    fn clustered_mesh_has_strictly_higher_energy_and_cv_than_uniform_grid() {
        let y = Yukawa { kappa: 1.5, rc: 12.0 };
        let uniform = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let clustered = [0.0, 0.0, 0.15, 0.0, 0.0, 1.0, 1.0, 1.0];

        let r_unif = analyze_mesh_quality(&uniform, &y).unwrap();
        let r_clus = analyze_mesh_quality(&clustered, &y).unwrap();

        assert!(r_clus.min_pair_distance < r_unif.min_pair_distance);
        assert!(r_clus.nn_spacing_cv > r_unif.nn_spacing_cv);
        assert!(r_clus.total_yukawa_energy > r_unif.total_yukawa_energy);
    }

    #[test]
    fn negative_controls_reject_odd_nan_and_singleton_inputs() {
        let y = Yukawa { kappa: 1.0, rc: 5.0 };
        assert!(analyze_mesh_quality(&[0.0, 0.0, 1.0], &y).is_err());
        assert!(analyze_mesh_quality(&[0.0, 0.0], &y).is_err());
        assert!(analyze_mesh_quality(&[0.0, f64::NAN, 1.0, 0.0], &y).is_err());
        assert!(analyze_mesh_quality(&[0.0, 0.0, 1.0, 0.0], &Yukawa { kappa: -1.0, rc: 5.0 }).is_err());
    }
}
