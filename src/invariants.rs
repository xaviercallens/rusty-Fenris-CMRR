//! Exact 2D deformation-gradient & right Cauchy-Green (`C = F^T F`) quality invariants
//! for post-relaxation mesh element orientation and non-inversion checks.

/// Compute `(trace(C), det(C))` for `C = F^T F` given a 2x2 deformation gradient
/// `F = [[f00, f01], [f10, f11]]`.
///
/// Returns `None` if `F` is singular, inverted (`det(F) <= 0`), or non-finite.
pub fn cauchy_green_2x2_invariants(f00: f64, f01: f64, f10: f64, f11: f64) -> Option<(f64, f64)> {
    if !(f00.is_finite() && f01.is_finite() && f10.is_finite() && f11.is_finite()) {
        return None;
    }
    let det_f = f00 * f11 - f01 * f10;
    if det_f <= 0.0 {
        return None;
    }
    let tr_c = f00 * f00 + f01 * f01 + f10 * f10 + f11 * f11;
    Some((tr_c, det_f * det_f))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_orientation_preserving_deformation_and_computes_exact_invariants() {
        let (tr, det) = cauchy_green_2x2_invariants(2.0, 0.0, 0.0, 3.0).expect("valid element");
        assert!((tr - 13.0).abs() < 1e-12);
        assert!((det - 36.0).abs() < 1e-12);
    }

    #[test]
    fn rejects_inverted_singular_and_nan_elements() {
        assert_eq!(cauchy_green_2x2_invariants(1.0, 0.0, 0.0, -1.0), None);
        assert_eq!(cauchy_green_2x2_invariants(1.0, 2.0, 2.0, 4.0), None);
        assert_eq!(cauchy_green_2x2_invariants(f64::NAN, 0.0, 0.0, 1.0), None);
    }
}
