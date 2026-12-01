//! Dampers (DESIGN.md 5.4).
//!
//! A damper is a viscous resistance `R` spread evenly over a length `ℓ` of
//! string centred at `x_D`. Projecting the force density `−(R/ℓ)·u̇` on mode
//! `n` of a string of mass per length `μ` and length `L` adds the decay rate
//!
//! ```text
//! σₙᴰ = (R/(μ·L)) · ⟨sin²(kₙ·x)⟩ over the damper
//!     = (R/(μ·L)) · [ 1/2 − cos(2·kₙ·x_D)·sin(kₙ·ℓ)/(2·kₙ·ℓ) ],   kₙ = n·π/L
//! ```
//!
//! The coupling between modes that a localized damper also causes is ignored.

use std::f64::consts::PI;

use crate::config::DampersConfig;

use super::sinc;

/// The damper of one string, placed on that string.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Damper {
    /// Viscous resistance R of the whole damper, N·s/m.
    pub resistance: f64,
    /// Centre of the covered stretch x_D, metres from the agraffe.
    pub centre: f64,
    /// Length of string covered ℓ, m.
    pub extent: f64,
}

impl Damper {
    /// The damper of a string of `key` with speaking length `length`, or
    /// `None` for keys above `last_damped_key`.
    ///
    /// A damper that would reach past an end of the string is cut off there.
    pub fn from_config(dampers: &DampersConfig, key: u8, length: f64) -> Option<Damper> {
        if key > dampers.last_damped_key {
            return None;
        }
        let centre = dampers.position * length;
        let half = 0.5 * dampers.length_m.eval_key(key);
        let start = (centre - half).max(0.0);
        let end = (centre + half).min(length);
        Some(Damper {
            resistance: dampers.resistance_n_s_per_m.eval_key(key),
            centre: 0.5 * (start + end),
            extent: end - start,
        })
    }

    /// Extra decay rate of mode `n` (1-based) with the damper fully down, 1/s,
    /// for a string of mass per length `linear_density` and length `length`.
    pub fn modal_decay(&self, linear_density: f64, length: f64, n: usize) -> f64 {
        let k = n as f64 * PI / length;
        let mean_sin_squared = 0.5 - 0.5 * (2.0 * k * self.centre).cos() * sinc(k * self.extent);
        self.resistance / (linear_density * length) * mean_sin_squared
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curve::Curve;

    /// Mean of `sin²(kₙ·x)` over the damper by the midpoint rule.
    fn mean_sin_squared(damper: &Damper, length: f64, n: usize) -> f64 {
        let k = n as f64 * PI / length;
        let steps = 20_000;
        let start = damper.centre - 0.5 * damper.extent;
        let dx = damper.extent / steps as f64;
        (0..steps)
            .map(|i| (k * (start + (i as f64 + 0.5) * dx)).sin().powi(2))
            .sum::<f64>()
            / steps as f64
    }

    #[test]
    fn modal_decay_matches_numerical_average() {
        let (mu, length) = (6.2e-3, 0.62);
        let damper = Damper {
            resistance: 0.4,
            centre: 0.2 * length,
            extent: 0.035,
        };
        for n in [1, 2, 3, 5, 10, 17, 40] {
            let expected = damper.resistance / (mu * length) * mean_sin_squared(&damper, length, n);
            let got = damper.modal_decay(mu, length, n);
            assert!(
                (got - expected).abs() < 1e-7 * expected.max(1.0),
                "mode {n}: {got} vs {expected}"
            );
            assert!(got >= 0.0);
        }
    }

    #[test]
    fn a_mode_with_a_node_under_the_damper_is_damped_least() {
        let (mu, length) = (6.2e-3, 0.62);
        let damper = Damper {
            resistance: 0.4,
            centre: 0.2 * length,
            extent: 0.02,
        };
        // Mode 5 has a node at L/5, modes 2 and 3 an antinode nearby.
        let node = damper.modal_decay(mu, length, 5);
        assert!(node < 0.2 * damper.modal_decay(mu, length, 2));
        assert!(node < 0.2 * damper.modal_decay(mu, length, 3));
    }

    #[test]
    fn keys_above_the_last_damped_key_have_no_damper() {
        let dampers = DampersConfig {
            last_damped_key: 88,
            ..DampersConfig::default()
        };
        assert!(Damper::from_config(&dampers, 88, 0.1).is_some());
        assert!(Damper::from_config(&dampers, 89, 0.1).is_none());
    }

    #[test]
    fn a_damper_is_cut_off_at_the_string_ends() {
        let dampers = DampersConfig {
            position: 0.1,
            length_m: Curve::constant(0.05),
            ..DampersConfig::default()
        };
        // Centre at 10 mm, half length 25 mm: only 0 to 35 mm is on the string.
        let damper = Damper::from_config(&dampers, 60, 0.1).unwrap();
        assert!((damper.extent - 0.035).abs() < 1e-15);
        assert!((damper.centre - 0.0175).abs() < 1e-15);
        // Whole string covered: every mode sees the mean of sin², one half.
        let dampers = DampersConfig {
            position: 0.5,
            length_m: Curve::constant(0.5),
            ..DampersConfig::default()
        };
        let damper = Damper::from_config(&dampers, 60, 0.1).unwrap();
        let rate = damper.modal_decay(5e-3, 0.1, 3);
        assert!((rate - 0.5 * damper.resistance / (5e-3 * 0.1)).abs() < 1e-9);
    }
}
