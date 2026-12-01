//! The string scale: geometry and material of the strings of each key, and
//! the stiff-string formulas that connect tension, inharmonicity and partial
//! frequencies (DESIGN.md 5.1).
//!
//! ```text
//! μ  = wrap_ratio · ρ · π·d²/4            mass per length
//! EI = E · π·d⁴/64                        bending stiffness (core only)
//! f₀ = (1/2L)·√(T/μ),   B = π²·EI/(T·L²)
//! fₙ = n·f₀·√(1 + B·n²)
//! ```
//!
//! Squaring the last line gives `fₙ² = n²·f₀² + n⁴·C` with
//! `C = f₀²·B = π²·EI/(4·L⁴·μ)`, which does not depend on the tension. Every
//! partial therefore follows from the first one without knowing the tension:
//! `fₙ² = n²·f₁² + n²·(n² − 1)·C`. The tuning uses this form.

use std::f64::consts::PI;

use crate::config::StringsConfig;

/// Lowest key of the piano (A0).
pub const FIRST_KEY: u8 = 21;
/// Highest key of the piano (C8).
pub const LAST_KEY: u8 = 108;
/// Number of keys.
pub const KEY_COUNT: usize = 88;

/// Index of a key in per-key tables (`key - 21`).
pub fn key_index(key: u8) -> usize {
    usize::from(key - FIRST_KEY)
}

/// The strings of one key before tuning: what the scale designer chose.
///
/// All strings of a key are identical; they only differ by their mistuning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyScale {
    /// MIDI key number.
    pub key: u8,
    /// Speaking length L, m.
    pub length: f64,
    /// Diameter of the steel core d, m.
    pub core_diameter: f64,
    /// Mass per length relative to the bare core (1 for plain strings).
    pub wrap_mass_ratio: f64,
    /// Number of physical strings the hammer of this key strikes (1 to 3).
    pub string_count: usize,
    /// Mass per unit length μ, kg/m.
    pub linear_density: f64,
    /// Bending stiffness E·I of the core, N·m².
    pub bending_stiffness: f64,
}

impl KeyScale {
    /// Read the scale of one key from the configuration.
    pub fn from_config(strings: &StringsConfig, key: u8) -> Self {
        let length = strings.speaking_length_m.eval_key(key);
        let core_diameter = strings.core_diameter_m.eval_key(key);
        let wrap_mass_ratio = strings.wrap_mass_ratio.eval_key(key);
        let string_count = strings
            .strings_per_key
            .eval_key(key)
            .round()
            .clamp(1.0, 3.0) as usize;
        let d2 = core_diameter * core_diameter;
        KeyScale {
            key,
            length,
            core_diameter,
            wrap_mass_ratio,
            string_count,
            linear_density: wrap_mass_ratio * strings.density_kg_m3 * PI * d2 / 4.0,
            bending_stiffness: strings.youngs_modulus_pa * PI * d2 * d2 / 64.0,
        }
    }

    /// The stiffness term `C = π²·EI/(4·L⁴·μ)` in `fₙ² = n²·f₀² + n⁴·C`, Hz².
    pub fn stiffness_term(&self) -> f64 {
        let l2 = self.length * self.length;
        PI * PI * self.bending_stiffness / (4.0 * l2 * l2 * self.linear_density)
    }

    /// The tension that puts the first partial at `first_partial_hz`, N.
    ///
    /// From `f₁² = T/(4·L²·μ) + C`. The result is not positive when the
    /// bending stiffness alone already lifts the first partial above the
    /// requested frequency; the caller has to reject that.
    pub fn tension_for_first_partial(&self, first_partial_hz: f64) -> f64 {
        4.0 * self.length
            * self.length
            * self.linear_density
            * (first_partial_hz * first_partial_hz - self.stiffness_term())
    }

    /// Fundamental `f₀ = (1/2L)·√(T/μ)` of the same string without stiffness, Hz.
    pub fn ideal_fundamental(&self, tension: f64) -> f64 {
        (tension / self.linear_density).sqrt() / (2.0 * self.length)
    }

    /// Inharmonicity coefficient `B = π²·EI/(T·L²)`.
    pub fn inharmonicity(&self, tension: f64) -> f64 {
        PI * PI * self.bending_stiffness / (tension * self.length * self.length)
    }

    /// Frequency of partial `n` at the given tension, `n·f₀·√(1 + B·n²)`, Hz.
    pub fn partial_frequency(&self, tension: f64, n: u32) -> f64 {
        let n = f64::from(n);
        n * self.ideal_fundamental(tension) * (1.0 + self.inharmonicity(tension) * n * n).sqrt()
    }

    /// Frequency of partial `n` of the string whose first partial is at
    /// `first_partial_hz`: `fₙ² = n²·f₁² + n²·(n² − 1)·C`, Hz.
    pub fn partial_from_first(&self, first_partial_hz: f64, n: u32) -> f64 {
        let n2 = f64::from(n) * f64::from(n);
        (n2 * first_partial_hz * first_partial_hz + n2 * (n2 - 1.0) * self.stiffness_term()).sqrt()
    }
}

/// The scale of all 88 keys, index `key - 21`.
pub fn build_scale(strings: &StringsConfig) -> Vec<KeyScale> {
    (FIRST_KEY..=LAST_KEY)
        .map(|key| KeyScale::from_config(strings, key))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curve::Curve;

    /// A middle C with round numbers that can be followed by hand.
    fn middle_c() -> KeyScale {
        let strings = StringsConfig {
            speaking_length_m: Curve::constant(0.62),
            core_diameter_m: Curve::constant(1.0e-3),
            wrap_mass_ratio: Curve::constant(1.0),
            strings_per_key: Curve::constant(3.0),
            youngs_modulus_pa: 2.0e11,
            density_kg_m3: 7850.0,
            ..StringsConfig::default()
        };
        KeyScale::from_config(&strings, 60)
    }

    #[test]
    fn mass_and_stiffness_match_hand_computation() {
        let s = middle_c();
        // μ = 7850 · π · (10⁻³)² / 4 = 7850 · 7.853 981 634·10⁻⁷
        assert!((s.linear_density - 6.165_375_583e-3).abs() < 1e-11);
        // EI = 2·10¹¹ · π · 10⁻¹² / 64 = 2·10¹¹ · 4.908 738 521·10⁻¹⁴
        assert!((s.bending_stiffness - 9.817_477_042e-3).abs() < 1e-11);
        assert_eq!(s.string_count, 3);
        assert_eq!(s.length, 0.62);
    }

    #[test]
    fn tension_inharmonicity_and_partials_match_hand_computation() {
        let s = middle_c();
        // Hand computation for T = 650 N:
        //   f₀ = √(650 / 6.165 375 583·10⁻³) / 1.24 = 324.695 978 / 1.24 = 261.851 595 Hz
        //   B  = π² · 9.817 477 042·10⁻³ / (650 · 0.3844) = 0.096 894 615 / 249.86 = 3.877 956·10⁻⁴
        let t = 650.0;
        let f0 = s.ideal_fundamental(t);
        let b = s.inharmonicity(t);
        assert!((f0 - 261.851_595).abs() < 1e-5, "f0 = {f0}");
        assert!((b - 3.877_956e-4).abs() < 1e-9, "B = {b}");
        // f₁  = f₀·√(1 + B)        = 261.851 595 · 1.000 193 879 = 261.902 363
        // f₂  = 2·f₀·√(1 + 4B)     = 523.703 191 · 1.000 775 291 = 524.109 213
        // f₁₀ = 10·f₀·√(1 + 100B)  = 2618.515 95 · 1.019 205 358 = 2668.805 49
        assert!((s.partial_frequency(t, 1) - 261.902_363).abs() < 1e-5);
        assert!((s.partial_frequency(t, 2) - 524.109_213).abs() < 1e-5);
        assert!((s.partial_frequency(t, 10) - 2_668.805_49).abs() < 1e-4);
    }

    #[test]
    fn tension_solve_puts_the_first_partial_on_target() {
        let s = middle_c();
        for target in [200.0, 261.625_565, 440.0] {
            let t = s.tension_for_first_partial(target);
            assert!(t > 0.0);
            let f1 = s.partial_frequency(t, 1);
            assert!((f1 / target - 1.0).abs() < 1e-13, "{f1} vs {target}");
        }
    }

    #[test]
    fn both_partial_formulas_agree() {
        let s = middle_c();
        let f1 = 261.625_565;
        let t = s.tension_for_first_partial(f1);
        for n in [1, 2, 3, 7, 20, 40] {
            let a = s.partial_frequency(t, n);
            let b = s.partial_from_first(f1, n);
            assert!((a / b - 1.0).abs() < 1e-12, "partial {n}: {a} vs {b}");
        }
    }

    #[test]
    fn wrapping_adds_mass_but_no_stiffness() {
        let strings = StringsConfig {
            wrap_mass_ratio: Curve::constant(4.0),
            core_diameter_m: Curve::constant(1.2e-3),
            ..StringsConfig::default()
        };
        let wound = KeyScale::from_config(&strings, 30);
        let plain = KeyScale::from_config(
            &StringsConfig {
                wrap_mass_ratio: Curve::constant(1.0),
                ..strings.clone()
            },
            30,
        );
        assert!((wound.linear_density / plain.linear_density - 4.0).abs() < 1e-12);
        assert_eq!(wound.bending_stiffness, plain.bending_stiffness);
    }

    #[test]
    fn string_counts_follow_the_config() {
        let strings = StringsConfig {
            strings_per_key: Curve::step(&[(21.0, 1.0), (30.0, 2.0), (50.0, 3.0)]),
            ..StringsConfig::default()
        };
        let scale = build_scale(&strings);
        assert_eq!(scale.len(), KEY_COUNT);
        for s in &scale {
            let expected = match s.key {
                21..=29 => 1,
                30..=49 => 2,
                _ => 3,
            };
            assert_eq!(s.string_count, expected, "key {}", s.key);
            assert_eq!(scale[key_index(s.key)].key, s.key);
        }
    }
}
