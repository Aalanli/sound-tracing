//! Strings: one [`StringModel`] per key, physical string and polarization
//! (DESIGN.md 5.1).
//!
//! Each physical string gets the tension that puts its first partial on the
//! tuning target of its key, offset by a random mistuning. The partials
//! follow from the stiff-string formula, their decay rates from the loss
//! curves and the damper.

use std::f64::consts::PI;

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::config::{PianoConfig, StringsConfig};
use crate::error::{Error, Result};
use crate::stage::{Polarization, StringMode, StringModel};

use super::dampers::Damper;
use super::scale::{KEY_COUNT, KeyScale, key_index};
use super::tuning::cents_to_ratio;

/// The strings of the whole piano and how they group into keys.
#[derive(Clone, Debug, PartialEq)]
pub struct StringSet {
    /// Every simulated string polarization, ordered by key, then physical
    /// string, then polarization (vertical first).
    pub strings: Vec<StringModel>,
    /// `groups[key - 21][i]` lists the indices into `strings` of the
    /// polarizations of physical string `i` of that key, vertical first.
    pub groups: Vec<Vec<Vec<usize>>>,
}

/// A standard normal variate by the Box-Muller transform.
fn standard_normal(rng: &mut ChaCha8Rng) -> f64 {
    // `random` is uniform on [0, 1); the logarithm needs (0, 1].
    let u1 = 1.0 - rng.random::<f64>();
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

/// Random mistuning of each physical string relative to the tuning target of
/// its key, cents: `result[key - 21][string]`.
///
/// The offsets of one key are drawn from a normal distribution, shifted so
/// that their mean is zero (the tuner sets the pitch of the unison as a
/// whole) and rescaled so that each still has the standard deviation
/// `unison_detune_cents`. A single string is exactly on target.
///
/// Three variates are consumed per key whatever its number of strings, so
/// changing the stringing of one key leaves the mistuning of the others
/// untouched.
pub fn unison_offsets_cents(strings: &StringsConfig, scale: &[KeyScale]) -> Vec<Vec<f64>> {
    let mut rng = ChaCha8Rng::seed_from_u64(strings.seed);
    scale
        .iter()
        .map(|key_scale| {
            let draws: [f64; 3] = std::array::from_fn(|_| standard_normal(&mut rng));
            let n = key_scale.string_count;
            if n < 2 {
                return vec![0.0; n];
            }
            let mean = draws[..n].iter().sum::<f64>() / n as f64;
            // Removing the sample mean shrinks the variance by (n − 1)/n.
            let rescale = (n as f64 / (n as f64 - 1.0)).sqrt();
            draws[..n]
                .iter()
                .map(|z| (z - mean) * rescale * strings.unison_detune_cents)
                .collect()
        })
        .collect()
}

/// Number of partials a string of `scale` at `tension` is given: those with
/// `n ≤ max_partials` and `frequency_ratio·fₙ ≤ max_frequency_hz`.
pub(super) fn partial_count(
    strings: &StringsConfig,
    scale: &KeyScale,
    tension: f64,
    frequency_ratio: f64,
) -> usize {
    (1..=strings.max_partials)
        .take_while(|&n| {
            frequency_ratio * scale.partial_frequency(tension, n as u32) <= strings.max_frequency_hz
        })
        .count()
}

/// The modes of one polarization: partials `n = 1, 2, …` while
/// `fₙ ≤ max_frequency_hz` and `n ≤ max_partials`.
///
/// `frequency_ratio` multiplies every partial (the detuning of the horizontal
/// polarization).
fn string_modes(
    strings: &StringsConfig,
    scale: &KeyScale,
    tension: f64,
    frequency_ratio: f64,
    damper: Option<&Damper>,
) -> Vec<StringMode> {
    let loss_constant = strings.loss_constant.eval_key(scale.key);
    let loss_quadratic = strings.loss_quadratic.eval_key(scale.key);
    let mut modes = Vec::new();
    for n in 1..=partial_count(strings, scale, tension, frequency_ratio) {
        let frequency = frequency_ratio * scale.partial_frequency(tension, n as u32);
        let omega = 2.0 * PI * frequency;
        modes.push(StringMode {
            omega,
            decay: loss_constant + loss_quadratic * omega * omega,
            damper_decay: damper.map_or(0.0, |d| {
                d.modal_decay(scale.linear_density, scale.length, n)
            }),
        });
    }
    modes
}

/// Build every string of the piano.
///
/// `scale` and `first_partials` hold one entry per key (index `key - 21`);
/// `first_partials` are the tuning targets of [`super::tuning::first_partials`].
pub fn build_strings(
    piano: &PianoConfig,
    scale: &[KeyScale],
    first_partials: &[f64],
) -> Result<StringSet> {
    assert_eq!(scale.len(), KEY_COUNT);
    assert_eq!(first_partials.len(), KEY_COUNT);
    let config = &piano.strings;
    let offsets = unison_offsets_cents(config, scale);
    let horizontal_ratio = cents_to_ratio(config.horizontal_detune_cents);

    let mut strings = Vec::new();
    let mut groups = Vec::with_capacity(KEY_COUNT);
    for key_scale in scale {
        let key = key_scale.key;
        let index = key_index(key);
        let damper = Damper::from_config(&piano.dampers, key, key_scale.length);
        let strike_position = piano.hammers.strike_position.eval_key(key) * key_scale.length;

        let mut key_groups = Vec::with_capacity(key_scale.string_count);
        for &offset in &offsets[index] {
            let target = first_partials[index] * cents_to_ratio(offset);
            let tension = key_scale.tension_for_first_partial(target);
            if !(tension > 0.0 && tension.is_finite()) {
                return Err(Error::Config(format!(
                    "piano.strings: key {key} cannot be tuned to {target:.2} Hz; a string of \
                     length {} m and core diameter {} m is too stiff for that pitch",
                    key_scale.length, key_scale.core_diameter
                )));
            }
            let polarization = |polarization, bridge_coupling, frequency_ratio| StringModel {
                key,
                polarization,
                length: key_scale.length,
                tension,
                linear_density: key_scale.linear_density,
                bending_stiffness: key_scale.bending_stiffness,
                strike_position,
                bridge_point: index,
                bridge_coupling,
                modes: string_modes(config, key_scale, tension, frequency_ratio, damper.as_ref()),
            };

            let mut group = vec![strings.len()];
            strings.push(polarization(Polarization::Vertical, 1.0, 1.0));
            if config.horizontal_polarization {
                group.push(strings.len());
                strings.push(polarization(
                    Polarization::Horizontal,
                    config.horizontal_bridge_coupling,
                    horizontal_ratio,
                ));
            }
            key_groups.push(group);
        }
        groups.push(key_groups);
    }
    Ok(StringSet { strings, groups })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curve::Curve;
    use crate::instrument::build::scale::{FIRST_KEY, LAST_KEY, build_scale};
    use crate::instrument::build::tuning::{cents, first_partials};

    fn build(piano: &PianoConfig) -> (Vec<KeyScale>, Vec<f64>, StringSet) {
        let scale = build_scale(&piano.strings);
        let targets = first_partials(&piano.tuning, &scale).unwrap();
        let set = build_strings(piano, &scale, &targets).unwrap();
        (scale, targets, set)
    }

    fn first_partial_hz(string: &StringModel) -> f64 {
        string.modes[0].omega / (2.0 * PI)
    }

    #[test]
    fn default_scale_meets_the_literature_targets() {
        let piano = PianoConfig::default();
        let (scale, _, set) = build(&piano);
        let vertical = |key: u8| &set.strings[set.groups[key_index(key)][0][0]];

        let middle_c = vertical(60);
        let b = scale[key_index(60)].inharmonicity(middle_c.tension);
        assert!(
            (600.0..=800.0).contains(&middle_c.tension),
            "middle C tension {}",
            middle_c.tension
        );
        assert!((3e-4..=5e-4).contains(&b), "middle C inharmonicity {b}");

        for string in &set.strings {
            assert!(
                (400.0..=1800.0).contains(&string.tension),
                "key {} tension {}",
                string.key,
                string.tension
            );
        }
        let top = scale[key_index(108)].inharmonicity(vertical(108).tension);
        assert!((5e-3..=5e-2).contains(&top), "C8 inharmonicity {top}");
        // Inharmonicity rises steadily through the plain-wire treble.
        for key in 60..LAST_KEY {
            let here = scale[key_index(key)].inharmonicity(vertical(key).tension);
            let above = scale[key_index(key + 1)].inharmonicity(vertical(key + 1).tension);
            assert!(above > here, "key {key}");
        }
    }

    #[test]
    fn first_partials_sit_on_the_tuning_targets() {
        let piano = PianoConfig::default();
        let (_, targets, set) = build(&piano);
        let mut worst: f64 = 0.0;
        for key in FIRST_KEY..=LAST_KEY {
            let group = &set.groups[key_index(key)];
            let offsets: Vec<f64> = group
                .iter()
                .map(|g| cents(first_partial_hz(&set.strings[g[0]]) / targets[key_index(key)]))
                .collect();
            let mean = offsets.iter().sum::<f64>() / offsets.len() as f64;
            assert!(mean.abs() < 0.05, "key {key}: mean offset {mean} cents");
            assert!(mean.abs() < 1e-9, "key {key}: mean offset {mean} cents");
            if offsets.len() == 1 {
                assert!(offsets[0].abs() < 1e-9);
            }
            worst = worst.max(mean.abs());
        }
        println!("largest mean offset of a key from its tuning target: {worst:.2e} cents");
    }

    #[test]
    fn unison_mistuning_has_the_configured_spread() {
        let mut piano = PianoConfig::default();
        piano.strings.unison_detune_cents = 0.7;
        let mut squares = 0.0;
        let mut count = 0usize;
        // Several seeds, to bring the sampling error of the estimate down.
        for seed in 0..20 {
            piano.strings.seed = seed;
            let (_, targets, set) = build(&piano);
            for (index, group) in set.groups.iter().enumerate() {
                if group.len() < 2 {
                    continue;
                }
                for g in group {
                    let offset = cents(first_partial_hz(&set.strings[g[0]]) / targets[index]);
                    squares += offset * offset;
                    count += 1;
                }
            }
        }
        let rms = (squares / count as f64).sqrt();
        println!("rms mistuning of {count} strings: {rms:.4} cents (configured 0.7)");
        assert!((rms / 0.7 - 1.0).abs() < 0.05, "rms mistuning {rms} cents");
    }

    #[test]
    fn zero_detune_puts_every_string_on_target() {
        let mut piano = PianoConfig::default();
        piano.strings.unison_detune_cents = 0.0;
        let (_, targets, set) = build(&piano);
        for string in set
            .strings
            .iter()
            .filter(|s| s.polarization == Polarization::Vertical)
        {
            let offset = cents(first_partial_hz(string) / targets[key_index(string.key)]);
            assert!(offset.abs() < 1e-9);
        }
    }

    #[test]
    fn mistuning_is_reproducible_and_depends_on_the_seed() {
        let piano = PianoConfig::default();
        let (_, _, a) = build(&piano);
        let (_, _, b) = build(&piano);
        assert_eq!(a, b);
        let mut other = piano.clone();
        other.strings.seed += 1;
        let (_, _, c) = build(&other);
        assert_ne!(a, c);
        // The seed only moves the strings of multi-string keys.
        assert_eq!(a.groups, c.groups);
        assert_eq!(a.strings[0], c.strings[0]);
    }

    #[test]
    fn modes_follow_the_stiff_string_formula() {
        let piano = PianoConfig::default();
        let (scale, _, set) = build(&piano);
        for string in set
            .strings
            .iter()
            .filter(|s| s.polarization == Polarization::Vertical)
        {
            let s = &scale[key_index(string.key)];
            let f0 = (string.tension / string.linear_density).sqrt() / (2.0 * string.length);
            let b = PI * PI * string.bending_stiffness
                / (string.tension * string.length * string.length);
            assert_eq!(string.linear_density, s.linear_density);
            for (i, mode) in string.modes.iter().enumerate() {
                let n = (i + 1) as f64;
                let expected = 2.0 * PI * n * f0 * (1.0 + b * n * n).sqrt();
                assert!((mode.omega / expected - 1.0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn modes_are_sorted_and_truncated() {
        let mut piano = PianoConfig::default();
        piano.strings.max_frequency_hz = 6_000.0;
        piano.strings.max_partials = 40;
        let (scale, _, set) = build(&piano);
        let limit = 2.0 * PI * 6_000.0;
        let mut capped_by_count = 0;
        let mut capped_by_frequency = 0;
        for string in &set.strings {
            assert!(!string.modes.is_empty());
            assert!(string.modes.len() <= 40);
            assert!(string.modes.windows(2).all(|w| w[1].omega > w[0].omega));
            assert!(string.modes.iter().all(|m| m.omega <= limit));
            // The next partial would have broken one of the two limits.
            let ratio = match string.polarization {
                Polarization::Vertical => 1.0,
                Polarization::Horizontal => cents_to_ratio(piano.strings.horizontal_detune_cents),
            };
            let next = ratio
                * scale[key_index(string.key)]
                    .partial_frequency(string.tension, string.modes.len() as u32 + 1);
            if string.modes.len() == 40 {
                capped_by_count += 1;
            } else {
                assert!(next > 6_000.0, "key {}", string.key);
                capped_by_frequency += 1;
            }
        }
        assert!(capped_by_count > 0 && capped_by_frequency > 0);
    }

    #[test]
    fn a_string_above_the_frequency_limit_has_no_modes() {
        let mut piano = PianoConfig::default();
        piano.strings.max_frequency_hz = 3_000.0;
        let (scale, _, set) = build(&piano);
        for string in &set.strings {
            let ratio = match string.polarization {
                Polarization::Vertical => 1.0,
                Polarization::Horizontal => cents_to_ratio(piano.strings.horizontal_detune_cents),
            };
            let first = ratio * scale[key_index(string.key)].partial_frequency(string.tension, 1);
            assert_eq!(
                string.modes.is_empty(),
                first > 3_000.0,
                "key {}",
                string.key
            );
        }
        let silent = |key: u8| {
            set.groups[key_index(key)]
                .iter()
                .flatten()
                .all(|&i| set.strings[i].modes.is_empty())
        };
        assert!(silent(108) && silent(104));
        assert!(!silent(100) && !silent(60));
    }

    #[test]
    fn string_counts_and_grouping_follow_the_config() {
        let mut piano = PianoConfig::default();
        piano.strings.strings_per_key = Curve::step(&[(21.0, 1.0), (35.0, 2.0), (50.0, 3.0)]);
        for horizontal in [true, false] {
            piano.strings.horizontal_polarization = horizontal;
            let (_, _, set) = build(&piano);
            let per_string = if horizontal { 2 } else { 1 };
            let mut next = 0;
            for key in FIRST_KEY..=LAST_KEY {
                let expected = match key {
                    21..=34 => 1,
                    35..=49 => 2,
                    _ => 3,
                };
                let group = &set.groups[key_index(key)];
                assert_eq!(group.len(), expected, "key {key}");
                for polarizations in group {
                    assert_eq!(polarizations.len(), per_string);
                    for (p, &index) in polarizations.iter().enumerate() {
                        // Strings are stored in order, without gaps.
                        assert_eq!(index, next);
                        next += 1;
                        let string = &set.strings[index];
                        assert_eq!(string.key, key);
                        assert_eq!(string.bridge_point, key_index(key));
                        let expected = if p == 0 {
                            Polarization::Vertical
                        } else {
                            Polarization::Horizontal
                        };
                        assert_eq!(string.polarization, expected);
                    }
                }
            }
            assert_eq!(next, set.strings.len());
        }
    }

    #[test]
    fn horizontal_polarization_is_detuned_and_weakly_coupled() {
        let mut piano = PianoConfig::default();
        piano.strings.horizontal_detune_cents = 0.4;
        piano.strings.horizontal_bridge_coupling = 0.25;
        let (_, _, set) = build(&piano);
        for group in set.groups.iter().flatten() {
            let (v, h) = (&set.strings[group[0]], &set.strings[group[1]]);
            assert_eq!(v.bridge_coupling, 1.0);
            assert_eq!(h.bridge_coupling, 0.25);
            assert_eq!(v.tension, h.tension);
            assert_eq!(v.strike_position, h.strike_position);
            for (a, b) in v.modes.iter().zip(&h.modes) {
                assert!((cents(b.omega / a.omega) - 0.4).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn decay_follows_the_loss_curves() {
        let piano = PianoConfig::default();
        let (_, _, set) = build(&piano);
        for string in &set.strings {
            let s0 = piano.strings.loss_constant.eval_key(string.key);
            let s1 = piano.strings.loss_quadratic.eval_key(string.key);
            for mode in &string.modes {
                let expected = s0 + s1 * mode.omega * mode.omega;
                assert!((mode.decay - expected).abs() <= 1e-12 * expected);
                assert!(mode.decay > 0.0);
            }
        }
    }

    #[test]
    fn strike_position_is_in_metres_from_the_agraffe() {
        let piano = PianoConfig::default();
        let (_, _, set) = build(&piano);
        for string in &set.strings {
            let fraction = piano.hammers.strike_position.eval_key(string.key);
            assert!((string.strike_position - fraction * string.length).abs() < 1e-15);
            assert!(string.strike_position > 0.0 && string.strike_position < 0.5 * string.length);
        }
    }

    #[test]
    fn damper_decay_matches_a_numerical_average_over_the_damper() {
        let piano = PianoConfig::default();
        let (_, _, set) = build(&piano);
        let mut worst: f64 = 0.0;
        for key in [21u8, 40, 60, 75, piano.dampers.last_damped_key] {
            let string = &set.strings[set.groups[key_index(key)][0][0]];
            let (length, mu) = (string.length, string.linear_density);
            let centre = piano.dampers.position * length;
            let extent = piano.dampers.length_m.eval_key(key);
            let resistance = piano.dampers.resistance_n_s_per_m.eval_key(key);
            assert!(
                centre - 0.5 * extent > 0.0,
                "the default damper fits on the string"
            );
            let count = string.modes.len();
            assert!(count >= 2);
            for n in [1, 2, 5.min(count), 9.min(count), count] {
                let k = n as f64 * PI / length;
                let steps = 20_000;
                let dx = extent / steps as f64;
                let mean = (0..steps)
                    .map(|i| {
                        (k * (centre - 0.5 * extent + (i as f64 + 0.5) * dx))
                            .sin()
                            .powi(2)
                    })
                    .sum::<f64>()
                    / steps as f64;
                let expected = resistance / (mu * length) * mean;
                let got = string.modes[n - 1].damper_decay;
                assert!(
                    (got - expected).abs() < 1e-6 * expected.max(1e-3),
                    "key {key} mode {n}: {got} vs {expected}"
                );
                worst = worst.max((got - expected).abs() / expected.max(1e-3));
            }
        }
        println!("largest relative error of a damper decay rate: {worst:.2e}");
        // Keys without a damper get no damper loss at all.
        for string in &set.strings {
            if string.key > piano.dampers.last_damped_key {
                assert!(string.modes.iter().all(|m| m.damper_decay == 0.0));
            } else {
                assert!(string.modes.iter().any(|m| m.damper_decay > 0.0));
            }
        }
    }

    #[test]
    fn an_impossible_pitch_is_reported() {
        let mut piano = PianoConfig::default();
        // A very short, very thick bar cannot sound a low note under tension.
        piano.strings.speaking_length_m = Curve::constant(0.02);
        piano.strings.core_diameter_m = Curve::constant(5.0e-3);
        let scale = build_scale(&piano.strings);
        let targets: Vec<f64> = (0..KEY_COUNT)
            .map(|i| 27.5 * 2f64.powf(i as f64 / 12.0))
            .collect();
        assert!(build_strings(&piano, &scale, &targets).is_err());
    }
}
