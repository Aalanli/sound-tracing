//! Hammers (DESIGN.md 5.3).
//!
//! A hammer is a mass on a nonlinear felt spring, `F = K·ξᵖ·(1 + μ·ξ̇)`. It
//! touches each physical string of its key through a contact of its own, and
//! the contacts share the stiffness of the felt:
//! `Kᵢ = (K/n)·(1 + irregularity·εᵢ)` with `εᵢ` uniform in [−1, 1].

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::config::{HammersConfig, StringsConfig};
use crate::stage::{HammerContact, HammerModel};

use super::scale::FIRST_KEY;

/// Direction weights `(vertical, horizontal)` with which a hammer striking at
/// `strike_angle_deg` from the vertical drives the two polarizations.
pub fn direction_weights(strike_angle_deg: f64) -> (f64, f64) {
    let angle = strike_angle_deg.to_radians();
    (angle.cos(), angle.sin())
}

/// Build the hammer of every key.
///
/// `groups[key - 21][i]` lists the indices in `PianoModel::strings` of the
/// polarizations of physical string `i` of the key, vertical first (see
/// [`super::strings::StringSet`]). With a single polarization the whole blow
/// goes into it; with two, the blow is split by the strike angle.
///
/// Una corda: a hammer with three strings misses its first one and meets the
/// others with softer felt; hammers with one or two strings only get the
/// softer felt.
pub fn build_hammers(
    hammers: &HammersConfig,
    strings: &StringsConfig,
    groups: &[Vec<Vec<usize>>],
) -> Vec<HammerModel> {
    let mut rng = ChaCha8Rng::seed_from_u64(hammers.seed);
    let (vertical, horizontal) = direction_weights(strings.strike_angle_deg);
    groups
        .iter()
        .zip(FIRST_KEY..)
        .map(|(key_groups, key)| {
            // Three variates per key whatever its number of strings, so that
            // one key's stringing does not shift the others' felt.
            let epsilon: [f64; 3] = std::array::from_fn(|_| rng.random_range(-1.0..=1.0));
            let count = key_groups.len();
            let stiffness = hammers.stiffness.eval_key(key);
            let contacts = key_groups
                .iter()
                .enumerate()
                .map(|(i, polarizations)| HammerContact {
                    stiffness: stiffness / count as f64
                        * (1.0 + hammers.irregularity * epsilon[i.min(2)]),
                    una_corda_stiffness_scale: if count >= 3 && i == 0 {
                        0.0
                    } else {
                        hammers.una_corda_softening
                    },
                    strings: match polarizations[..] {
                        [only] => vec![(only, 1.0)],
                        [v, h] => vec![(v, vertical), (h, horizontal)],
                        _ => unreachable!("a string has one or two polarizations"),
                    },
                })
                .collect();
            HammerModel {
                mass: hammers.mass_kg.eval_key(key),
                exponent: hammers.exponent.eval_key(key),
                hysteresis: hammers.hysteresis_s_per_m,
                contacts,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instrument::build::scale::{KEY_COUNT, LAST_KEY, key_index};

    /// String groups as the string builder lays them out: 1, 2 or 3 strings
    /// per key with `polarizations` entries each.
    fn groups(polarizations: usize) -> Vec<Vec<Vec<usize>>> {
        let mut next = 0;
        (FIRST_KEY..=LAST_KEY)
            .map(|key| {
                let count = match key {
                    21..=28 => 1,
                    29..=40 => 2,
                    _ => 3,
                };
                (0..count)
                    .map(|_| {
                        let group = (next..next + polarizations).collect();
                        next += polarizations;
                        group
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn contact_stiffnesses_share_the_felt_stiffness() {
        let config = HammersConfig {
            irregularity: 0.05,
            ..HammersConfig::default()
        };
        let hammers = build_hammers(&config, &StringsConfig::default(), &groups(2));
        assert_eq!(hammers.len(), KEY_COUNT);
        let mut uneven = 0;
        for (hammer, key) in hammers.iter().zip(FIRST_KEY..) {
            let total = config.stiffness.eval_key(key);
            let count = hammer.contacts.len() as f64;
            let sum: f64 = hammer.contacts.iter().map(|c| c.stiffness).sum();
            assert!((sum / total - 1.0).abs() <= 0.05, "key {key}");
            for contact in &hammer.contacts {
                let relative = contact.stiffness * count / total;
                assert!((relative - 1.0).abs() <= 0.05 + 1e-12, "key {key}");
                if (relative - 1.0).abs() > 1e-4 {
                    uneven += 1;
                }
            }
            assert_eq!(hammer.mass, config.mass_kg.eval_key(key));
            assert_eq!(hammer.exponent, config.exponent.eval_key(key));
            assert_eq!(hammer.hysteresis, config.hysteresis_s_per_m);
        }
        assert!(uneven > 200, "the contacts are irregular");
    }

    #[test]
    fn without_irregularity_the_stiffness_is_shared_evenly() {
        let config = HammersConfig {
            irregularity: 0.0,
            ..HammersConfig::default()
        };
        let hammers = build_hammers(&config, &StringsConfig::default(), &groups(1));
        for (hammer, key) in hammers.iter().zip(FIRST_KEY..) {
            let share = config.stiffness.eval_key(key) / hammer.contacts.len() as f64;
            for contact in &hammer.contacts {
                assert!((contact.stiffness / share - 1.0).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn irregularity_is_reproducible_and_depends_on_the_seed() {
        let config = HammersConfig::default();
        let strings = StringsConfig::default();
        let a = build_hammers(&config, &strings, &groups(2));
        let b = build_hammers(&config, &strings, &groups(2));
        assert_eq!(a, b);
        let other = HammersConfig {
            seed: config.seed + 1,
            ..config
        };
        assert_ne!(a, build_hammers(&other, &strings, &groups(2)));
    }

    #[test]
    fn una_corda_scales_depend_on_the_number_of_strings() {
        let config = HammersConfig {
            una_corda_softening: 0.6,
            ..HammersConfig::default()
        };
        let layout = groups(2);
        let hammers = build_hammers(&config, &StringsConfig::default(), &layout);
        for (hammer, key_groups) in hammers.iter().zip(&layout) {
            assert_eq!(hammer.contacts.len(), key_groups.len());
            let scales: Vec<f64> = hammer
                .contacts
                .iter()
                .map(|c| c.una_corda_stiffness_scale)
                .collect();
            match scales.len() {
                1 => assert_eq!(scales, [0.6]),
                2 => assert_eq!(scales, [0.6, 0.6]),
                3 => assert_eq!(scales, [0.0, 0.6, 0.6]),
                n => panic!("{n} contacts"),
            }
        }
        assert_eq!(hammers[key_index(21)].contacts.len(), 1);
        assert_eq!(hammers[key_index(30)].contacts.len(), 2);
        assert_eq!(hammers[key_index(60)].contacts.len(), 3);
    }

    #[test]
    fn direction_weights_have_unit_norm() {
        let strings = StringsConfig {
            strike_angle_deg: 4.0,
            ..StringsConfig::default()
        };
        let layout = groups(2);
        let hammers = build_hammers(&HammersConfig::default(), &strings, &layout);
        for (hammer, key_groups) in hammers.iter().zip(&layout) {
            for (contact, group) in hammer.contacts.iter().zip(key_groups) {
                let indices: Vec<usize> = contact.strings.iter().map(|&(i, _)| i).collect();
                assert_eq!(&indices, group);
                let norm: f64 = contact.strings.iter().map(|&(_, w)| w * w).sum();
                assert!((norm - 1.0).abs() < 1e-14);
                assert!((contact.strings[0].1 - 4f64.to_radians().cos()).abs() < 1e-15);
                assert!((contact.strings[1].1 - 4f64.to_radians().sin()).abs() < 1e-15);
            }
        }
        // A single polarization takes the whole blow.
        let layout = groups(1);
        let hammers = build_hammers(&HammersConfig::default(), &strings, &layout);
        for (hammer, key_groups) in hammers.iter().zip(&layout) {
            for (contact, group) in hammer.contacts.iter().zip(key_groups) {
                assert_eq!(contact.strings, vec![(group[0], 1.0)]);
            }
        }
    }
}
