//! Tuning: the frequency of the first partial of each key (DESIGN.md 5.2).
//!
//! `stretch = "partial_matching"` imitates a tuner. An octave in the middle
//! of the keyboard is set to equal temperament, and every other key is tuned
//! to the key an octave nearer to the middle so that one chosen partial of
//! the lower note coincides with one of the upper note. Partials of stiff
//! strings are sharp, so the octaves come out wider than 2:1 and the scale is
//! stretched (the Railsback curve).
//!
//! The match is made on the mean string of each key, without the random
//! mistuning of its unison. With `fₙ² = n²·f₁² + n²·(n² − 1)·C` (see
//! [`super::scale`]) the condition `f_a(lower) = f_b(upper)` is linear in the
//! square of the unknown first partial, so the self-consistent solution of
//! "tuning sets the tension, tension sets the inharmonicity, inharmonicity
//! sets the tuning" is available in closed form.

use crate::config::{StretchRule, TuningConfig};
use crate::error::{Error, Result};

use super::scale::{FIRST_KEY, KEY_COUNT, KeyScale, LAST_KEY, key_index};

/// Equal-tempered frequency of `key` for the given A4, Hz.
pub fn equal_temperament(a4_hz: f64, key: u8) -> f64 {
    a4_hz * 2f64.powf((f64::from(key) - 69.0) / 12.0)
}

/// A frequency ratio as an interval in cents.
pub fn cents(ratio: f64) -> f64 {
    1200.0 * ratio.log2()
}

/// The frequency ratio of an interval given in cents.
pub fn cents_to_ratio(cents: f64) -> f64 {
    2f64.powf(cents / 1200.0)
}

/// How one key outside the temperament octave is tuned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OctaveMatch {
    /// The key an octave away that this key is tuned to.
    pub reference: u8,
    /// Partial number of the lower of the two notes.
    pub lower_partial: u32,
    /// Partial number of the upper of the two notes that is made to coincide
    /// with it.
    pub upper_partial: u32,
}

/// The octave match that tunes `key` under the partial-matching rule, or
/// `None` for keys of the temperament octave.
pub fn octave_match(tuning: &TuningConfig, key: u8) -> Option<OctaveMatch> {
    if key > tuning.temperament_high_key {
        Some(OctaveMatch {
            reference: key - 12,
            lower_partial: tuning.treble_match[0],
            upper_partial: tuning.treble_match[1],
        })
    } else if key < tuning.temperament_low_key {
        let pair = if key < tuning.bass_break_key {
            tuning.bass_match
        } else {
            tuning.tenor_match
        };
        Some(OctaveMatch {
            reference: key + 12,
            lower_partial: pair[0],
            upper_partial: pair[1],
        })
    } else {
        None
    }
}

/// First-partial frequency of the mean string of every key, Hz, index
/// `key - 21`.
///
/// `scale` must hold the 88 keys in order (see [`super::scale::build_scale`]).
pub fn first_partials(tuning: &TuningConfig, scale: &[KeyScale]) -> Result<Vec<f64>> {
    if scale.len() != KEY_COUNT {
        return Err(Error::Config(format!(
            "the string scale has {} keys instead of {KEY_COUNT}",
            scale.len()
        )));
    }
    let mut f1: Vec<f64> = (FIRST_KEY..=LAST_KEY)
        .map(|key| equal_temperament(tuning.a4_hz, key))
        .collect();
    if tuning.stretch == StretchRule::EqualTemperament {
        return Ok(f1);
    }

    let low = tuning.temperament_low_key;
    let high = tuning.temperament_high_key;
    if low < FIRST_KEY || high > LAST_KEY || low >= high || high - low < 11 {
        return Err(Error::Config(
            "piano.tuning: the temperament octave must lie on the keyboard and span at least \
             11 semitones"
                .into(),
        ));
    }

    // Upwards from the temperament octave, then downwards; either way the
    // reference key has been tuned before it is needed.
    let order = (high + 1..=LAST_KEY).chain((FIRST_KEY..low).rev());
    for key in order {
        let m = octave_match(tuning, key).expect("key is outside the temperament octave");
        let reference = f1[key_index(m.reference)];
        let c_key = scale[key_index(key)].stiffness_term();
        let c_ref = scale[key_index(m.reference)].stiffness_term();
        let a2 = f64::from(m.lower_partial).powi(2);
        let b2 = f64::from(m.upper_partial).powi(2);
        // a²·f_lo² + a²(a²−1)·C_lo = b²·f_up² + b²(b²−1)·C_up, solved for the
        // first partial of whichever of the two notes is being tuned.
        let squared = if key > m.reference {
            (a2 * reference * reference + a2 * (a2 - 1.0) * c_ref - b2 * (b2 - 1.0) * c_key) / b2
        } else {
            (b2 * reference * reference + b2 * (b2 - 1.0) * c_ref - a2 * (a2 - 1.0) * c_key) / a2
        };
        if !(squared > 0.0 && squared.is_finite()) {
            return Err(Error::Config(format!(
                "piano.tuning: key {key} cannot be tuned to key {} with a {}:{} octave; its \
                 strings are too stiff",
                m.reference, m.lower_partial, m.upper_partial
            )));
        }
        f1[key_index(key)] = squared.sqrt();
    }
    Ok(f1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::StringsConfig;
    use crate::instrument::build::scale::build_scale;

    fn default_scale() -> Vec<KeyScale> {
        build_scale(&StringsConfig::default())
    }

    /// Stretch of every key relative to equal temperament, cents.
    fn stretch_curve(tuning: &TuningConfig, f1: &[f64]) -> Vec<f64> {
        (FIRST_KEY..=LAST_KEY)
            .map(|key| cents(f1[key_index(key)] / equal_temperament(tuning.a4_hz, key)))
            .collect()
    }

    #[test]
    fn cents_and_ratios_are_inverse() {
        assert!((cents(2.0) - 1200.0).abs() < 1e-12);
        assert!((cents_to_ratio(1200.0) - 2.0).abs() < 1e-12);
        assert!((cents(cents_to_ratio(0.7)) - 0.7).abs() < 1e-12);
    }

    #[test]
    fn equal_temperament_gives_exact_ratios() {
        let tuning = TuningConfig {
            stretch: StretchRule::EqualTemperament,
            a4_hz: 442.0,
            ..TuningConfig::default()
        };
        let f1 = first_partials(&tuning, &default_scale()).unwrap();
        assert_eq!(f1.len(), KEY_COUNT);
        assert_eq!(f1[key_index(69)], 442.0);
        let semitone = 2f64.powf(1.0 / 12.0);
        for key in FIRST_KEY..LAST_KEY {
            let ratio = f1[key_index(key + 1)] / f1[key_index(key)];
            assert!((ratio / semitone - 1.0).abs() < 1e-13, "key {key}");
        }
        for key in FIRST_KEY..=LAST_KEY - 12 {
            let ratio = f1[key_index(key + 12)] / f1[key_index(key)];
            assert!((ratio - 2.0).abs() < 1e-12, "key {key}");
        }
        assert!((f1[key_index(60)] - 442.0 * 2f64.powf(-0.75)).abs() < 1e-10);
    }

    #[test]
    fn temperament_octave_is_equal_tempered() {
        let tuning = TuningConfig::default();
        let f1 = first_partials(&tuning, &default_scale()).unwrap();
        for key in tuning.temperament_low_key..=tuning.temperament_high_key {
            assert_eq!(f1[key_index(key)], equal_temperament(tuning.a4_hz, key));
            assert_eq!(octave_match(&tuning, key), None);
        }
    }

    /// The matched partials are recomputed the long way round, through the
    /// tension and the inharmonicity coefficient each key ends up with. That
    /// they coincide shows the closed form is the fixed point of
    /// tuning → tension → inharmonicity → tuning.
    #[test]
    fn matched_partials_coincide_across_the_keyboard() {
        let tuning = TuningConfig::default();
        let scale = default_scale();
        let f1 = first_partials(&tuning, &scale).unwrap();
        let mut checked = 0;
        let mut worst: f64 = 0.0;
        for key in FIRST_KEY..=LAST_KEY {
            let Some(m) = octave_match(&tuning, key) else {
                continue;
            };
            let (lower, upper) = if key < m.reference {
                (key, m.reference)
            } else {
                (m.reference, key)
            };
            assert_eq!(upper - lower, 12);
            let partial = |k: u8, n: u32| {
                let s = &scale[key_index(k)];
                let tension = s.tension_for_first_partial(f1[key_index(k)]);
                assert!(tension > 0.0);
                s.partial_frequency(tension, n)
            };
            let error = cents(partial(lower, m.lower_partial) / partial(upper, m.upper_partial));
            assert!(error.abs() < 0.1, "key {key}: {error} cents");
            assert!(error.abs() < 1e-6, "key {key}: {error} cents");
            worst = worst.max(error.abs());
            checked += 1;
        }
        println!("largest mismatch of a matched partial pair: {worst:.2e} cents");
        let octave = usize::from(tuning.temperament_high_key - tuning.temperament_low_key) + 1;
        assert_eq!(checked, KEY_COUNT - octave);
    }

    #[test]
    fn the_configured_partial_pairs_are_used() {
        let tuning = TuningConfig {
            treble_match: [4, 2],
            tenor_match: [6, 3],
            bass_match: [8, 4],
            bass_break_key: 40,
            ..TuningConfig::default()
        };
        let m = octave_match(&tuning, 80).unwrap();
        assert_eq!((m.reference, m.lower_partial, m.upper_partial), (68, 4, 2));
        let m = octave_match(&tuning, 40).unwrap();
        assert_eq!((m.reference, m.lower_partial, m.upper_partial), (52, 6, 3));
        let m = octave_match(&tuning, 39).unwrap();
        assert_eq!((m.reference, m.lower_partial, m.upper_partial), (51, 8, 4));

        let scale = default_scale();
        let f1 = first_partials(&tuning, &scale).unwrap();
        for key in [22u8, 39, 40, 50, 75, 100] {
            let m = octave_match(&tuning, key).unwrap();
            let (lower, upper) = (key.min(m.reference), key.max(m.reference));
            let lo =
                scale[key_index(lower)].partial_from_first(f1[key_index(lower)], m.lower_partial);
            let up =
                scale[key_index(upper)].partial_from_first(f1[key_index(upper)], m.upper_partial);
            assert!(cents(lo / up).abs() < 1e-6, "key {key}");
        }
    }

    #[test]
    fn first_partials_increase_strictly_with_key() {
        for stretch in [StretchRule::PartialMatching, StretchRule::EqualTemperament] {
            let tuning = TuningConfig {
                stretch,
                ..TuningConfig::default()
            };
            let f1 = first_partials(&tuning, &default_scale()).unwrap();
            for pair in f1.windows(2) {
                assert!(pair[1] > pair[0]);
            }
        }
    }

    #[test]
    fn default_stretch_follows_the_railsback_curve() {
        let tuning = TuningConfig::default();
        let f1 = first_partials(&tuning, &default_scale()).unwrap();
        let stretch = stretch_curve(&tuning, &f1);
        let top = stretch[key_index(108)];
        let bottom = stretch[key_index(21)];
        assert!((10.0..=40.0).contains(&top), "C8 stretch {top} cents");
        assert!(
            (-40.0..=-2.0).contains(&bottom),
            "A0 stretch {bottom} cents"
        );
        let steps = stretch.windows(2).map(|w| w[1] - w[0]);
        println!(
            "stretch: A0 {bottom:+.2}, C8 {top:+.2} cents; steps between neighbouring keys from \
             {:+.2} to {:+.2} cents",
            steps.clone().fold(f64::INFINITY, f64::min),
            steps.fold(f64::NEG_INFINITY, f64::max),
        );
        // Flat in the middle, and no jumps: neighbouring keys stay within a
        // few cents of each other and of the semitone.
        for key in 48..=72 {
            assert!(stretch[key_index(key)].abs() < 3.0, "key {key}");
        }
        for (i, pair) in stretch.windows(2).enumerate() {
            let step = pair[1] - pair[0];
            assert!(
                step.abs() < 4.0,
                "between keys {} and {}: {step}",
                i + 21,
                i + 22
            );
        }
        // Rising on the whole: each octave is at least a pure 2:1.
        for key in FIRST_KEY..=LAST_KEY - 12 {
            let widening = stretch[key_index(key + 12)] - stretch[key_index(key)];
            assert!(widening > -1e-9, "octave above key {key}: {widening}");
        }
    }

    #[test]
    fn a_narrow_temperament_range_is_rejected() {
        let tuning = TuningConfig {
            temperament_low_key: 60,
            temperament_high_key: 65,
            ..TuningConfig::default()
        };
        assert!(first_partials(&tuning, &default_scale()).is_err());
    }
}
