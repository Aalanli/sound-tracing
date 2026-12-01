//! `[touch]`: how MIDI notes and pedal controllers become force traces.
//!
//! MIDI stores a velocity per note, not a force. This section defines the
//! force profile a note is given: the shape of the attack, how hard the key is
//! held afterwards and how it is released.

// Range checks are written `!(value > 0.0)` on purpose: unlike
// `value <= 0.0`, the negated form also rejects NaN.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use serde::{Deserialize, Serialize};

use crate::curve::Curve;
use crate::error::{Error, Result};

/// What a MIDI note-on timestamp marks.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum OnsetReference {
    /// The moment the hammer hits the string. This is what recording pianos
    /// such as the Disklavier report, so it is right for MAESTRO. The force
    /// starts earlier by the travel time of the action.
    #[default]
    HammerStrike,
    /// The moment the finger starts pressing. The sound comes later.
    KeyStart,
}

/// What a MIDI note-off timestamp marks.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReleaseReference {
    /// The moment the damper is back on the strings. This is about when a
    /// recording piano such as the Disklavier reports the note-off, on the
    /// key's way up, so it is right for MAESTRO. The finger lets go earlier
    /// by the time the key needs to rise that far, which the action model
    /// gives for each key and hold force. A note too short for that is let
    /// go as soon as its key has landed.
    #[default]
    DamperDown,
    /// The moment the finger starts to let go. The damper comes down later,
    /// by the release time plus the rise of the key.
    KeyRelease,
}

/// Shape of the key force during the attack, before it settles to the hold
/// force. The attack lasts until the key lands on the keybed.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum AttackShape {
    /// Rise over `attack_rise_s`, then constant until the key lands: a
    /// pressed touch.
    #[default]
    Constant,
    /// Rise linearly for the whole attack. The peak is the force reached
    /// when the key lands; `attack_rise_s` is not used.
    Ramp,
    /// Half a sine wave that peaks after `attack_rise_s` and is over after
    /// twice that: an impulsive, struck touch. The key then coasts to the
    /// keybed without force. It needs several times the peak force of a
    /// pressed touch for the same hammer speed, and gets there sooner.
    HalfSine,
}

/// How MIDI is turned into key and pedal forces.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct TouchConfig {
    /// What a note-on timestamp marks.
    pub onset_reference: OnsetReference,
    /// What a note-off timestamp marks.
    pub release_reference: ReleaseReference,
    /// Time added before MIDI time zero so that the key travel of the first
    /// notes fits, seconds. It is removed again from the rendered sound. When
    /// the first notes need more than this, the converter adds what is
    /// missing and reports the lead-in it used.
    pub lead_in_s: f64,
    /// MIDI velocity (1 to 127) to hammer speed at the string, m/s.
    pub hammer_velocity: Curve,
    /// Shape of the attack force.
    pub attack_shape: AttackShape,
    /// Time for the attack force to rise from zero to its peak, seconds.
    pub attack_rise_s: f64,
    /// When true, the attack force of each note is solved with the action
    /// model so that the hammer reaches the speed given by `hammer_velocity`.
    /// When false, `peak_force_n` is used as is.
    pub calibrate: bool,
    /// MIDI velocity to peak attack force, N. Used when `calibrate` is false.
    /// The default follows what calibration finds for the default action and
    /// a pressed touch on a middle key.
    pub peak_force_n: Curve,
    /// Force that keeps the key down between attack and release, N. A note
    /// whose attack peaks below this is held with its peak force instead.
    pub hold_force_n: f64,
    /// Time to fall from the attack force to the hold force, seconds.
    pub settle_s: f64,
    /// Time to ramp the hold force to zero at the end of a note, seconds.
    pub release_s: f64,
    /// Shortest time over which the force is taken off a key, seconds. Used
    /// instead of `release_s` when there is no room for the full release:
    /// before a repeated note on the same key, and for a note too short for
    /// its damper to be down at the note-off.
    pub fast_release_s: f64,
    /// Spacing of the generated force samples during the attack, seconds.
    pub sample_spacing_s: f64,
    /// Pedal controllers to pedal forces.
    pub pedals: PedalTouchConfig,
}

impl Default for TouchConfig {
    fn default() -> Self {
        TouchConfig {
            onset_reference: OnsetReference::HammerStrike,
            release_reference: ReleaseReference::DamperDown,
            lead_in_s: 0.5,
            hammer_velocity: Curve::log(&[(1.0, 0.35), (64.0, 1.8), (127.0, 5.5)]),
            attack_shape: AttackShape::Constant,
            attack_rise_s: 0.004,
            calibrate: true,
            peak_force_n: Curve::log(&[
                (1.0, 0.60),
                (20.0, 0.73),
                (40.0, 1.12),
                (64.0, 2.6),
                (90.0, 5.7),
                (110.0, 11.1),
                (127.0, 19.8),
            ]),
            hold_force_n: 1.0,
            settle_s: 0.010,
            release_s: 0.020,
            fast_release_s: 0.004,
            sample_spacing_s: 0.001,
            pedals: PedalTouchConfig::default(),
        }
    }
}

impl TouchConfig {
    pub fn validate(&self) -> Result<()> {
        self.hammer_velocity
            .validate_range("touch.hammer_velocity", 0.0, 20.0)?;
        self.peak_force_n
            .validate_range("touch.peak_force_n", 0.0, 500.0)?;
        for (name, value) in [
            ("touch.lead_in_s", self.lead_in_s),
            ("touch.attack_rise_s", self.attack_rise_s),
            ("touch.hold_force_n", self.hold_force_n),
            ("touch.settle_s", self.settle_s),
            ("touch.release_s", self.release_s),
            ("touch.fast_release_s", self.fast_release_s),
        ] {
            if !(value >= 0.0) {
                return Err(Error::Config(format!("{name} must not be negative")));
            }
        }
        if !(self.sample_spacing_s > 0.0) {
            return Err(Error::Config(
                "touch.sample_spacing_s must be positive".into(),
            ));
        }
        self.pedals.validate()
    }
}

/// Pedal controller values to pedal forces.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct PedalTouchConfig {
    /// Sustain controller value (0 to 127) to foot force, N.
    pub sustain_force_n: Curve,
    /// Sostenuto controller value to foot force, N.
    pub sostenuto_force_n: Curve,
    /// Una corda controller value to foot force, N.
    pub una_corda_force_n: Curve,
    /// Time over which a controller step is ramped, seconds.
    pub ramp_s: f64,
}

impl Default for PedalTouchConfig {
    fn default() -> Self {
        let force = Curve::linear(&[(0.0, 0.0), (127.0, 45.0)]);
        PedalTouchConfig {
            sustain_force_n: force.clone(),
            sostenuto_force_n: force.clone(),
            una_corda_force_n: force,
            ramp_s: 0.02,
        }
    }
}

impl PedalTouchConfig {
    pub fn validate(&self) -> Result<()> {
        self.sustain_force_n
            .validate_range("touch.pedals.sustain_force_n", 0.0, 1000.0)?;
        self.sostenuto_force_n
            .validate_range("touch.pedals.sostenuto_force_n", 0.0, 1000.0)?;
        self.una_corda_force_n
            .validate_range("touch.pedals.una_corda_force_n", 0.0, 1000.0)?;
        if !(self.ramp_s >= 0.0) {
            return Err(Error::Config(
                "touch.pedals.ramp_s must not be negative".into(),
            ));
        }
        Ok(())
    }
}
