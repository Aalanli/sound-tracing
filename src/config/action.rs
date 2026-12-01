//! `[piano.action]` and `[piano.pedals]`: the mechanism between the player
//! and the hammers and dampers.

// Range checks are written `!(value > 0.0)` on purpose: unlike
// `value <= 0.0`, the negated form also rejects NaN.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Key and hammer mechanism. The defaults are standard grand-piano regulation
/// figures.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ActionConfig {
    /// Key travel at the front of the key, m.
    pub key_dip_m: f64,
    /// Hammer travel from rest to the string, m.
    pub blow_distance_m: f64,
    /// Gap between hammer and string at the moment the hammer is released, m.
    pub let_off_distance_m: f64,
    /// Fraction of the key dip at which the hammer is released (let-off).
    /// Together with the two distances above it fixes the lever ratio between
    /// key front and hammer: `(blow_distance_m - let_off_distance_m) /
    /// (let_off_key_fraction * key_dip_m)`. The rest of the dip is aftertouch.
    pub let_off_key_fraction: f64,
    /// Static force at the key front that just starts the key moving, N.
    pub down_weight_n: f64,
    /// Static force at the key front that a depressed key can just lift, N.
    pub up_weight_n: f64,
    /// Effective mass of key and wippen seen at the key front, without the
    /// hammer, kg. The hammer adds its own mass times the lever ratio squared.
    pub key_inertia_kg: f64,
    /// Stiffness of the keybed felt, N/m. The felt under the resting key is
    /// given the same stiffness.
    pub keybed_stiffness_n_per_m: f64,
    /// Damping of the keybed felt, N·s/m. The default is about critical for
    /// a key that carries its hammer, so a key neither bounces off the keybed
    /// nor off its rest position.
    pub keybed_damping_n_s_per_m: f64,
    /// Fraction of the key dip at which the damper starts to lift.
    pub damper_lift_start: f64,
    /// Fraction of the key dip at which the damper is clear of the strings.
    pub damper_lift_end: f64,
    /// Fraction of the key dip the key must rise above before the hammer can
    /// be thrown again (the repetition lever resetting). Must be below
    /// `let_off_key_fraction`.
    pub repetition_reset: f64,
    /// Integration step of the action simulation, seconds.
    pub time_step_s: f64,
    /// Largest error allowed when damper lift and pedal positions (both
    /// running from 0 to 1) are thinned out to sparse envelopes. Smaller
    /// values give more breakpoints.
    pub envelope_tolerance: f64,
    /// The thump of keys landing on the keybed.
    pub thump: ThumpConfig,
}

impl Default for ActionConfig {
    fn default() -> Self {
        ActionConfig {
            key_dip_m: 0.010,
            blow_distance_m: 0.046,
            let_off_distance_m: 0.002,
            let_off_key_fraction: 0.9,
            down_weight_n: 0.50,
            up_weight_n: 0.22,
            key_inertia_kg: 0.07,
            keybed_stiffness_n_per_m: 4.0e5,
            keybed_damping_n_s_per_m: 700.0,
            damper_lift_start: 0.45,
            damper_lift_end: 0.75,
            repetition_reset: 0.65,
            time_step_s: 1.0e-4,
            envelope_tolerance: 0.005,
            thump: ThumpConfig::default(),
        }
    }
}

impl ActionConfig {
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("key_dip_m", self.key_dip_m),
            ("blow_distance_m", self.blow_distance_m),
            ("let_off_distance_m", self.let_off_distance_m),
            ("down_weight_n", self.down_weight_n),
            ("up_weight_n", self.up_weight_n),
            ("key_inertia_kg", self.key_inertia_kg),
            ("keybed_stiffness_n_per_m", self.keybed_stiffness_n_per_m),
            ("time_step_s", self.time_step_s),
        ] {
            if !(value > 0.0) {
                return Err(Error::Config(format!(
                    "piano.action.{name} must be positive"
                )));
            }
        }
        if self.let_off_distance_m >= self.blow_distance_m {
            return Err(Error::Config(
                "piano.action.let_off_distance_m must be smaller than blow_distance_m".into(),
            ));
        }
        if self.up_weight_n >= self.down_weight_n {
            return Err(Error::Config(
                "piano.action.up_weight_n must be smaller than down_weight_n".into(),
            ));
        }
        if !(0.0 <= self.damper_lift_start
            && self.damper_lift_start < self.damper_lift_end
            && self.damper_lift_end <= 1.0)
        {
            return Err(Error::Config(
                "piano.action: need 0 <= damper_lift_start < damper_lift_end <= 1".into(),
            ));
        }
        if !(0.0 < self.let_off_key_fraction && self.let_off_key_fraction <= 1.0) {
            return Err(Error::Config(
                "piano.action.let_off_key_fraction must be above 0 and at most 1".into(),
            ));
        }
        if !(0.0 < self.repetition_reset && self.repetition_reset < self.let_off_key_fraction) {
            return Err(Error::Config(
                "piano.action.repetition_reset must be above 0 and below let_off_key_fraction"
                    .into(),
            ));
        }
        if !(self.time_step_s <= 1.0e-3) {
            return Err(Error::Config(
                "piano.action.time_step_s must be at most 1 ms".into(),
            ));
        }
        if !(0.0 < self.envelope_tolerance && self.envelope_tolerance <= 0.1) {
            return Err(Error::Config(
                "piano.action.envelope_tolerance must be above 0 and at most 0.1".into(),
            ));
        }
        if !(self.keybed_damping_n_s_per_m >= 0.0) {
            return Err(Error::Config(
                "piano.action.keybed_damping_n_s_per_m must not be negative".into(),
            ));
        }
        self.thump.validate()
    }
}

/// The thump of a key landing on the keybed, passed into the soundboard.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ThumpConfig {
    /// Whether keybed impacts are reported at all.
    pub enabled: bool,
    /// Fraction of the key's momentum that reaches the soundboard.
    pub transfer: f64,
    /// Duration of the force pulse on the soundboard, seconds.
    pub pulse_s: f64,
}

impl Default for ThumpConfig {
    fn default() -> Self {
        ThumpConfig {
            enabled: true,
            transfer: 0.1,
            pulse_s: 0.003,
        }
    }
}

impl ThumpConfig {
    pub fn validate(&self) -> Result<()> {
        if !(0.0..=1.0).contains(&self.transfer) {
            return Err(Error::Config(
                "piano.action.thump.transfer must be between 0 and 1".into(),
            ));
        }
        if !(self.pulse_s > 0.0) {
            return Err(Error::Config(
                "piano.action.thump.pulse_s must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// One pedal as a spring between two stops.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct PedalMechanics {
    /// Foot force at which the pedal starts to move, N.
    pub rest_force_n: f64,
    /// Foot force at which the pedal reaches the bottom, N.
    pub full_force_n: f64,
    /// Time constant with which the pedal follows the force, seconds.
    pub time_constant_s: f64,
}

impl Default for PedalMechanics {
    fn default() -> Self {
        PedalMechanics {
            rest_force_n: 8.0,
            full_force_n: 35.0,
            time_constant_s: 0.015,
        }
    }
}

impl PedalMechanics {
    fn validate(&self, name: &str) -> Result<()> {
        if !(self.rest_force_n >= 0.0 && self.full_force_n > self.rest_force_n) {
            return Err(Error::Config(format!(
                "piano.pedals.{name}: need 0 <= rest_force_n < full_force_n"
            )));
        }
        if !(self.time_constant_s >= 0.0) {
            return Err(Error::Config(format!(
                "piano.pedals.{name}.time_constant_s must not be negative"
            )));
        }
        Ok(())
    }
}

/// The three pedals. Positions run from 0 (up) to 1 (fully down).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct PedalConfig {
    pub sustain: PedalMechanics,
    pub sostenuto: PedalMechanics,
    pub una_corda: PedalMechanics,
    /// Sustain pedal position at which the dampers start to lift (free play
    /// below it).
    pub sustain_lift_start: f64,
    /// Sustain pedal position at which the dampers are clear of the strings.
    pub sustain_lift_end: f64,
    /// Sostenuto pedal position above which it latches the dampers that are
    /// currently lifted.
    pub sostenuto_threshold: f64,
}

impl Default for PedalConfig {
    fn default() -> Self {
        PedalConfig {
            sustain: PedalMechanics::default(),
            sostenuto: PedalMechanics::default(),
            una_corda: PedalMechanics::default(),
            sustain_lift_start: 0.25,
            sustain_lift_end: 0.60,
            sostenuto_threshold: 0.5,
        }
    }
}

impl PedalConfig {
    pub fn validate(&self) -> Result<()> {
        self.sustain.validate("sustain")?;
        self.sostenuto.validate("sostenuto")?;
        self.una_corda.validate("una_corda")?;
        if !(0.0 <= self.sustain_lift_start
            && self.sustain_lift_start < self.sustain_lift_end
            && self.sustain_lift_end <= 1.0)
        {
            return Err(Error::Config(
                "piano.pedals: need 0 <= sustain_lift_start < sustain_lift_end <= 1".into(),
            ));
        }
        if !(0.0 < self.sostenuto_threshold && self.sostenuto_threshold < 1.0) {
            return Err(Error::Config(
                "piano.pedals.sostenuto_threshold must be between 0 and 1".into(),
            ));
        }
        Ok(())
    }
}
