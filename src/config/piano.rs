//! `[piano.strings]`, `[piano.hammers]`, `[piano.dampers]`, `[piano.tuning]`,
//! `[piano.soundboard]` and `[piano.radiation]`: the physical description of
//! the instrument.
//!
//! Per-key quantities are [`Curve`]s over the MIDI key number (21 to 108).
//! The defaults describe a generic concert grand with values of the order
//! found in the literature; they are a starting point, not a measured piano.

use serde::{Deserialize, Serialize};

use crate::curve::Curve;
use crate::error::{Error, Result};

fn positive(section: &str, name: &str, value: f64) -> Result<()> {
    if value > 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(Error::Config(format!(
            "piano.{section}.{name} must be positive"
        )))
    }
}

fn non_negative(section: &str, name: &str, value: f64) -> Result<()> {
    if value >= 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(Error::Config(format!(
            "piano.{section}.{name} must not be negative"
        )))
    }
}

/// The string scale.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct StringsConfig {
    /// Speaking length (agraffe to bridge) by key, m.
    pub speaking_length_m: Curve,
    /// Diameter of the steel core by key, m.
    pub core_diameter_m: Curve,
    /// Mass per unit length divided by that of the bare core, by key. 1 for
    /// plain strings, larger for copper-wound bass strings. The winding adds
    /// mass but no stiffness.
    pub wrap_mass_ratio: Curve,
    /// Number of strings per key (1, 2 or 3), by key.
    pub strings_per_key: Curve,
    /// Young's modulus of the core, Pa.
    pub youngs_modulus_pa: f64,
    /// Density of the core, kg/m³.
    pub density_kg_m3: f64,
    /// Frequency-independent part σ₀ of the decay rate by key, 1/s.
    pub loss_constant: Curve,
    /// Coefficient σ₁ of the frequency-dependent part by key, seconds. The
    /// decay rate of a partial at angular frequency ω is σ₀ + σ₁·ω².
    pub loss_quadratic: Curve,
    /// Partials above this frequency are not simulated, Hz.
    pub max_frequency_hz: f64,
    /// Upper limit on partials per string.
    pub max_partials: usize,
    /// Standard deviation of the random mistuning among the strings of one
    /// key, cents.
    pub unison_detune_cents: f64,
    /// Seed for the random mistuning.
    pub seed: u64,
    /// Whether each string is also simulated in the direction parallel to the
    /// soundboard. Doubles the cost of the strings.
    pub horizontal_polarization: bool,
    /// Coupling of the horizontal polarization to the board's normal motion,
    /// relative to the vertical one.
    pub horizontal_bridge_coupling: f64,
    /// Frequency offset of the horizontal polarization, cents.
    pub horizontal_detune_cents: f64,
    /// Angle between the hammer blow and the vertical, degrees. Sets how much
    /// of the blow goes into the horizontal polarization.
    pub strike_angle_deg: f64,
}

impl Default for StringsConfig {
    fn default() -> Self {
        StringsConfig {
            // Bass strings on their own bridge (keys 21 to 40), then the long
            // bridge, roughly halving per octave towards the treble.
            speaking_length_m: Curve::log(&[
                (21.0, 2.01),
                (40.0, 1.42),
                (41.0, 1.85),
                (60.0, 0.64),
                (72.0, 0.33),
                (84.0, 0.17),
                (96.0, 0.09),
                (108.0, 0.051),
            ]),
            core_diameter_m: Curve::linear(&[
                (21.0, 1.50e-3),
                (40.0, 1.10e-3),
                (41.0, 1.20e-3),
                (60.0, 1.00e-3),
                (84.0, 0.875e-3),
                (108.0, 0.775e-3),
            ]),
            wrap_mass_ratio: Curve::log(&[(21.0, 9.0), (40.0, 2.4), (41.0, 1.0), (108.0, 1.0)]),
            strings_per_key: Curve::step(&[(21.0, 1.0), (29.0, 2.0), (41.0, 3.0)]),
            youngs_modulus_pa: 2.0e11,
            density_kg_m3: 7850.0,
            loss_constant: Curve::linear(&[(21.0, 0.25), (60.0, 0.5), (108.0, 1.5)]),
            loss_quadratic: Curve::log(&[(21.0, 6.0e-9), (60.0, 6.0e-9), (108.0, 3.0e-10)]),
            max_frequency_hz: 10_000.0,
            max_partials: 160,
            unison_detune_cents: 0.7,
            seed: 1,
            horizontal_polarization: true,
            horizontal_bridge_coupling: 0.3,
            horizontal_detune_cents: 0.3,
            strike_angle_deg: 4.0,
        }
    }
}

impl StringsConfig {
    pub fn validate(&self) -> Result<()> {
        self.speaking_length_m
            .validate_range("piano.strings.speaking_length_m", 0.01, 5.0)?;
        self.core_diameter_m
            .validate_range("piano.strings.core_diameter_m", 1e-4, 1e-2)?;
        self.wrap_mass_ratio
            .validate_range("piano.strings.wrap_mass_ratio", 1.0, 100.0)?;
        self.strings_per_key
            .validate_range("piano.strings.strings_per_key", 1.0, 3.0)?;
        self.loss_constant
            .validate_range("piano.strings.loss_constant", 0.0, 1e3)?;
        self.loss_quadratic
            .validate_range("piano.strings.loss_quadratic", 0.0, 1.0)?;
        positive("strings", "youngs_modulus_pa", self.youngs_modulus_pa)?;
        positive("strings", "density_kg_m3", self.density_kg_m3)?;
        positive("strings", "max_frequency_hz", self.max_frequency_hz)?;
        if self.max_partials == 0 {
            return Err(Error::Config(
                "piano.strings.max_partials must be at least 1".into(),
            ));
        }
        non_negative("strings", "unison_detune_cents", self.unison_detune_cents)?;
        if !(-100.0..=100.0).contains(&self.horizontal_detune_cents) {
            return Err(Error::Config(
                "piano.strings.horizontal_detune_cents must be between -100 and 100".into(),
            ));
        }
        if !(0.0..=1.0).contains(&self.horizontal_bridge_coupling) {
            return Err(Error::Config(
                "piano.strings.horizontal_bridge_coupling must be between 0 and 1".into(),
            ));
        }
        if !(0.0..=45.0).contains(&self.strike_angle_deg) {
            return Err(Error::Config(
                "piano.strings.strike_angle_deg must be between 0 and 45".into(),
            ));
        }
        Ok(())
    }
}

/// Hammers: a mass on a nonlinear felt spring, `F = K·ξᵖ·(1 + μ·dξ/dt)`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct HammersConfig {
    /// Hammer mass by key, kg.
    pub mass_kg: Curve,
    /// Felt stiffness K by key, N/mᵖ.
    pub stiffness: Curve,
    /// Felt exponent p by key.
    pub exponent: Curve,
    /// Felt hysteresis μ, s/m.
    pub hysteresis_s_per_m: f64,
    /// Strike point as a fraction of the speaking length from the agraffe, by key.
    pub strike_position: Curve,
    /// Relative spread of the stiffness with which one hammer meets the
    /// individual strings of a key. Uneven contact is what lets the strings
    /// of one note fall out of step and produce the slow aftersound.
    pub irregularity: f64,
    /// Stiffness multiplier, with the una corda pedal fully down, for the
    /// strings the shifted hammer still hits (softer, less compacted felt).
    pub una_corda_softening: f64,
    /// Seed for the random irregularity.
    pub seed: u64,
}

impl Default for HammersConfig {
    fn default() -> Self {
        HammersConfig {
            mass_kg: Curve::linear(&[(21.0, 0.0105), (60.0, 0.0085), (108.0, 0.0045)]),
            stiffness: Curve::log(&[(21.0, 1.5e8), (36.0, 4.0e8), (60.0, 4.5e9), (96.0, 1.0e12)]),
            exponent: Curve::linear(&[(21.0, 2.2), (36.0, 2.3), (60.0, 2.5), (96.0, 3.0)]),
            hysteresis_s_per_m: 0.1,
            strike_position: Curve::linear(&[(21.0, 0.12), (60.0, 0.12), (96.0, 0.0625)]),
            irregularity: 0.05,
            una_corda_softening: 0.6,
            seed: 2,
        }
    }
}

impl HammersConfig {
    pub fn validate(&self) -> Result<()> {
        self.mass_kg
            .validate_range("piano.hammers.mass_kg", 1e-4, 0.1)?;
        self.stiffness
            .validate_range("piano.hammers.stiffness", 1e3, 1e16)?;
        self.exponent
            .validate_range("piano.hammers.exponent", 1.0, 6.0)?;
        self.strike_position
            .validate_range("piano.hammers.strike_position", 0.01, 0.5)?;
        non_negative("hammers", "hysteresis_s_per_m", self.hysteresis_s_per_m)?;
        if !(0.0..1.0).contains(&self.irregularity) {
            return Err(Error::Config(
                "piano.hammers.irregularity must be in [0, 1)".into(),
            ));
        }
        if !(0.0..=1.0).contains(&self.una_corda_softening) {
            return Err(Error::Config(
                "piano.hammers.una_corda_softening must be between 0 and 1".into(),
            ));
        }
        Ok(())
    }
}

/// Dampers: a strip of felt that adds loss to the string where it rests.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct DampersConfig {
    /// Highest key that has a damper. Keys above it always ring.
    pub last_damped_key: u8,
    /// Centre of the damper as a fraction of the speaking length from the agraffe.
    pub position: f64,
    /// Length of string covered by the damper by key, m.
    pub length_m: Curve,
    /// Viscous resistance of a damper resting on one string by key, N·s/m.
    pub resistance_n_s_per_m: Curve,
}

impl Default for DampersConfig {
    fn default() -> Self {
        DampersConfig {
            last_damped_key: 90,
            position: 0.2,
            length_m: Curve::linear(&[(21.0, 0.06), (60.0, 0.035), (90.0, 0.015)]),
            resistance_n_s_per_m: Curve::log(&[(21.0, 6.0), (60.0, 0.4), (90.0, 0.1)]),
        }
    }
}

impl DampersConfig {
    pub fn validate(&self) -> Result<()> {
        if !(0.0 < self.position && self.position < 1.0) {
            return Err(Error::Config(
                "piano.dampers.position must be between 0 and 1".into(),
            ));
        }
        self.length_m
            .validate_range("piano.dampers.length_m", 1e-3, 0.5)?;
        self.resistance_n_s_per_m
            .validate_range("piano.dampers.resistance_n_s_per_m", 0.0, 1e4)?;
        Ok(())
    }
}

/// How the fundamental of each key is chosen.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum StretchRule {
    /// Tune the way a piano tuner does: equal temperament in a middle octave,
    /// then octaves outwards so that chosen partials of the two notes
    /// coincide. Because stiff strings have sharp partials this stretches the
    /// scale.
    #[default]
    PartialMatching,
    /// Fundamentals exactly at `a4_hz · 2^((key − 69) / 12)`.
    EqualTemperament,
}

/// Tuning.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct TuningConfig {
    /// Frequency of the first partial of A4 (key 69), Hz.
    pub a4_hz: f64,
    /// How the other keys follow.
    pub stretch: StretchRule,
    /// Lowest key of the octave tuned in equal temperament.
    pub temperament_low_key: u8,
    /// Highest key of that octave.
    pub temperament_high_key: u8,
    /// Octave match above the temperament octave: `[lower, upper]` partial
    /// numbers that are made to coincide, e.g. `[2, 1]`.
    pub treble_match: [u32; 2],
    /// Octave match between `bass_break_key` and the temperament octave.
    pub tenor_match: [u32; 2],
    /// Octave match below `bass_break_key`. The long wound strings of a
    /// concert grand have little inharmonicity, so the choice of partials
    /// sets the bass stretch: with the default scale, 6:3 puts A0 about
    /// 4 cents flat of equal temperament and 12:6 about 15 cents. The
    /// MAESTRO recordings measure about 5 cents flat in the lowest register.
    pub bass_match: [u32; 2],
    /// Key below which `bass_match` is used. The default is the lowest key
    /// with plain strings, so that the wound strings follow `bass_match`.
    pub bass_break_key: u8,
    /// Whether the strings are tuned on the soundboard. The rules above
    /// place the partials of a string with rigid ends. On the instrument the
    /// bridge yields, and where the board is springy or massive at a
    /// partial's frequency the strings of a key, moving together, sound
    /// flat or sharp of that. With `coupled` the tension of each key is set
    /// so that the partial the tuner listens to sounds on its target with
    /// the strings on the board and the other keys damped (the state the
    /// solver simulates with no pedal: `solver.sympathetic_strings` and
    /// `solver.sleeping_stiffness_tolerance` are taken into account). Every
    /// other partial of the key, and the slowly decaying aftersound, move
    /// with the tension by the same interval. `false` tunes the rigid-end
    /// strings and leaves the shift in.
    pub coupled: bool,
    /// Which partial of a key `coupled` puts on its target, by key (rounded
    /// to a whole number). The default is the partial the tuning rule
    /// listens to: the first partial from the temperament octave upwards,
    /// and below it the lower-note partial of `tenor_match` and `bass_match`
    /// (the 4th and the 6th), as tuners do, because the pitch of a low note
    /// is carried by its upper partials. `{ points = [[21, 1]] }` tunes the
    /// first partial of every key; in the bass that costs tens of cents on
    /// all the other partials, because the fundamentals there interact
    /// strongly with the lowest soundboard resonances.
    pub coupled_partial: Curve,
    /// `coupled` leaves a key at its rigid-end tuning when the mode it would
    /// put on the target is less string than this (share of the mode's
    /// energy that is string motion, 0.5 to 1). Where a soundboard resonance
    /// lies almost on the target, string and board share two modes on either
    /// side of it and no tension brings a string-like mode in between; the
    /// rigid-end tuning then has the two straddle the target.
    pub coupled_min_string_share: f64,
    /// `coupled` leaves a key at its rigid-end tuning when the correction
    /// would exceed this, cents.
    pub coupled_max_correction_cents: f64,
}

impl Default for TuningConfig {
    fn default() -> Self {
        TuningConfig {
            a4_hz: 440.0,
            stretch: StretchRule::PartialMatching,
            temperament_low_key: 57,
            temperament_high_key: 69,
            treble_match: [2, 1],
            tenor_match: [4, 2],
            bass_match: [6, 3],
            bass_break_key: 41,
            coupled: true,
            coupled_partial: Curve::step(&[(21.0, 6.0), (41.0, 4.0), (57.0, 1.0)]),
            coupled_min_string_share: 0.7,
            coupled_max_correction_cents: 50.0,
        }
    }
}

impl TuningConfig {
    pub fn validate(&self) -> Result<()> {
        if !(380.0..=480.0).contains(&self.a4_hz) {
            return Err(Error::Config(
                "piano.tuning.a4_hz is outside 380..=480".into(),
            ));
        }
        if self.temperament_low_key >= self.temperament_high_key {
            return Err(Error::Config(
                "piano.tuning: temperament_low_key must be below temperament_high_key".into(),
            ));
        }
        if self.temperament_low_key < 21 || self.temperament_high_key > 108 {
            return Err(Error::Config(
                "piano.tuning: the temperament octave must lie on the keyboard (21..=108)".into(),
            ));
        }
        // Every other key is tuned to the key an octave nearer to the
        // temperament octave, which therefore has to hold all twelve notes.
        if self.temperament_high_key - self.temperament_low_key < 11 {
            return Err(Error::Config(
                "piano.tuning: the temperament octave must span at least 11 semitones".into(),
            ));
        }
        self.coupled_partial
            .validate_range("piano.tuning.coupled_partial", 1.0, 64.0)?;
        if !(0.5..=1.0).contains(&self.coupled_min_string_share) {
            return Err(Error::Config(
                "piano.tuning.coupled_min_string_share must be between 0.5 and 1".into(),
            ));
        }
        if !(0.0..=1200.0).contains(&self.coupled_max_correction_cents) {
            return Err(Error::Config(
                "piano.tuning.coupled_max_correction_cents must be between 0 and 1200".into(),
            ));
        }
        for (name, pair) in [
            ("treble_match", self.treble_match),
            ("tenor_match", self.tenor_match),
            ("bass_match", self.bass_match),
        ] {
            if pair[1] == 0 || pair[0] != 2 * pair[1] {
                return Err(Error::Config(format!(
                    "piano.tuning.{name} must be an octave pair [2n, n]"
                )));
            }
        }
        Ok(())
    }
}

/// The soundboard: a ribbed spruce plate, modelled as a rectangular, simply
/// supported, orthotropic plate with the ribs smeared into its stiffness and
/// mass.
///
/// The plate has neither bridges nor a rim that clamps its edges, both of
/// which stiffen a real board, so the default size and ribs are effective
/// values: together they put the first mode near 50 Hz, the modal density
/// near 0.05 modes per Hz and the impedance at the bridge near 10³ kg/s, as
/// measured on grand pianos, with a total mass close to that of board, ribs
/// and bridges.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct SoundboardConfig {
    /// Size along the keyboard (x), m. This is the span of the ribs.
    pub size_x_m: f64,
    /// Size away from the player (y), m.
    pub size_y_m: f64,
    /// Plate thickness, m.
    pub thickness_m: f64,
    /// Wood density, kg/m³.
    pub density_kg_m3: f64,
    /// Young's modulus along the grain, Pa. The grain runs along y.
    pub youngs_along_grain_pa: f64,
    /// Young's modulus across the grain, Pa.
    pub youngs_across_grain_pa: f64,
    /// In-plane shear modulus, Pa.
    pub shear_modulus_pa: f64,
    /// Poisson's ratio for strain across the grain caused by stress along it.
    pub poisson_ratio: f64,
    /// Rib height, m. Ribs run across the grain (along x), glued underneath;
    /// a rib and the strip of plate above it bend together as a T-section.
    pub rib_height_m: f64,
    /// Rib width, m.
    pub rib_width_m: f64,
    /// Distance between ribs, m.
    pub rib_spacing_m: f64,
    /// Loss factor η by frequency in Hz. A mode at angular frequency ω decays
    /// at η·ω/2.
    pub loss_factor: Curve,
    /// Modes above this frequency are left out, Hz.
    pub max_frequency_hz: f64,
    /// Upper limit on the number of modes.
    pub max_modes: usize,
    /// Bridge position by key along x, as a fraction of `size_x_m`.
    pub bridge_x: Curve,
    /// Bridge position by key along y, as a fraction of `size_y_m`.
    pub bridge_y: Curve,
    /// Where keybed impacts enter the board, as fractions of the two sizes.
    pub keybed_point: [f64; 2],
    /// Factor by which the bridge raises the impedance the strings work
    /// against. The strings meet the board through the bridge, a stiff maple
    /// beam that this plate model does not contain; the beam's own impedance
    /// (about 500 kg/s at 440 Hz for a 30 × 35 mm bridge) adds to the
    /// plate's. The mode shape values at the bridge points are divided by the
    /// square root of this factor, which acts as a lever between string and
    /// board: decay rates into the board and the pull of the board on the
    /// string frequencies both fall by the factor. 1 attaches the strings
    /// directly to the plate.
    pub bridge_impedance_factor: f64,
}

impl Default for SoundboardConfig {
    fn default() -> Self {
        SoundboardConfig {
            size_x_m: 1.25,
            size_y_m: 1.50,
            thickness_m: 0.009,
            density_kg_m3: 420.0,
            youngs_along_grain_pa: 1.1e10,
            youngs_across_grain_pa: 0.8e9,
            shear_modulus_pa: 0.7e9,
            poisson_ratio: 0.37,
            rib_height_m: 0.038,
            rib_width_m: 0.028,
            rib_spacing_m: 0.11,
            // The upper part of the range measured on assembled soundboards
            // (damping ratios of 1 to 3 %, loss factors of twice that).
            loss_factor: Curve::log(&[(50.0, 0.04), (1_000.0, 0.03), (10_000.0, 0.06)]),
            max_frequency_hz: 10_000.0,
            max_modes: 1200,
            bridge_x: Curve::linear(&[(21.0, 0.30), (40.0, 0.55), (41.0, 0.12), (108.0, 0.93)]),
            bridge_y: Curve::linear(&[
                (21.0, 0.88),
                (40.0, 0.72),
                (41.0, 0.80),
                (72.0, 0.38),
                (108.0, 0.10),
            ]),
            keybed_point: [0.5, 0.04],
            bridge_impedance_factor: 2.0,
        }
    }
}

impl SoundboardConfig {
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("size_x_m", self.size_x_m),
            ("size_y_m", self.size_y_m),
            ("thickness_m", self.thickness_m),
            ("density_kg_m3", self.density_kg_m3),
            ("youngs_along_grain_pa", self.youngs_along_grain_pa),
            ("youngs_across_grain_pa", self.youngs_across_grain_pa),
            ("shear_modulus_pa", self.shear_modulus_pa),
            ("rib_spacing_m", self.rib_spacing_m),
            ("max_frequency_hz", self.max_frequency_hz),
        ] {
            positive("soundboard", name, value)?;
        }
        non_negative("soundboard", "rib_height_m", self.rib_height_m)?;
        non_negative("soundboard", "rib_width_m", self.rib_width_m)?;
        if !(0.0..0.5).contains(&self.poisson_ratio) {
            return Err(Error::Config(
                "piano.soundboard.poisson_ratio must be in [0, 0.5)".into(),
            ));
        }
        if self.max_modes == 0 {
            return Err(Error::Config(
                "piano.soundboard.max_modes must be at least 1".into(),
            ));
        }
        self.loss_factor
            .validate_range("piano.soundboard.loss_factor", 1e-5, 1.0)?;
        self.bridge_x
            .validate_range("piano.soundboard.bridge_x", 0.0, 1.0)?;
        self.bridge_y
            .validate_range("piano.soundboard.bridge_y", 0.0, 1.0)?;
        if !(0.1..=100.0).contains(&self.bridge_impedance_factor) {
            return Err(Error::Config(
                "piano.soundboard.bridge_impedance_factor must be between 0.1 and 100".into(),
            ));
        }
        if self.keybed_point.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Err(Error::Config(
                "piano.soundboard.keybed_point must lie in the unit square".into(),
            ));
        }
        Ok(())
    }
}

/// How the vibrating soundboard is turned into sound sources for the room.
///
/// The board is cut into `panels_x × panels_y` panels. Each panel becomes a
/// point source at its centre that sends a different signal into each of a
/// set of directions, computed from the far-field radiation of the board's
/// modes.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct RadiationConfig {
    /// Number of panels along x.
    pub panels_x: usize,
    /// Number of panels along y.
    pub panels_y: usize,
    /// Number of directions above the board; the same number is used below.
    pub directions_per_hemisphere: usize,
    /// Gain of the radiation below the board relative to above. −1 is a free
    /// plate (the two sides are in antiphase); 0 is a plate in a baffle that
    /// only radiates upwards.
    pub underside_gain: f64,
}

impl Default for RadiationConfig {
    fn default() -> Self {
        RadiationConfig {
            panels_x: 2,
            panels_y: 1,
            directions_per_hemisphere: 6,
            underside_gain: -1.0,
        }
    }
}

impl RadiationConfig {
    pub fn validate(&self) -> Result<()> {
        if self.panels_x == 0 || self.panels_y == 0 || self.directions_per_hemisphere == 0 {
            return Err(Error::Config(
                "piano.radiation: panel and direction counts must be at least 1".into(),
            ));
        }
        if !(-1.0..=1.0).contains(&self.underside_gain) {
            return Err(Error::Config(
                "piano.radiation.underside_gain must be between -1 and 1".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        StringsConfig::default().validate().unwrap();
        HammersConfig::default().validate().unwrap();
        DampersConfig::default().validate().unwrap();
        TuningConfig::default().validate().unwrap();
        SoundboardConfig::default().validate().unwrap();
        RadiationConfig::default().validate().unwrap();
    }

    #[test]
    fn temperament_octave_must_hold_twelve_notes_on_the_keyboard() {
        let tuning = |low, high| TuningConfig {
            temperament_low_key: low,
            temperament_high_key: high,
            ..TuningConfig::default()
        };
        assert!(tuning(57, 69).validate().is_ok());
        assert!(tuning(57, 68).validate().is_ok());
        assert!(tuning(21, 32).validate().is_ok());
        assert!(tuning(97, 108).validate().is_ok());
        assert!(tuning(57, 67).validate().is_err());
        assert!(tuning(69, 57).validate().is_err());
        assert!(tuning(20, 40).validate().is_err());
        assert!(tuning(100, 112).validate().is_err());
    }

    #[test]
    fn octave_matches_must_be_octave_pairs() {
        for (pair, ok) in [
            ([2, 1], true),
            ([12, 6], true),
            ([3, 1], false),
            ([0, 0], false),
        ] {
            let tuning = TuningConfig {
                bass_match: pair,
                ..TuningConfig::default()
            };
            assert_eq!(tuning.validate().is_ok(), ok, "{pair:?}");
        }
    }

    #[test]
    fn coupled_tuning_settings_are_checked() {
        let ok = TuningConfig::default();
        assert!(ok.coupled, "tuned on the soundboard by default");
        // Bass by the 6th partial, tenor by the 4th, the rest by the first:
        // the lower-note partials of the default octave matches.
        assert_eq!(ok.coupled_partial.eval_key(21), ok.bass_match[0] as f64);
        assert_eq!(ok.coupled_partial.eval_key(ok.bass_break_key - 1), 6.0);
        assert_eq!(
            ok.coupled_partial.eval_key(ok.bass_break_key),
            ok.tenor_match[0] as f64
        );
        assert_eq!(ok.coupled_partial.eval_key(ok.temperament_low_key - 1), 4.0);
        assert_eq!(ok.coupled_partial.eval_key(ok.temperament_low_key), 1.0);
        assert_eq!(ok.coupled_partial.eval_key(108), 1.0);
        for bad in [
            TuningConfig {
                coupled_min_string_share: 0.4,
                ..ok.clone()
            },
            TuningConfig {
                coupled_min_string_share: f64::NAN,
                ..ok.clone()
            },
            TuningConfig {
                coupled_max_correction_cents: -1.0,
                ..ok.clone()
            },
            TuningConfig {
                coupled_partial: Curve::constant(0.0),
                ..ok.clone()
            },
            TuningConfig {
                coupled_partial: Curve::step(&[]),
                ..ok.clone()
            },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
        let first = TuningConfig {
            coupled_partial: Curve::constant(1.0),
            coupled: false,
            ..ok
        };
        assert!(first.validate().is_ok());
    }

    #[test]
    fn negative_and_non_finite_values_are_rejected() {
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            let strings = StringsConfig {
                unison_detune_cents: bad,
                ..StringsConfig::default()
            };
            assert!(strings.validate().is_err());
            let strings = StringsConfig {
                horizontal_detune_cents: bad * 1000.0,
                ..StringsConfig::default()
            };
            assert!(strings.validate().is_err());
            let hammers = HammersConfig {
                hysteresis_s_per_m: bad,
                ..HammersConfig::default()
            };
            assert!(hammers.validate().is_err());
            let board = SoundboardConfig {
                rib_height_m: bad,
                ..SoundboardConfig::default()
            };
            assert!(board.validate().is_err());
            let board = SoundboardConfig {
                rib_width_m: bad,
                ..SoundboardConfig::default()
            };
            assert!(board.validate().is_err());
        }
        // A plate without ribs is allowed.
        let board = SoundboardConfig {
            rib_height_m: 0.0,
            rib_width_m: 0.0,
            ..SoundboardConfig::default()
        };
        assert!(board.validate().is_ok());
    }
}
