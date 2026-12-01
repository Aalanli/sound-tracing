//! Every parameter of the synthesizer, as structs that deserialize from TOML.
//!
//! [`Config`] is the root. Every field has a default, so a TOML file only
//! needs the values it changes:
//!
//! ```toml
//! [render]
//! sample_rate = 44100
//!
//! [piano.tuning]
//! a4_hz = 442.0
//! ```
//!
//! Unknown keys are rejected, so typos do not pass silently.

mod action;
mod piano;
mod room;
mod solver;
mod touch;

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

pub use action::{ActionConfig, PedalConfig, PedalMechanics, ThumpConfig};
pub use piano::{
    DampersConfig, HammersConfig, RadiationConfig, SoundboardConfig, StretchRule, StringsConfig,
    TuningConfig,
};
pub use room::{
    BAND_CENTERS_HZ, BAND_COUNT, Material, Microphone, MicrophonePattern, Panel, PianoPlacement,
    RoomConfig, RoomMode, SurfaceAssignment,
};
pub use solver::SolverConfig;
pub use touch::{AttackShape, OnsetReference, PedalTouchConfig, ReleaseReference, TouchConfig};

/// The root configuration.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Output format and level.
    pub render: RenderConfig,
    /// The air the sound travels through.
    pub air: AirConfig,
    /// How MIDI is turned into key and pedal forces.
    pub touch: TouchConfig,
    /// The instrument.
    pub piano: PianoConfig,
    /// Numerical settings of the instrument simulation.
    pub solver: SolverConfig,
    /// The room, the piano's place in it and the microphones.
    pub room: RoomConfig,
}

impl Config {
    /// Parse a TOML document and validate the result.
    pub fn from_toml_str(text: &str) -> Result<Self> {
        let config: Config = toml::from_str(text)?;
        config.validate()?;
        Ok(config)
    }

    /// Read and parse a TOML file.
    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| Error::file(path, e))?;
        Self::from_toml_str(&text)
    }

    /// Serialize to TOML, including every default value.
    pub fn to_toml_string(&self) -> Result<String> {
        toml::to_string_pretty(self).map_err(|e| Error::Config(e.to_string()))
    }

    /// Check every section for values that cannot be simulated.
    pub fn validate(&self) -> Result<()> {
        self.render.validate()?;
        self.air.validate()?;
        self.touch.validate()?;
        self.piano.validate()?;
        self.solver.validate()?;
        self.room.validate()?;
        Ok(())
    }
}

/// How the output level is set.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Normalize {
    /// Scale each render so its largest sample sits at `peak_dbfs`.
    #[default]
    Peak,
    /// Keep physical levels: divide the pressure by `pascals_full_scale`.
    /// Loudness differences between renders are preserved.
    None,
}

/// Output format and level.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct RenderConfig {
    /// Output sample rate, Hz.
    pub sample_rate: u32,
    /// Longest time rendered after the last control change, seconds.
    pub tail_s: f64,
    /// The render stops early once the instrument's output has stayed this
    /// far below its peak, dB (negative).
    pub tail_threshold_db: f64,
    /// How the output level is set.
    pub normalize: Normalize,
    /// Peak level for `normalize = "peak"`, dB relative to full scale.
    pub peak_dbfs: f64,
    /// Pressure that maps to full scale for `normalize = "none"`, Pa.
    pub pascals_full_scale: f64,
}

impl Default for RenderConfig {
    fn default() -> Self {
        RenderConfig {
            sample_rate: 48_000,
            tail_s: 6.0,
            tail_threshold_db: -70.0,
            normalize: Normalize::Peak,
            peak_dbfs: -1.0,
            pascals_full_scale: 20.0,
        }
    }
}

impl RenderConfig {
    pub fn validate(&self) -> Result<()> {
        if !(8_000..=384_000).contains(&self.sample_rate) {
            return Err(Error::Config(format!(
                "render.sample_rate {} is outside 8000..=384000",
                self.sample_rate
            )));
        }
        if !(self.tail_s >= 0.0) {
            return Err(Error::Config("render.tail_s must not be negative".into()));
        }
        if !(self.tail_threshold_db < 0.0) {
            return Err(Error::Config(
                "render.tail_threshold_db must be negative".into(),
            ));
        }
        if !(self.pascals_full_scale > 0.0) {
            return Err(Error::Config(
                "render.pascals_full_scale must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// The air the sound travels through.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct AirConfig {
    /// Temperature, °C.
    pub temperature_c: f64,
    /// Relative humidity, percent.
    pub relative_humidity: f64,
    /// Static pressure, Pa.
    pub pressure_pa: f64,
}

impl Default for AirConfig {
    fn default() -> Self {
        AirConfig {
            temperature_c: 20.0,
            relative_humidity: 50.0,
            pressure_pa: 101_325.0,
        }
    }
}

impl AirConfig {
    /// Speed of sound, m/s.
    pub fn sound_speed(&self) -> f64 {
        331.3 * (1.0 + self.temperature_c / 273.15).sqrt()
    }

    /// Density of (dry) air, kg/m³.
    pub fn density(&self) -> f64 {
        const GAS_CONSTANT_DRY_AIR: f64 = 287.05;
        self.pressure_pa / (GAS_CONSTANT_DRY_AIR * (self.temperature_c + 273.15))
    }

    pub fn validate(&self) -> Result<()> {
        if !(-40.0..=60.0).contains(&self.temperature_c) {
            return Err(Error::Config(
                "air.temperature_c is outside -40..=60".into(),
            ));
        }
        if !(0.0..=100.0).contains(&self.relative_humidity) {
            return Err(Error::Config(
                "air.relative_humidity is outside 0..=100".into(),
            ));
        }
        if !(self.pressure_pa > 0.0) {
            return Err(Error::Config("air.pressure_pa must be positive".into()));
        }
        Ok(())
    }
}

/// The instrument: mechanism, strings, hammers, soundboard.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(default, deny_unknown_fields)]
pub struct PianoConfig {
    /// Key and hammer mechanism.
    pub action: ActionConfig,
    /// Pedal mechanisms.
    pub pedals: PedalConfig,
    /// String scale: lengths, diameters, losses.
    pub strings: StringsConfig,
    /// Hammer masses and felt.
    pub hammers: HammersConfig,
    /// Dampers.
    pub dampers: DampersConfig,
    /// Tuning rule.
    pub tuning: TuningConfig,
    /// Soundboard plate and bridge.
    pub soundboard: SoundboardConfig,
    /// How the soundboard is turned into sound sources.
    pub radiation: RadiationConfig,
}

impl PianoConfig {
    pub fn validate(&self) -> Result<()> {
        self.action.validate()?;
        self.pedals.validate()?;
        self.strings.validate()?;
        self.hammers.validate()?;
        self.dampers.validate()?;
        self.tuning.validate()?;
        self.soundboard.validate()?;
        self.radiation.validate()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        Config::default().validate().unwrap();
    }

    #[test]
    fn default_config_round_trips_through_toml() {
        let config = Config::default();
        let text = config.to_toml_string().unwrap();
        let back = Config::from_toml_str(&text).unwrap();
        assert_eq!(config, back);
    }

    #[test]
    fn partial_toml_keeps_other_defaults() {
        let config = Config::from_toml_str(
            r#"
            [render]
            sample_rate = 44100

            [piano.tuning]
            a4_hz = 442.0

            [piano.strings]
            speaking_length_m = { interp = "log", points = [[21, 1.5], [108, 0.05]] }
            "#,
        )
        .unwrap();
        assert_eq!(config.render.sample_rate, 44_100);
        assert_eq!(config.piano.tuning.a4_hz, 442.0);
        assert_eq!(config.piano.strings.speaking_length_m.points.len(), 2);
        assert_eq!(config.render.tail_s, RenderConfig::default().tail_s);
        assert_eq!(config.room, RoomConfig::default());
    }

    #[test]
    fn unknown_keys_are_rejected() {
        assert!(Config::from_toml_str("[render]\nsample_rat = 44100\n").is_err());
        assert!(Config::from_toml_str("[nonsense]\nx = 1\n").is_err());
    }

    #[test]
    fn invalid_values_are_rejected() {
        assert!(Config::from_toml_str("[render]\nsample_rate = 10\n").is_err());
        assert!(Config::from_toml_str("[air]\nrelative_humidity = 150.0\n").is_err());
    }

    #[test]
    fn air_properties_are_physical() {
        let air = AirConfig::default();
        assert!((air.sound_speed() - 343.2).abs() < 0.5);
        assert!((air.density() - 1.204).abs() < 0.005);
    }
}
