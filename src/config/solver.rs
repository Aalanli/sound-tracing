//! `[solver]`: numerical settings of the instrument simulation.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Numerical settings of the coupled hammer, string and soundboard simulation.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct SolverConfig {
    /// The instrument is simulated at `render.sample_rate × oversampling` and
    /// then low-pass filtered down. Higher values resolve the hammer contact
    /// better and cost proportionally more.
    pub oversampling: u32,
    /// How often damper positions and other slow controls are re-read, in
    /// simulation steps.
    pub control_interval: u32,
    /// A damped string is put to sleep once its energy has fallen this far
    /// below the loudest string energy seen so far, dB (negative). Energies
    /// are taken per key: the strings of one key sleep and wake together.
    pub sleep_threshold_db: f64,
    /// Whether strings that were never struck are simulated while their
    /// dampers are up. Turning this off removes sympathetic resonance and
    /// makes pedalled passages much cheaper: a string is then only simulated
    /// from its strike until its energy has fallen below the sleep threshold.
    pub sympathetic_strings: bool,
    /// A sleeping string still pulls on the bridge: its tension resists the
    /// tilt the bridge gives it, which stiffens the soundboard. That term is
    /// kept for every string, asleep or not, on the board modes whose
    /// stiffness all strings together raise by more than this fraction (the
    /// lowest ones; for the rest it does not matter). Without it the lowest
    /// soundboard resonances would move whenever strings wake or fall
    /// asleep, for instance with the sustain pedal. Zero keeps the term on
    /// every mode, at the cost of the full bridge coupling at every step; a
    /// huge value (`1e30`) drops it, so that a sleeping string costs nothing
    /// and does nothing.
    pub sleeping_stiffness_tolerance: f64,
    /// A hammer is taken out of the simulation once it has moved this far
    /// clear of every string it strikes, m. Until then it can touch the
    /// strings again.
    pub hammer_release_distance_m: f64,
    /// The render stops before `render.tail_s` has passed once the output
    /// has stayed below `render.tail_threshold_db` for this long, seconds.
    pub tail_window_s: f64,
    /// Upper edge of the flat part of the decimation filter, as a fraction of
    /// the output Nyquist frequency. The filter falls from there to its full
    /// attenuation at the output Nyquist frequency, so nothing above it folds
    /// back. Unused when `oversampling = 1`.
    pub decimation_passband: f64,
    /// Stop-band attenuation of the decimation filter, dB (positive).
    pub decimation_attenuation_db: f64,
}

impl Default for SolverConfig {
    fn default() -> Self {
        SolverConfig {
            oversampling: 2,
            control_interval: 32,
            sleep_threshold_db: -100.0,
            sympathetic_strings: true,
            sleeping_stiffness_tolerance: 5.0e-3,
            hammer_release_distance_m: 1.0e-3,
            tail_window_s: 0.1,
            decimation_passband: 0.9,
            decimation_attenuation_db: 120.0,
        }
    }
}

impl SolverConfig {
    pub fn validate(&self) -> Result<()> {
        if !(1..=8).contains(&self.oversampling) {
            return Err(Error::Config(
                "solver.oversampling must be between 1 and 8".into(),
            ));
        }
        if self.control_interval == 0 {
            return Err(Error::Config(
                "solver.control_interval must be at least 1".into(),
            ));
        }
        if self.sleep_threshold_db.is_nan() || self.sleep_threshold_db >= 0.0 {
            return Err(Error::Config(
                "solver.sleep_threshold_db must be negative".into(),
            ));
        }
        if self.sleeping_stiffness_tolerance.is_nan() || self.sleeping_stiffness_tolerance < 0.0 {
            return Err(Error::Config(
                "solver.sleeping_stiffness_tolerance must not be negative".into(),
            ));
        }
        if !(self.hammer_release_distance_m >= 0.0 && self.hammer_release_distance_m.is_finite()) {
            return Err(Error::Config(
                "solver.hammer_release_distance_m must not be negative".into(),
            ));
        }
        if !(self.tail_window_s >= 0.0 && self.tail_window_s.is_finite()) {
            return Err(Error::Config(
                "solver.tail_window_s must not be negative".into(),
            ));
        }
        if !(0.5..=0.98).contains(&self.decimation_passband) {
            return Err(Error::Config(
                "solver.decimation_passband must be between 0.5 and 0.98".into(),
            ));
        }
        if !(40.0..=160.0).contains(&self.decimation_attenuation_db) {
            return Err(Error::Config(
                "solver.decimation_attenuation_db must be between 40 and 160".into(),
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
        SolverConfig::default().validate().unwrap();
    }

    #[test]
    fn bad_values_are_rejected() {
        let ok = SolverConfig::default();
        for bad in [
            SolverConfig {
                oversampling: 0,
                ..ok.clone()
            },
            SolverConfig {
                oversampling: 9,
                ..ok.clone()
            },
            SolverConfig {
                control_interval: 0,
                ..ok.clone()
            },
            SolverConfig {
                sleep_threshold_db: 0.0,
                ..ok.clone()
            },
            SolverConfig {
                sleep_threshold_db: f64::NAN,
                ..ok.clone()
            },
            SolverConfig {
                sleeping_stiffness_tolerance: -1.0,
                ..ok.clone()
            },
            SolverConfig {
                sleeping_stiffness_tolerance: f64::NAN,
                ..ok.clone()
            },
            SolverConfig {
                hammer_release_distance_m: -1.0,
                ..ok.clone()
            },
            SolverConfig {
                tail_window_s: -0.1,
                ..ok.clone()
            },
            SolverConfig {
                decimation_passband: 1.0,
                ..ok.clone()
            },
            SolverConfig {
                decimation_attenuation_db: 10.0,
                ..ok.clone()
            },
        ] {
            assert!(bad.validate().is_err(), "{bad:?} should be rejected");
        }
    }
}
