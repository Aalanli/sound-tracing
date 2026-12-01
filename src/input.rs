//! The input format: forces on keys and pedals over time.
//!
//! A [`Performance`] is a sparse list of [`PressWindow`]s. Each window carries
//! force samples for one key or pedal. Inside a window the force is linearly
//! interpolated between samples; outside every window it is zero. Window
//! boundaries carry no meaning of their own: note start, loudness and note end
//! are derived from the force by the action model.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// MIDI number of the lowest key, A0.
pub const FIRST_KEY: u8 = 21;
/// MIDI number of the highest key, C8.
pub const LAST_KEY: u8 = 108;
/// Number of keys on the keyboard.
pub const KEY_COUNT: usize = 88;

/// Index of a key in per-key arrays (`key - 21`), or `None` when off the keyboard.
pub fn key_index(key: u8) -> Option<usize> {
    (FIRST_KEY..=LAST_KEY)
        .contains(&key)
        .then(|| (key - FIRST_KEY) as usize)
}

/// One of the three pedals of a grand piano.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Pedal {
    /// Right pedal: lifts every damper.
    Sustain,
    /// Middle pedal: holds up the dampers of the keys that are down when it is pressed.
    Sostenuto,
    /// Left pedal: shifts the hammers sideways.
    UnaCorda,
}

impl Pedal {
    /// All pedals, in a fixed order.
    pub const ALL: [Pedal; 3] = [Pedal::Sustain, Pedal::Sostenuto, Pedal::UnaCorda];
}

/// What a force is applied to.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Channel {
    /// A key, by MIDI number: 21 (A0) to 108 (C8).
    Key(u8),
    /// A pedal.
    Pedal(Pedal),
}

/// A force value at an instant.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(from = "(f64, f32)", into = "(f64, f32)")]
pub struct ForceSample {
    /// Time in seconds from the start of the performance.
    pub t: f64,
    /// Downward force in newtons, measured at the front playing surface of a
    /// key or at the tip of a pedal. Never negative.
    pub force: f32,
}

impl From<(f64, f32)> for ForceSample {
    fn from((t, force): (f64, f32)) -> Self {
        ForceSample { t, force }
    }
}

impl From<ForceSample> for (f64, f32) {
    fn from(s: ForceSample) -> Self {
        (s.t, s.force)
    }
}

/// A run of force samples on one channel.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PressWindow {
    /// The key or pedal the force acts on.
    pub channel: Channel,
    /// Samples with strictly increasing time. In TOML each is `[t, force]`.
    pub samples: Vec<ForceSample>,
}

impl PressWindow {
    /// Build a window from `(time, force)` pairs.
    pub fn new(channel: Channel, samples: &[(f64, f32)]) -> Self {
        PressWindow {
            channel,
            samples: samples.iter().map(|&s| s.into()).collect(),
        }
    }

    /// Time of the first sample.
    pub fn start(&self) -> f64 {
        self.samples.first().map_or(0.0, |s| s.t)
    }

    /// Time of the last sample.
    pub fn end(&self) -> f64 {
        self.samples.last().map_or(0.0, |s| s.t)
    }

    /// Force at time `t`: interpolated inside the window, zero outside it.
    pub fn force_at(&self, t: f64) -> f64 {
        let s = &self.samples;
        if s.is_empty() || t < s[0].t || t > s[s.len() - 1].t {
            return 0.0;
        }
        let i = s.partition_point(|p| p.t <= t);
        if i == s.len() {
            return s[i - 1].force as f64;
        }
        let (a, b) = (s[i - 1], s[i]);
        let (fa, fb) = (a.force as f64, b.force as f64);
        fa + (fb - fa) * (t - a.t) / (b.t - a.t)
    }

    /// Check the rules for a single window.
    pub fn validate(&self) -> Result<()> {
        if let Channel::Key(key) = self.channel
            && key_index(key).is_none()
        {
            return Err(Error::Input(format!(
                "key {key} is outside the keyboard ({FIRST_KEY}..={LAST_KEY})"
            )));
        }
        if self.samples.is_empty() {
            return Err(Error::Input(format!(
                "window on {:?} has no samples",
                self.channel
            )));
        }
        for (i, s) in self.samples.iter().enumerate() {
            if !s.t.is_finite() || s.t < 0.0 {
                return Err(Error::Input(format!(
                    "window on {:?}: sample {i} has invalid time {}",
                    self.channel, s.t
                )));
            }
            if !s.force.is_finite() || s.force < 0.0 {
                return Err(Error::Input(format!(
                    "window on {:?}: sample {i} has invalid force {}",
                    self.channel, s.force
                )));
            }
            if i > 0 && s.t <= self.samples[i - 1].t {
                return Err(Error::Input(format!(
                    "window on {:?}: sample times must strictly increase (sample {i})",
                    self.channel
                )));
            }
        }
        Ok(())
    }
}

/// A complete record of what the player does: every key and pedal force over time.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct Performance {
    /// Windows sorted by start time. Windows on the same channel never overlap.
    #[serde(default)]
    pub windows: Vec<PressWindow>,
}

impl Performance {
    /// Sort the windows by start time and validate the result.
    pub fn new(mut windows: Vec<PressWindow>) -> Result<Self> {
        windows.sort_by(|a, b| a.start().total_cmp(&b.start()));
        let performance = Performance { windows };
        performance.validate()?;
        Ok(performance)
    }

    /// Check every rule of the input format.
    pub fn validate(&self) -> Result<()> {
        for w in &self.windows {
            w.validate()?;
        }
        for pair in self.windows.windows(2) {
            if pair[1].start() < pair[0].start() {
                return Err(Error::Input(
                    "windows must be sorted by start time".to_string(),
                ));
            }
        }
        // Same-channel windows may touch but not overlap.
        let mut last_end: std::collections::HashMap<Channel, f64> = Default::default();
        for w in &self.windows {
            if let Some(&end) = last_end.get(&w.channel)
                && w.start() < end
            {
                return Err(Error::Input(format!(
                    "windows on {:?} overlap at t = {}",
                    w.channel,
                    w.start()
                )));
            }
            last_end.insert(w.channel, w.end());
        }
        Ok(())
    }

    /// Time of the last force sample on any channel.
    pub fn end_time(&self) -> f64 {
        self.windows.iter().map(|w| w.end()).fold(0.0, f64::max)
    }

    /// Windows of one channel, in time order.
    pub fn windows_for(&self, channel: Channel) -> impl Iterator<Item = &PressWindow> {
        self.windows.iter().filter(move |w| w.channel == channel)
    }

    /// Force on a channel at time `t`. Linear in the number of windows; meant
    /// for tests and inspection, not for inner loops.
    pub fn force_at(&self, channel: Channel, t: f64) -> f64 {
        self.windows_for(channel)
            .find(|w| t >= w.start() && t <= w.end())
            .map_or(0.0, |w| w.force_at(t))
    }

    /// Every channel that has at least one window, sorted.
    pub fn channels(&self) -> Vec<Channel> {
        let mut channels: Vec<Channel> = self.windows.iter().map(|w| w.channel).collect();
        channels.sort();
        channels.dedup();
        channels
    }

    /// Parse a performance from TOML and validate it.
    pub fn from_toml_str(text: &str) -> Result<Self> {
        let performance: Performance = toml::from_str(text)?;
        performance.validate()?;
        Ok(performance)
    }

    /// Serialize to TOML.
    pub fn to_toml_string(&self) -> Result<String> {
        toml::to_string(self).map_err(|e| Error::Input(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn middle_c() -> PressWindow {
        PressWindow::new(
            Channel::Key(60),
            &[
                (1.000, 0.0),
                (1.004, 6.0),
                (1.035, 6.0),
                (1.045, 1.0),
                (2.500, 1.0),
                (2.520, 0.0),
            ],
        )
    }

    #[test]
    fn force_is_interpolated_inside_and_zero_outside() {
        let w = middle_c();
        assert_eq!(w.force_at(0.5), 0.0);
        assert!((w.force_at(1.002) - 3.0).abs() < 1e-6);
        assert!((w.force_at(1.5) - 1.0).abs() < 1e-6);
        assert_eq!(w.force_at(3.0), 0.0);
    }

    #[test]
    fn splitting_a_window_does_not_change_the_force() {
        let whole = Performance::new(vec![middle_c()]).unwrap();
        let first = PressWindow::new(
            Channel::Key(60),
            &[(1.000, 0.0), (1.004, 6.0), (1.035, 6.0)],
        );
        let second = PressWindow::new(
            Channel::Key(60),
            &[(1.035, 6.0), (1.045, 1.0), (2.500, 1.0), (2.520, 0.0)],
        );
        let split = Performance::new(vec![second, first]).unwrap();
        for i in 0..400 {
            let t = 0.9 + i as f64 * 0.005;
            let (a, b) = (
                whole.force_at(Channel::Key(60), t),
                split.force_at(Channel::Key(60), t),
            );
            assert!((a - b).abs() < 1e-6, "t = {t}: {a} vs {b}");
        }
    }

    #[test]
    fn validation_catches_rule_violations() {
        let bad_key = PressWindow::new(Channel::Key(5), &[(0.0, 1.0)]);
        assert!(Performance::new(vec![bad_key]).is_err());
        let negative = PressWindow::new(Channel::Key(60), &[(0.0, -1.0)]);
        assert!(Performance::new(vec![negative]).is_err());
        let backwards = PressWindow::new(Channel::Key(60), &[(1.0, 1.0), (0.5, 1.0)]);
        assert!(Performance::new(vec![backwards]).is_err());
        let a = PressWindow::new(Channel::Key(60), &[(0.0, 1.0), (2.0, 1.0)]);
        let b = PressWindow::new(Channel::Key(60), &[(1.0, 1.0), (3.0, 1.0)]);
        assert!(Performance::new(vec![a.clone(), b.clone()]).is_err());
        let other_key = PressWindow {
            channel: Channel::Key(61),
            ..b
        };
        assert!(Performance::new(vec![a, other_key]).is_ok());
    }

    #[test]
    fn toml_round_trip() {
        let pedal = PressWindow::new(
            Channel::Pedal(Pedal::Sustain),
            &[(0.9, 0.0), (1.0, 30.0), (4.0, 30.0), (4.2, 0.0)],
        );
        let p = Performance::new(vec![middle_c(), pedal]).unwrap();
        let text = p.to_toml_string().unwrap();
        let back = Performance::from_toml_str(&text).unwrap();
        assert_eq!(p, back);
    }

    #[test]
    fn toml_is_readable_by_hand() {
        let text = r#"
            [[windows]]
            channel = { pedal = "sustain" }
            samples = [[0.9, 0.0], [1.0, 30.0], [4.0, 30.0], [4.2, 0.0]]

            [[windows]]
            channel = { key = 60 }
            samples = [[1.0, 0], [1.004, 6], [1.035, 6], [1.045, 1], [2.5, 1], [2.52, 0]]
        "#;
        let p = Performance::from_toml_str(text).unwrap();
        assert_eq!(p.windows.len(), 2);
        assert_eq!(
            p.channels(),
            vec![Channel::Key(60), Channel::Pedal(Pedal::Sustain)]
        );
        assert!((p.end_time() - 4.2).abs() < 1e-12);
    }
}
