//! Settings of an evaluation run, as structs that deserialize from TOML.
//!
//! ```toml
//! [dataset]
//! root = "data/maestro-v3.0.0"
//! splits = ["validation"]
//! max_items = 4
//!
//! [excerpt]
//! start_s = 20.0
//! duration_s = 15.0
//! ```
//!
//! Every field has a default and unknown keys are rejected.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::baseline::AdditiveConfig;
use crate::error::{Error, Result};
use crate::metrics::{AlignConfig, MetricsConfig};

/// How the pairs of MIDI and audio files are laid out on disk.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    /// MAESTRO if the root holds a `maestro-*.csv` index, pairs otherwise.
    #[default]
    Auto,
    /// The MAESTRO dataset: a CSV index that names a MIDI and an audio file
    /// per performance, with composer, title, split, year and duration.
    Maestro,
    /// Any directory tree in which a `.mid` or `.midi` file has a `.wav`
    /// file of the same name beside it.
    Pairs,
}

/// The order in which pairs are taken, which matters when `max_items`
/// selects only some of them.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Order {
    /// As the index lists them (MAESTRO) or by path (pairs).
    AsListed,
    /// By the path of the MIDI file.
    Name,
    /// Shortest recording first: the cheapest way to a first result.
    #[default]
    ShortestFirst,
    /// Longest recording first.
    LongestFirst,
    /// A reproducible random order set by `seed`: a fair sample of a large
    /// dataset.
    Shuffled,
}

/// Which pairs of the dataset are evaluated.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct DatasetConfig {
    /// Directory of the dataset.
    pub root: PathBuf,
    /// How the dataset is laid out.
    pub layout: Layout,
    /// Keep only these splits (`train`, `validation`, `test`); all when
    /// empty. Only MAESTRO has splits; other layouts ignore this.
    pub splits: Vec<String>,
    /// Keep only pairs whose path, composer or title contains one of these
    /// strings (ignoring case); all when empty.
    pub contains: Vec<String>,
    /// Order in which pairs are taken.
    pub order: Order,
    /// Seed of the `shuffled` order.
    pub seed: u64,
    /// Evaluate at most this many pairs; zero means all.
    pub max_items: usize,
}

impl Default for DatasetConfig {
    fn default() -> Self {
        DatasetConfig {
            root: PathBuf::from("data/maestro-v3.0.0"),
            layout: Layout::Auto,
            splits: Vec::new(),
            contains: Vec::new(),
            order: Order::ShortestFirst,
            seed: 0,
            max_items: 8,
        }
    }
}

impl DatasetConfig {
    pub fn validate(&self) -> Result<()> {
        if self.root.as_os_str().is_empty() {
            return Err(Error::Config("dataset.root must not be empty".into()));
        }
        if self
            .splits
            .iter()
            .chain(&self.contains)
            .any(|s| s.is_empty())
        {
            return Err(Error::Config(
                "dataset.splits and dataset.contains must not hold empty strings".into(),
            ));
        }
        Ok(())
    }
}

/// Which part of each piece is rendered and compared.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ExcerptConfig {
    /// Start of the excerpt, seconds into the piece.
    pub start_s: f64,
    /// Length of the excerpt, seconds; zero means to the end of the
    /// recording.
    pub duration_s: f64,
    /// When the excerpt does not start at the beginning, the render starts
    /// this much earlier (and the extra is cut off), so that notes already
    /// sounding at the start of the excerpt are present, seconds.
    pub pre_roll_s: f64,
}

impl Default for ExcerptConfig {
    fn default() -> Self {
        ExcerptConfig {
            start_s: 0.0,
            duration_s: 30.0,
            pre_roll_s: 5.0,
        }
    }
}

impl ExcerptConfig {
    pub fn validate(&self) -> Result<()> {
        let ok = |v: f64| v.is_finite() && v >= 0.0;
        if !ok(self.start_s) || !ok(self.duration_s) || !ok(self.pre_roll_s) {
            return Err(Error::Config(
                "excerpt: start_s, duration_s and pre_roll_s must be finite and not negative"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// How renders and recordings are brought together before scoring.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct AnalysisConfig {
    /// Sample rate both sounds are converted to, Hz.
    pub sample_rate: u32,
    /// Largest time offset between render and recording that is searched for
    /// and removed, seconds. Zero switches the time alignment off.
    pub search_window_s: f64,
    /// Whether the render is scaled to the RMS level of the recording.
    pub match_gain: bool,
    /// Number of pairs evaluated at the same time; zero uses every core.
    /// Use 1 for render times that are not disturbed by other renders.
    pub jobs: usize,
}

impl Default for AnalysisConfig {
    fn default() -> Self {
        let align = AlignConfig::default();
        AnalysisConfig {
            sample_rate: 44_100,
            search_window_s: align.search_window_s,
            match_gain: align.match_gain,
            jobs: 0,
        }
    }
}

impl AnalysisConfig {
    pub fn validate(&self) -> Result<()> {
        if !(8_000..=192_000).contains(&self.sample_rate) {
            return Err(Error::Config(format!(
                "analysis.sample_rate {} is outside 8000..=192000",
                self.sample_rate
            )));
        }
        self.align()
            .validate()
            .map_err(|e| Error::Config(format!("analysis: {e}")))
    }

    /// The alignment settings.
    pub fn align(&self) -> AlignConfig {
        AlignConfig {
            search_window_s: self.search_window_s,
            match_gain: self.match_gain,
        }
    }
}

/// Which baseline renderers run next to the synthesizer.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct BaselinesConfig {
    /// Include silence: the floor of every metric.
    pub silence: bool,
    /// Include the naive additive synthesizer.
    pub additive: bool,
    /// Settings of the additive synthesizer.
    pub additive_settings: AdditiveConfig,
}

impl Default for BaselinesConfig {
    fn default() -> Self {
        BaselinesConfig {
            silence: true,
            additive: true,
            additive_settings: AdditiveConfig::default(),
        }
    }
}

impl BaselinesConfig {
    pub fn validate(&self) -> Result<()> {
        self.additive_settings.validate()
    }
}

/// Where results go.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct OutputConfig {
    /// Directory for `report.json`, `report.md` and saved audio.
    pub dir: PathBuf,
    /// Save the excerpt of every recording and every aligned render as WAV
    /// under `audio/` in the output directory, for listening.
    pub save_audio: bool,
}

impl Default for OutputConfig {
    fn default() -> Self {
        OutputConfig {
            dir: PathBuf::from("eval-out"),
            save_audio: false,
        }
    }
}

impl OutputConfig {
    pub fn validate(&self) -> Result<()> {
        if self.dir.as_os_str().is_empty() {
            return Err(Error::Config("output.dir must not be empty".into()));
        }
        Ok(())
    }
}

/// The root of the evaluation settings.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(default, deny_unknown_fields)]
pub struct EvalConfig {
    /// Which pairs are evaluated.
    pub dataset: DatasetConfig,
    /// Which part of each piece is compared.
    pub excerpt: ExcerptConfig,
    /// Sample rate, alignment and parallelism.
    pub analysis: AnalysisConfig,
    /// Baseline renderers.
    pub baselines: BaselinesConfig,
    /// Settings of the metrics.
    pub metrics: MetricsConfig,
    /// Where results go.
    pub output: OutputConfig,
}

impl EvalConfig {
    /// Parse a TOML document and validate the result.
    pub fn from_toml_str(text: &str) -> Result<Self> {
        let config: EvalConfig = toml::from_str(text)?;
        config.validate()?;
        Ok(config)
    }

    /// Read and parse a TOML file.
    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| Error::file(path, e))?;
        Self::from_toml_str(&text).map_err(|e| Error::Config(format!("{}: {e}", path.display())))
    }

    /// Serialize to TOML, including every default value.
    pub fn to_toml_string(&self) -> Result<String> {
        toml::to_string_pretty(self).map_err(|e| Error::Config(e.to_string()))
    }

    /// Check every section.
    pub fn validate(&self) -> Result<()> {
        self.dataset.validate()?;
        self.excerpt.validate()?;
        self.analysis.validate()?;
        self.baselines.validate()?;
        self.metrics.validate()?;
        self.output.validate()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        EvalConfig::default().validate().unwrap();
    }

    #[test]
    fn defaults_round_trip_through_toml() {
        let config = EvalConfig::default();
        let text = config.to_toml_string().unwrap();
        assert_eq!(EvalConfig::from_toml_str(&text).unwrap(), config);
        // Every section is spelled out.
        for section in [
            "[dataset]",
            "[excerpt]",
            "[analysis]",
            "[baselines]",
            "[metrics.notes]",
            "[output]",
        ] {
            assert!(text.contains(section), "{section} is missing from\n{text}");
        }
    }

    #[test]
    fn partial_toml_keeps_other_defaults() {
        let config = EvalConfig::from_toml_str(
            r#"
            [dataset]
            root = "/data/pairs"
            layout = "pairs"
            splits = ["validation", "test"]
            contains = ["Chopin"]
            order = "shuffled"
            seed = 7
            max_items = 0

            [excerpt]
            start_s = 12.5
            duration_s = 0.0

            [analysis]
            sample_rate = 48000
            jobs = 1

            [baselines]
            silence = false
            [baselines.additive_settings]
            partials = 8

            [metrics.notes]
            guard_cents = 40.0

            [output]
            dir = "out"
            save_audio = true
            "#,
        )
        .unwrap();
        assert_eq!(config.dataset.root, PathBuf::from("/data/pairs"));
        assert_eq!(config.dataset.layout, Layout::Pairs);
        assert_eq!(config.dataset.order, Order::Shuffled);
        assert_eq!(config.dataset.splits.len(), 2);
        assert_eq!(config.excerpt.start_s, 12.5);
        assert_eq!(
            config.excerpt.pre_roll_s,
            ExcerptConfig::default().pre_roll_s
        );
        assert_eq!(config.analysis.sample_rate, 48_000);
        assert!(config.analysis.match_gain);
        assert!(!config.baselines.silence && config.baselines.additive);
        assert_eq!(config.baselines.additive_settings.partials, 8);
        assert_eq!(config.metrics.notes.guard_cents, 40.0);
        assert_eq!(config.metrics.spectrum, Default::default());
        assert!(config.output.save_audio);
    }

    #[test]
    fn unknown_keys_are_rejected() {
        assert!(EvalConfig::from_toml_str("[dataset]\nrooot = \"x\"\n").is_err());
        assert!(EvalConfig::from_toml_str("[nonsense]\nx = 1\n").is_err());
        assert!(EvalConfig::from_toml_str("[metrics.bands]\nmin_khz = 1.0\n").is_err());
        assert!(EvalConfig::from_toml_str("[dataset]\norder = \"sideways\"\n").is_err());
    }

    #[test]
    fn invalid_values_are_rejected() {
        assert!(EvalConfig::from_toml_str("[analysis]\nsample_rate = 10\n").is_err());
        assert!(EvalConfig::from_toml_str("[excerpt]\nstart_s = -1.0\n").is_err());
        assert!(EvalConfig::from_toml_str("[analysis]\nsearch_window_s = 100.0\n").is_err());
        assert!(EvalConfig::from_toml_str("[dataset]\nroot = \"\"\n").is_err());
        assert!(
            EvalConfig::from_toml_str("[baselines.additive_settings]\npartials = 0\n").is_err()
        );
        assert!(EvalConfig::from_toml_str("[metrics.pitch]\nmin_key = 120\n").is_err());
    }

    #[test]
    fn the_example_file_is_valid() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/eval.toml");
        let config = EvalConfig::from_toml_file(path).unwrap();
        assert_eq!(config.analysis.sample_rate, 44_100);
    }
}
