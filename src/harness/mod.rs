//! Evaluation harness: renders the MIDI of a dataset of MIDI and audio pairs
//! (MAESTRO or any directory of pairs) and scores the result against the
//! recordings.
//!
//! See DESIGN.md, "Evaluation".
//!
//! ```no_run
//! use sound_tracing::harness::{EvalConfig, Renderer, baseline_renderers, run};
//!
//! let config = EvalConfig::from_toml_file("eval.toml")?;
//! let baselines = baseline_renderers(&config.baselines);
//! let renderers: Vec<&dyn Renderer> = baselines.iter().map(|b| b.as_ref()).collect();
//! let (report, json, markdown) = run(&config, &renderers)?;
//! println!("{} pairs, see {}", report.items.len(), markdown.display());
//! # let _ = json;
//! # Ok::<(), sound_tracing::Error>(())
//! ```
//!
//! | Part | Module |
//! |---|---|
//! | Settings (`EvalConfig`) | [`config`] |
//! | Finding pairs on disk | [`dataset`] |
//! | Silence and the additive synthesizer | [`baseline`] |
//! | The loop: render, align, compare | [`run`](mod@run) |
//! | JSON and Markdown output | [`report`] |

pub mod baseline;
pub mod config;
pub mod dataset;
pub mod report;
pub mod run;

use crate::audio::Sound;
use crate::error::Result;
use crate::midi::MidiPerformance;

pub use baseline::{AdditiveConfig, AdditiveRenderer, SilenceRenderer};
pub use config::{
    AnalysisConfig, BaselinesConfig, DatasetConfig, EvalConfig, ExcerptConfig, Layout, Order,
    OutputConfig,
};
pub use dataset::{Dataset, DatasetSummary, Pair, discover};
pub use report::{EvalReport, ItemReport, RenderResult, RendererSummary, Stats};
pub use run::{evaluate, run};

/// Anything that can turn MIDI into sound: the synthesizer, or a baseline.
pub trait Renderer: Sync {
    /// Short name used in reports.
    fn name(&self) -> &str;
    /// Render a performance. Sample 0 of the result is MIDI time zero.
    fn render(&self, midi: &MidiPerformance) -> Result<Sound>;
}

/// A renderer under another name, to tell apart several instances of the
/// same kind (the synthesizer with different configurations, say).
pub struct Named<R> {
    name: String,
    inner: R,
}

impl<R: Renderer> Named<R> {
    /// Give `inner` the name `name` in reports.
    pub fn new(name: impl Into<String>, inner: R) -> Self {
        Named {
            name: name.into(),
            inner,
        }
    }

    /// The wrapped renderer.
    pub fn inner(&self) -> &R {
        &self.inner
    }
}

impl<R: Renderer> Renderer for Named<R> {
    fn name(&self) -> &str {
        &self.name
    }

    fn render(&self, midi: &MidiPerformance) -> Result<Sound> {
        self.inner.render(midi)
    }
}

/// The baseline renderers the settings ask for.
pub fn baseline_renderers(config: &BaselinesConfig) -> Vec<Box<dyn Renderer>> {
    let mut renderers: Vec<Box<dyn Renderer>> = Vec::new();
    if config.silence {
        renderers.push(Box::new(SilenceRenderer {
            sample_rate: config.additive_settings.sample_rate,
        }));
    }
    if config.additive {
        renderers.push(Box::new(AdditiveRenderer::new(
            config.additive_settings.clone(),
        )));
    }
    renderers
}
