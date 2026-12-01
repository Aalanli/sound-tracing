//! The evaluation loop: render, align, compare.

use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;

use super::Renderer;
use super::config::EvalConfig;
use super::dataset::{Pair, discover};
use super::report::{EvalReport, ItemReport, RenderResult};
use crate::audio::Sound;
use crate::error::{Error, Result};
use crate::metrics::align::align;
use crate::metrics::compare;
use crate::midi::{MidiPerformance, Note, PedalEvent};

/// Everything about a pair that does not depend on the renderer.
struct Excerpt {
    /// The recording's excerpt at the analysis rate.
    reference: Sound,
    /// What the renderers get: the excerpt preceded by the pre-roll.
    render_midi: MidiPerformance,
    /// Length of the pre-roll that has to be cut from each render, seconds.
    pre_roll_s: f64,
    /// The whole performance up to the end of the excerpt on the excerpt's
    /// time axis, so that the note analysis knows what was already sounding.
    score_midi: MidiPerformance,
    /// Notes that start inside the excerpt.
    notes: usize,
}

fn load_excerpt(pair: &Pair, config: &EvalConfig) -> Result<Excerpt> {
    let midi = MidiPerformance::from_file(&pair.midi)?;
    let start = config.excerpt.start_s;
    let wanted = if config.excerpt.duration_s > 0.0 {
        config.excerpt.duration_s
    } else {
        f64::INFINITY
    };
    // Recordings can be an hour long; only the excerpt is read.
    let recorded = Sound::from_wav_range(&pair.audio, start, wanted)
        .map_err(|e| Error::Audio(format!("{}: {e}", pair.audio.display())))?;
    if recorded.frames() == 0 || recorded.num_channels() == 0 {
        return Err(Error::Dataset(format!(
            "{}: the excerpt starts at or after the end of the recording",
            pair.audio.display()
        )));
    }
    let rate = config.analysis.sample_rate;
    let reference = if recorded.sample_rate == rate {
        recorded
    } else {
        recorded.resampled(rate)
    };
    let duration = reference.duration_s();
    let end = start + duration;
    let pre_roll_s = config.excerpt.pre_roll_s.min(start);
    let score_midi = MidiPerformance {
        notes: midi
            .notes
            .iter()
            .filter(|n| n.start < end)
            .map(|n| Note {
                start: n.start - start,
                end: n.end - start,
                ..*n
            })
            .collect(),
        pedals: midi
            .pedals
            .iter()
            .filter(|e| e.time < end)
            .map(|e| PedalEvent {
                time: e.time - start,
                ..*e
            })
            .collect(),
    };
    Ok(Excerpt {
        reference,
        render_midi: midi.crop(start - pre_roll_s, end),
        pre_roll_s,
        notes: midi
            .notes
            .iter()
            .filter(|n| n.start >= start && n.start < end)
            .count(),
        score_midi,
    })
}

/// A file name made of harmless characters.
fn slug(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn save_sound(directory: &Path, name: &str, sound: &Sound) -> Result<PathBuf> {
    std::fs::create_dir_all(directory).map_err(|e| Error::file(directory, e))?;
    let path = directory.join(format!("{}.wav", slug(name)));
    sound.to_wav(&path)?;
    Ok(path)
}

fn evaluate_renderer(
    renderer: &dyn Renderer,
    excerpt: &Excerpt,
    audio_dir: Option<&Path>,
    config: &EvalConfig,
) -> RenderResult {
    let mut result = RenderResult {
        renderer: renderer.name().to_string(),
        error: None,
        render_time_s: 0.0,
        rendered_s: 0.0,
        real_time_factor: None,
        offset_ms: 0.0,
        gain_db: 0.0,
        alignment_correlation: 0.0,
        metrics: None,
    };
    let started = Instant::now();
    let rendered = renderer.render(&excerpt.render_midi);
    result.render_time_s = started.elapsed().as_secs_f64();
    let scored = rendered.and_then(|sound| {
        result.rendered_s = sound.duration_s();
        if result.rendered_s > 0.0 {
            result.real_time_factor = Some(result.render_time_s / result.rendered_s);
        }
        // Cut the pre-roll and whatever lies beyond the excerpt (keeping
        // enough for the offset search) before the costly resampling.
        let keep = excerpt.reference.duration_s() + config.analysis.search_window_s + 0.1;
        let mut cut = sound.slice(excerpt.pre_roll_s, keep);
        if cut.sample_rate != excerpt.reference.sample_rate {
            cut = cut.resampled(excerpt.reference.sample_rate);
        }
        let (aligned, alignment) = align(&excerpt.reference, &cut, &config.analysis.align())?;
        result.offset_ms = 1000.0 * alignment.offset_s;
        result.gain_db = alignment.gain_db();
        result.alignment_correlation = alignment.correlation;
        if let Some(directory) = audio_dir {
            save_sound(directory, renderer.name(), &aligned)?;
        }
        compare(
            &excerpt.reference,
            &aligned,
            Some(&excerpt.score_midi),
            &config.metrics,
        )
    });
    match scored {
        Ok(metrics) => result.metrics = Some(metrics),
        Err(error) => result.error = Some(error.to_string()),
    }
    result
}

fn evaluate_pair(pair: &Pair, renderers: &[&dyn Renderer], config: &EvalConfig) -> ItemReport {
    let mut item = ItemReport {
        id: pair.id.clone(),
        midi: pair.midi.clone(),
        audio: pair.audio.clone(),
        composer: pair.composer.clone(),
        title: pair.title.clone(),
        split: pair.split.clone(),
        excerpt_start_s: config.excerpt.start_s,
        excerpt_duration_s: 0.0,
        notes: 0,
        error: None,
        results: Vec::new(),
    };
    let audio_dir = config
        .output
        .save_audio
        .then(|| config.output.dir.join("audio").join(slug(&pair.id)));
    let excerpt = load_excerpt(pair, config).and_then(|excerpt| {
        if let Some(directory) = &audio_dir {
            save_sound(directory, "reference", &excerpt.reference)?;
        }
        Ok(excerpt)
    });
    match excerpt {
        Ok(excerpt) => {
            item.excerpt_duration_s = excerpt.reference.duration_s();
            item.notes = excerpt.notes;
            item.results = renderers
                .iter()
                .map(|renderer| {
                    evaluate_renderer(*renderer, &excerpt, audio_dir.as_deref(), config)
                })
                .collect();
        }
        Err(error) => item.error = Some(error.to_string()),
    }
    item
}

/// Evaluate every renderer on the selected pairs of the dataset.
///
/// For each pair the MIDI is cropped to the excerpt (with a pre-roll when
/// the excerpt starts inside the piece), rendered by each renderer, brought
/// to the analysis rate, aligned in time and level to the recording's
/// excerpt and scored with [`compare`]. A failure of one renderer on one
/// pair is recorded in the report and does not stop the run.
///
/// Pairs are evaluated in parallel (`analysis.jobs`); the renderers of a
/// pair run one after the other. With `output.save_audio` the excerpts are
/// written under `output.dir`; the report itself is returned, not written
/// (see [`run`] and [`EvalReport::write`]).
pub fn evaluate(config: &EvalConfig, renderers: &[&dyn Renderer]) -> Result<EvalReport> {
    config.validate()?;
    if renderers.is_empty() {
        return Err(Error::Config("there is no renderer to evaluate".into()));
    }
    let names: Vec<String> = renderers.iter().map(|r| r.name().to_string()).collect();
    for (index, name) in names.iter().enumerate() {
        if names[..index].contains(name) {
            return Err(Error::Config(format!(
                "two renderers are called \"{name}\""
            )));
        }
    }
    let dataset = discover(&config.dataset)?;
    if dataset.pairs.is_empty() {
        let s = &dataset.summary;
        return Err(Error::Dataset(format!(
            "nothing to evaluate in {}: {} listed, {} matched the filters, {} without audio, {} without MIDI",
            s.root.display(),
            s.listed,
            s.matched,
            s.missing_audio,
            s.missing_midi
        )));
    }
    // At most `jobs` pairs at a time. The work inside a pair (a renderer's
    // own threads, the analysis) keeps the whole thread pool either way, so
    // with one job the render times are those of an undisturbed render.
    let at_once = match config.analysis.jobs {
        0 => dataset.pairs.len(),
        jobs => jobs,
    };
    let mut items = Vec::with_capacity(dataset.pairs.len());
    for group in dataset.pairs.chunks(at_once.max(1)) {
        let reports: Vec<ItemReport> = group
            .par_iter()
            .map(|pair| evaluate_pair(pair, renderers, config))
            .collect();
        items.extend(reports);
    }
    Ok(EvalReport::new(
        config.clone(),
        dataset.summary,
        &names,
        items,
    ))
}

/// [`evaluate`], then write `report.json` and `report.md` into
/// `output.dir`. Returns the report and the two paths.
pub fn run(
    config: &EvalConfig,
    renderers: &[&dyn Renderer],
) -> Result<(EvalReport, PathBuf, PathBuf)> {
    let report = evaluate(config, renderers)?;
    let (json, markdown) = report.write(&config.output.dir)?;
    Ok((report, json, markdown))
}
