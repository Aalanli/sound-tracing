//! The result of an evaluation run, as JSON and as a Markdown summary.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::config::EvalConfig;
use super::dataset::DatasetSummary;
use crate::error::{Error, Result};
use crate::metrics::MetricsReport;
use crate::metrics::catalog::{Better, GROUPS, MetricInfo, REGISTER_METRICS, scalars};
use crate::metrics::stats::{mean, median};

/// One renderer on one pair.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct RenderResult {
    /// Name of the renderer.
    pub renderer: String,
    /// What went wrong, if the render or the comparison failed.
    pub error: Option<String>,
    /// Wall-clock time of the render, seconds.
    pub render_time_s: f64,
    /// Length of the sound the renderer returned, seconds.
    pub rendered_s: f64,
    /// Render time divided by the length of the rendered sound; below 1 is faster than real time.
    pub real_time_factor: Option<f64>,
    /// Time by which the render lagged the recording and was advanced, ms (negative: it was early).
    pub offset_ms: f64,
    /// Gain applied to the render to match the recording's RMS level, dB.
    pub gain_db: f64,
    /// Peak correlation of the onset envelopes at the chosen offset, 0 to 1; low values mean the offset is not trustworthy.
    pub alignment_correlation: f64,
    /// The metrics; absent when there was an error.
    pub metrics: Option<MetricsReport>,
}

/// One pair with the results of every renderer.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ItemReport {
    /// Name of the pair: the MIDI path relative to the dataset root.
    pub id: String,
    /// The MIDI file.
    pub midi: PathBuf,
    /// The recording.
    pub audio: PathBuf,
    /// Composer, when the dataset gives one.
    pub composer: Option<String>,
    /// Title, when the dataset gives one.
    pub title: Option<String>,
    /// Dataset split, when the dataset has splits.
    pub split: Option<String>,
    /// Start of the excerpt, seconds into the piece.
    pub excerpt_start_s: f64,
    /// Length of the excerpt that was compared, seconds.
    pub excerpt_duration_s: f64,
    /// Number of notes that start inside the excerpt.
    pub notes: usize,
    /// What went wrong before any renderer ran (unreadable files and the like).
    pub error: Option<String>,
    /// One result per renderer, in the order of the renderers.
    pub results: Vec<RenderResult>,
}

/// Summary of a value over the pairs.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Stats {
    /// Arithmetic mean.
    pub mean: f64,
    /// Median.
    pub median: f64,
    /// Smallest value.
    pub min: f64,
    /// Largest value.
    pub max: f64,
    /// Number of pairs that have the value.
    pub count: usize,
}

impl Stats {
    fn of(values: &[f64]) -> Option<Stats> {
        Some(Stats {
            mean: mean(values)?,
            median: median(values)?,
            min: values.iter().copied().fold(f64::INFINITY, f64::min),
            max: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            count: values.len(),
        })
    }
}

/// One renderer over all pairs.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct RendererSummary {
    /// Name of the renderer.
    pub name: String,
    /// Pairs it was scored on.
    pub items: usize,
    /// Pairs on which the render or the comparison failed.
    pub failures: usize,
    /// Total wall-clock render time, seconds.
    pub render_time_s: f64,
    /// Total length of the rendered sound, seconds.
    pub rendered_s: f64,
    /// Total render time over total rendered length; below 1 is faster than real time.
    pub real_time_factor: Option<f64>,
    /// Mean, median and range over the pairs of every number in the
    /// metrics reports (keys as in [`scalars`]), plus `alignment.offset_ms`,
    /// `alignment.gain_db`, `alignment.correlation`, `timing.render_time_s`
    /// and `timing.real_time_factor`.
    pub aggregates: BTreeMap<String, Stats>,
}

/// Everything an evaluation run produced.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct EvalReport {
    /// The settings of the run.
    pub config: EvalConfig,
    /// What the dataset held and what was selected.
    pub dataset: DatasetSummary,
    /// Per renderer: timing and aggregates over the pairs.
    pub renderers: Vec<RendererSummary>,
    /// Per pair: every renderer's metrics, alignment offset and gain.
    pub items: Vec<ItemReport>,
}

impl EvalReport {
    /// Assemble a report and compute the aggregates.
    pub fn new(
        config: EvalConfig,
        dataset: DatasetSummary,
        renderer_names: &[String],
        items: Vec<ItemReport>,
    ) -> Self {
        let renderers = renderer_names
            .iter()
            .map(|name| summarize(name, &items))
            .collect();
        EvalReport {
            config,
            dataset,
            renderers,
            items,
        }
    }

    /// The report as pretty-printed JSON.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| Error::Dataset(format!("cannot encode the report: {e}")))
    }

    /// Read a report back from JSON.
    pub fn from_json(text: &str) -> Result<Self> {
        serde_json::from_str(text)
            .map_err(|e| Error::Dataset(format!("cannot decode the report: {e}")))
    }

    /// Write `report.json` and `report.md` into `dir` (created if needed)
    /// and return their paths.
    pub fn write(&self, dir: impl AsRef<Path>) -> Result<(PathBuf, PathBuf)> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir).map_err(|e| Error::file(dir, e))?;
        let json_path = dir.join("report.json");
        let markdown_path = dir.join("report.md");
        std::fs::write(&json_path, self.to_json()?).map_err(|e| Error::file(&json_path, e))?;
        std::fs::write(&markdown_path, self.to_markdown())
            .map_err(|e| Error::file(&markdown_path, e))?;
        Ok((json_path, markdown_path))
    }
}

fn summarize(name: &str, items: &[ItemReport]) -> RendererSummary {
    let mut values: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let (mut scored, mut failures) = (0, 0);
    let (mut render_time_s, mut rendered_s) = (0.0, 0.0);
    for result in items
        .iter()
        .flat_map(|item| &item.results)
        .filter(|result| result.renderer == name)
    {
        render_time_s += result.render_time_s;
        rendered_s += result.rendered_s;
        let Some(metrics) = &result.metrics else {
            failures += 1;
            continue;
        };
        scored += 1;
        let mut push = |key: &str, value: f64| {
            if value.is_finite() {
                values.entry(key.to_string()).or_default().push(value);
            }
        };
        for (key, value) in scalars(metrics) {
            push(&key, value);
        }
        push("alignment.offset_ms", result.offset_ms);
        push("alignment.gain_db", result.gain_db);
        push("alignment.correlation", result.alignment_correlation);
        push("timing.render_time_s", result.render_time_s);
        if let Some(factor) = result.real_time_factor {
            push("timing.real_time_factor", factor);
        }
    }
    RendererSummary {
        name: name.to_string(),
        items: scored,
        failures,
        render_time_s,
        rendered_s,
        real_time_factor: (rendered_s > 0.0).then(|| render_time_s / rendered_s),
        aggregates: values
            .into_iter()
            .filter_map(|(key, values)| Stats::of(&values).map(|stats| (key, stats)))
            .collect(),
    }
}

/// A number with about three significant digits.
fn number(value: f64) -> String {
    let magnitude = value.abs();
    if magnitude == 0.0 {
        "0".into()
    } else if magnitude >= 1000.0 {
        format!("{value:.0}")
    } else if magnitude >= 100.0 {
        format!("{value:.1}")
    } else if magnitude >= 1.0 {
        format!("{value:.2}")
    } else if magnitude >= 0.01 {
        format!("{value:.3}")
    } else {
        format!("{value:.2e}")
    }
}

/// Text safe to put in a table cell.
fn cell_text(text: &str) -> String {
    text.replace('|', "/").replace('\n', " ")
}

/// Index of the best of `values` under `better`, when at least two are
/// present and the metric is a score.
fn best(values: &[Option<f64>], better: Better) -> Option<usize> {
    let scored: Vec<(usize, f64)> = values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| Some((i, better.badness((*v)?)?)))
        .collect();
    if scored.len() < 2 {
        return None;
    }
    scored
        .iter()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|&(i, _)| i)
}

/// Builds the aggregate key of a table row from the row's label.
type RowKey<'a> = &'a dyn Fn(&str) -> String;

impl EvalReport {
    fn stat(&self, renderer: usize, key: &str) -> Option<Stats> {
        self.renderers[renderer].aggregates.get(key).copied()
    }

    /// A table with one row per metric and one column per renderer; cells
    /// show the mean and, in parentheses, the median over the pairs.
    fn metric_table(&self, out: &mut String, metrics: &[MetricInfo]) {
        let rows: Vec<&MetricInfo> = metrics
            .iter()
            .filter(|info| (0..self.renderers.len()).any(|r| self.stat(r, info.key).is_some()))
            .collect();
        if rows.is_empty() {
            return;
        }
        let _ = write!(out, "| Metric | Unit | Better |");
        for renderer in &self.renderers {
            let _ = write!(out, " {} |", cell_text(&renderer.name));
        }
        let _ = write!(out, "\n|---|---|---|");
        for _ in &self.renderers {
            let _ = write!(out, "---:|");
        }
        let _ = writeln!(out);
        for info in rows {
            let stats: Vec<Option<Stats>> = (0..self.renderers.len())
                .map(|r| self.stat(r, info.key))
                .collect();
            let means: Vec<Option<f64>> = stats.iter().map(|s| s.map(|s| s.mean)).collect();
            let winner = best(&means, info.better);
            let _ = write!(
                out,
                "| {} | {} | {} |",
                info.label,
                info.unit,
                info.better.describe()
            );
            for (index, stat) in stats.iter().enumerate() {
                let text = match stat {
                    Some(s) => format!("{} ({})", number(s.mean), number(s.median)),
                    None => "n/a".into(),
                };
                if winner == Some(index) {
                    let _ = write!(out, " **{text}** |");
                } else {
                    let _ = write!(out, " {text} |");
                }
            }
            let _ = writeln!(out);
        }
        let _ = writeln!(out);
    }

    /// A table with one row per band or register and one column per
    /// renderer, with an optional leading column for the recording's own
    /// value. Cells show the mean over the pairs.
    fn row_table(
        &self,
        out: &mut String,
        first_column: &str,
        rows: &[String],
        reference: Option<(&str, RowKey)>,
        key: RowKey,
        better: Better,
    ) {
        let _ = write!(out, "| {first_column} |");
        if let Some((title, _)) = reference {
            let _ = write!(out, " {title} |");
        }
        for renderer in &self.renderers {
            let _ = write!(out, " {} |", cell_text(&renderer.name));
        }
        let _ = write!(out, "\n|---|");
        let columns = self.renderers.len() + usize::from(reference.is_some());
        for _ in 0..columns {
            let _ = write!(out, "---:|");
        }
        let _ = writeln!(out);
        for row in rows {
            let _ = write!(out, "| {row} |");
            if let Some((_, reference_key)) = reference {
                // The recording's own value is the same whichever renderer
                // it was compared with; take the first that has it.
                let value = (0..self.renderers.len())
                    .find_map(|r| self.stat(r, &reference_key(row)))
                    .map_or_else(|| "n/a".into(), |s| number(s.mean));
                let _ = write!(out, " {value} |");
            }
            let means: Vec<Option<f64>> = (0..self.renderers.len())
                .map(|r| self.stat(r, &key(row)).map(|s| s.mean))
                .collect();
            let winner = best(&means, better);
            for (index, value) in means.iter().enumerate() {
                let text = value.map_or_else(|| "n/a".into(), number);
                if winner == Some(index) {
                    let _ = write!(out, " **{text}** |");
                } else {
                    let _ = write!(out, " {text} |");
                }
            }
            let _ = writeln!(out);
        }
        let _ = writeln!(out);
    }

    /// How many notes and partials each register offered and how many
    /// could be used, as means over the pairs.
    fn register_counts(&self, out: &mut String, registers: &[String]) {
        let _ = writeln!(
            out,
            "### Notes and partials per register (counts, mean over the pairs)\n"
        );
        let _ = write!(
            out,
            "| Register | Notes | Partials in range | Free of interference | Recording: usable notes | Recording: usable partials |"
        );
        for renderer in &self.renderers {
            let _ = write!(
                out,
                " {}: partials usable in both |",
                cell_text(&renderer.name)
            );
        }
        let _ = write!(out, "\n|---|---:|---:|---:|---:|---:|");
        for _ in &self.renderers {
            let _ = write!(out, "---:|");
        }
        let _ = writeln!(out);
        for register in registers {
            // Counts that describe the MIDI and the recording do not depend
            // on the renderer; take them from the first that has them.
            let shared = |field: &str| {
                (0..self.renderers.len())
                    .find_map(|r| self.stat(r, &format!("notes.registers.{register}.{field}")))
                    .map_or_else(|| "n/a".into(), |s| number(s.mean))
            };
            let _ = write!(
                out,
                "| {register} | {} | {} | {} | {} | {} |",
                shared("notes"),
                shared("partials"),
                shared("clean_partials"),
                shared("reference_usable_notes"),
                shared("reference_usable_partials"),
            );
            for index in 0..self.renderers.len() {
                let key = format!("notes.registers.{register}.paired_partials");
                let text = self
                    .stat(index, &key)
                    .map_or_else(|| "n/a".into(), |s| number(s.mean));
                let _ = write!(out, " {text} |");
            }
            let _ = writeln!(out);
        }
        let _ = writeln!(out);
    }

    /// Labels of the bands and registers, from the first pair that has them.
    fn row_labels(&self) -> (Vec<String>, Vec<String>) {
        let reports = || {
            self.items
                .iter()
                .flat_map(|item| &item.results)
                .filter_map(|result| result.metrics.as_ref())
        };
        let bands = reports()
            .map(|m| {
                m.bands
                    .bands
                    .iter()
                    .map(|b| b.label.clone())
                    .collect::<Vec<_>>()
            })
            .find(|labels| !labels.is_empty())
            .unwrap_or_default();
        let registers = reports()
            .filter_map(|m| m.notes.as_ref())
            .map(|n| {
                n.registers
                    .iter()
                    .map(|r| r.label.clone())
                    .collect::<Vec<_>>()
            })
            .next()
            .unwrap_or_default();
        (bands, registers)
    }

    /// A readable summary: one table per metric group comparing the
    /// renderers, per-band and per-register tables, and a list of the pairs.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let dataset = &self.dataset;
        let excerpt = &self.config.excerpt;
        let analysis = &self.config.analysis;
        let _ = writeln!(out, "# Evaluation report\n");
        let _ = writeln!(
            out,
            "- Dataset: `{}` ({} layout): {} listed, {} matched the filters, {} skipped for missing audio, {} skipped for missing MIDI, {} evaluated.",
            dataset.root.display(),
            match dataset.layout {
                super::config::Layout::Maestro => "MAESTRO",
                _ => "pairs",
            },
            dataset.listed,
            dataset.matched,
            dataset.missing_audio,
            dataset.missing_midi,
            dataset.selected
        );
        let length = if excerpt.duration_s > 0.0 {
            format!("{} s", number(excerpt.duration_s))
        } else {
            "to the end".into()
        };
        let _ = writeln!(
            out,
            "- Excerpt: from {} s, {length}; compared at {} Hz; time offset searched within ±{} s; gain {}.",
            number(excerpt.start_s),
            analysis.sample_rate,
            number(analysis.search_window_s),
            if analysis.match_gain {
                "matched"
            } else {
                "left as rendered"
            }
        );
        let _ = writeln!(
            out,
            "- Tables compare the renderers against the recordings. Cells show the mean over the pairs with the median in parentheses (the per-band and per-register tables show the mean only); **bold** marks the best renderer of a row; n/a means nothing could be measured.\n"
        );

        let _ = writeln!(out, "## Renderers\n");
        let _ = writeln!(
            out,
            "| Renderer | Pairs scored | Failures | Render time (s) | Rendered sound (s) | Real-time factor | Offset (ms) | Gain (dB) |"
        );
        let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|---:|");
        for (index, renderer) in self.renderers.iter().enumerate() {
            let pair = |key: &str| {
                self.stat(index, key).map_or_else(
                    || "n/a".into(),
                    |s| format!("{} ({})", number(s.mean), number(s.median)),
                )
            };
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} | {} | {} | {} |",
                cell_text(&renderer.name),
                renderer.items,
                renderer.failures,
                number(renderer.render_time_s),
                number(renderer.rendered_s),
                renderer
                    .real_time_factor
                    .map_or_else(|| "n/a".into(), number),
                pair("alignment.offset_ms"),
                pair("alignment.gain_db"),
            );
        }
        let _ = writeln!(
            out,
            "\nThe real-time factor is render time over rendered length (below 1 is faster than real time). Offset is the lag of the render behind the recording that was removed; gain is what brought the render to the recording's level.\n"
        );

        let (bands, registers) = self.row_labels();
        for group in GROUPS {
            let present = group
                .metrics
                .iter()
                .any(|info| (0..self.renderers.len()).any(|r| self.stat(r, info.key).is_some()));
            if !present {
                continue;
            }
            let _ = writeln!(out, "## {}\n\n{}\n", group.title, group.about);
            self.metric_table(&mut out, group.metrics);
            if group.title == "Bands" && !bands.is_empty() {
                let _ = writeln!(
                    out,
                    "### Level difference per third-octave band (dB, render minus recording; near 0 is better)\n"
                );
                self.row_table(
                    &mut out,
                    "Band (Hz)",
                    &bands,
                    Some(("Recording level (dB)", &|band: &str| {
                        format!("bands.bands.{band}.reference_level_db")
                    })),
                    &|band| format!("bands.bands.{band}.level_diff_db"),
                    Better::Zero,
                );
                let _ = writeln!(
                    out,
                    "### Envelope error over time per third-octave band (dB; lower is better)\n"
                );
                self.row_table(
                    &mut out,
                    "Band (Hz)",
                    &bands,
                    None,
                    &|band| format!("bands.bands.{band}.envelope_error_db"),
                    Better::Lower,
                );
            }
            if group.title == "Notes" && !registers.is_empty() {
                self.register_counts(&mut out, &registers);
                for metric in REGISTER_METRICS {
                    let _ = writeln!(
                        out,
                        "### {} ({}; {} is better)\n",
                        metric.title,
                        metric.unit,
                        metric.better.describe()
                    );
                    let reference_key = |register: &str| {
                        format!(
                            "notes.registers.{register}.{}",
                            metric.reference_field.unwrap_or("")
                        )
                    };
                    let title = match metric.reference_field {
                        Some(field) if field.ends_with("_notes") => "Usable in the recording",
                        Some(field) if field.ends_with("_partials") => {
                            "Usable partials in the recording"
                        }
                        _ => "Recording",
                    };
                    self.row_table(
                        &mut out,
                        "Register",
                        &registers,
                        metric
                            .reference_field
                            .map(|_| (title, &reference_key as RowKey)),
                        &|register| format!("notes.registers.{register}.{}", metric.field),
                        metric.better,
                    );
                }
            }
        }

        let _ = writeln!(out, "## Pairs\n");
        let _ = write!(out, "| Pair | Excerpt (s) | Notes |");
        for renderer in &self.renderers {
            let _ = write!(
                out,
                " {}: offset ms / gain dB / log-spectral distance dB |",
                cell_text(&renderer.name)
            );
        }
        let _ = write!(out, "\n|---|---:|---:|");
        for _ in &self.renderers {
            let _ = write!(out, "---:|");
        }
        let _ = writeln!(out);
        for item in &self.items {
            let name = match (&item.composer, &item.title) {
                (Some(composer), Some(title)) => format!("{composer}: {title} (`{}`)", item.id),
                _ => format!("`{}`", item.id),
            };
            let _ = write!(
                out,
                "| {} | {} | {} |",
                cell_text(&name),
                number(item.excerpt_duration_s),
                item.notes
            );
            for renderer in &self.renderers {
                let text = match item.results.iter().find(|r| r.renderer == renderer.name) {
                    Some(result) => match &result.metrics {
                        Some(metrics) => format!(
                            "{} / {} / {}",
                            number(result.offset_ms),
                            number(result.gain_db),
                            number(metrics.spectrum.log_spectral_distance_db)
                        ),
                        None => "failed".into(),
                    },
                    None => "n/a".into(),
                };
                let _ = write!(out, " {text} |");
            }
            let _ = writeln!(out);
        }
        let _ = writeln!(out);

        let mut errors = Vec::new();
        for item in &self.items {
            if let Some(error) = &item.error {
                errors.push(format!("- `{}`: {error}", item.id));
            }
            for result in &item.results {
                if let Some(error) = &result.error {
                    errors.push(format!("- `{}`, {}: {error}", item.id, result.renderer));
                }
            }
        }
        if !errors.is_empty() {
            let _ = writeln!(out, "## Errors\n\n{}\n", errors.join("\n"));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_keep_about_three_digits() {
        assert_eq!(number(0.0), "0");
        assert_eq!(number(12345.6), "12346");
        assert_eq!(number(-123.456), "-123.5");
        assert_eq!(number(7.12345), "7.12");
        assert_eq!(number(0.012345), "0.012");
        assert_eq!(number(0.00012345), "1.23e-4");
    }

    #[test]
    fn the_best_value_depends_on_the_direction() {
        let values = [Some(0.5), Some(-0.2), None, Some(2.0)];
        assert_eq!(best(&values, Better::Lower), Some(1));
        assert_eq!(best(&values, Better::Higher), Some(3));
        assert_eq!(best(&values, Better::Zero), Some(1));
        assert_eq!(
            best(&[Some(0.5), Some(1.5), Some(1.1)], Better::One),
            Some(2)
        );
        assert_eq!(best(&values, Better::Info), None);
        assert_eq!(best(&[Some(1.0), None], Better::Lower), None);
    }

    #[test]
    fn statistics_of_a_few_values() {
        let stats = Stats::of(&[1.0, 5.0, 3.0, 11.0]).unwrap();
        assert_eq!(
            (stats.mean, stats.median, stats.min, stats.max, stats.count),
            (5.0, 4.0, 1.0, 11.0, 4)
        );
        assert!(Stats::of(&[]).is_none());
    }
}
