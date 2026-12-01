//! Evaluate the synthesizer and the baselines against recordings.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser;
use sound_tracing::harness::{
    EvalConfig, EvalReport, Named, Renderer, baseline_renderers, discover, run,
};
use sound_tracing::{Config, Synthesizer};

/// Render the MIDI of a dataset of MIDI and audio pairs (MAESTRO, or any
/// directory of same-named .mid and .wav files), compare the result with the
/// recordings and write report.json and report.md.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Evaluation settings (TOML). Defaults are used for anything it omits.
    #[arg(short, long, value_name = "FILE")]
    config: Option<PathBuf>,
    /// Synthesizer configuration (TOML). May be repeated: each file becomes
    /// a renderer named after it. Without any, the default configuration is
    /// evaluated.
    #[arg(short, long, value_name = "FILE", conflicts_with = "no_synth")]
    synth_config: Vec<PathBuf>,
    /// Leave out the synthesizer and evaluate only the baselines.
    #[arg(long)]
    no_synth: bool,
    /// Leave out the baselines (silence and the additive synthesizer).
    #[arg(long)]
    no_baselines: bool,
    /// Dataset directory; overrides dataset.root.
    #[arg(long, value_name = "DIR")]
    dataset_root: Option<PathBuf>,
    /// Evaluate at most this many pairs, 0 for all; overrides dataset.max_items.
    #[arg(long, value_name = "N")]
    max_items: Option<usize>,
    /// Start of the excerpt in seconds; overrides excerpt.start_s.
    #[arg(long, value_name = "SECONDS")]
    start: Option<f64>,
    /// Length of the excerpt in seconds, 0 for the whole recording;
    /// overrides excerpt.duration_s.
    #[arg(long, value_name = "SECONDS")]
    duration: Option<f64>,
    /// Directory for the reports; overrides output.dir.
    #[arg(short, long, value_name = "DIR")]
    output_dir: Option<PathBuf>,
    /// Also save the recording's excerpt and every aligned render as WAV.
    #[arg(long)]
    save_audio: bool,
    /// Pairs evaluated at once, 0 for all cores; overrides analysis.jobs.
    #[arg(short, long, value_name = "N")]
    jobs: Option<usize>,
    /// List the pairs that would be evaluated and exit.
    #[arg(long)]
    list: bool,
    /// Print the complete default settings as TOML and exit.
    #[arg(long)]
    print_default_config: bool,
}

type AnyError = Box<dyn std::error::Error>;

/// The settings file with the command-line overrides applied.
fn settings(args: &Args) -> Result<EvalConfig, AnyError> {
    let mut config = match &args.config {
        Some(path) => EvalConfig::from_toml_file(path)?,
        None => EvalConfig::default(),
    };
    if let Some(root) = &args.dataset_root {
        config.dataset.root = root.clone();
    }
    if let Some(max_items) = args.max_items {
        config.dataset.max_items = max_items;
    }
    if let Some(start) = args.start {
        config.excerpt.start_s = start;
    }
    if let Some(duration) = args.duration {
        config.excerpt.duration_s = duration;
    }
    if let Some(dir) = &args.output_dir {
        config.output.dir = dir.clone();
    }
    if args.save_audio {
        config.output.save_audio = true;
    }
    if let Some(jobs) = args.jobs {
        config.analysis.jobs = jobs;
    }
    config.validate()?;
    Ok(config)
}

/// A renderer name from a file name, made unique among `taken`.
fn renderer_name(path: &Path, taken: &[String]) -> String {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("synth");
    let mut name = stem.to_string();
    let mut suffix = 2;
    while taken.contains(&name) {
        name = format!("{stem}-{suffix}");
        suffix += 1;
    }
    name
}

/// One synthesizer per configuration file, or the default one.
fn synthesizers(
    paths: &[PathBuf],
    taken: &mut Vec<String>,
) -> Result<Vec<Named<Synthesizer>>, AnyError> {
    let mut jobs: Vec<(String, Config)> = Vec::new();
    if paths.is_empty() {
        jobs.push(("sound-tracing".into(), Config::default()));
    }
    for path in paths {
        let config = Config::from_toml_file(path)
            .map_err(|e| format!("synthesizer configuration {}: {e}", path.display()))?;
        jobs.push((renderer_name(path, taken), config));
        taken.push(jobs[jobs.len() - 1].0.clone());
    }
    let mut out = Vec::new();
    for (name, config) in jobs {
        let started = std::time::Instant::now();
        let synth = Synthesizer::new(config)
            .map_err(|e| format!("cannot build the synthesizer \"{name}\": {e}"))?;
        eprintln!(
            "{name}: model and room ready in {:.1} s",
            started.elapsed().as_secs_f64()
        );
        out.push(Named::new(name, synth));
    }
    Ok(out)
}

/// A few headline numbers per renderer on standard output.
fn print_summary(report: &EvalReport) {
    const HEADLINES: [(&str, &str); 7] = [
        ("spectrum.log_spectral_distance_db", "LSD dB"),
        ("spectrum.log_mel_distance_db", "log-mel dB"),
        ("spectrum.multi_resolution_stft", "MR-STFT"),
        ("bands.shape_error_db", "band shape dB"),
        ("pitch.chroma_similarity", "chroma"),
        ("notes.overall.partial_recall", "partial recall"),
        ("notes.overall.tuning_abs_error_cents", "tuning cents"),
    ];
    let width = report
        .renderers
        .iter()
        .map(|r| r.name.len())
        .max()
        .unwrap_or(0)
        .max("renderer".len());
    print!(
        "{:width$}  {:>5}  {:>6}  {:>9}",
        "renderer", "pairs", "failed", "real-time"
    );
    for (_, label) in HEADLINES {
        print!("  {label:>14}");
    }
    println!();
    for renderer in &report.renderers {
        let factor = renderer
            .real_time_factor
            .map_or_else(|| "n/a".into(), |f| format!("{f:.3}"));
        print!(
            "{:width$}  {:>5}  {:>6}  {:>9}",
            renderer.name, renderer.items, renderer.failures, factor
        );
        for (key, _) in HEADLINES {
            let text = renderer
                .aggregates
                .get(key)
                .map_or_else(|| "n/a".into(), |s| format!("{:.3}", s.mean));
            print!("  {text:>14}");
        }
        println!();
    }
}

fn run_cli(args: Args) -> Result<ExitCode, AnyError> {
    if args.print_default_config {
        print!("{}", EvalConfig::default().to_toml_string()?);
        return Ok(ExitCode::SUCCESS);
    }
    let config = settings(&args)?;

    if args.list {
        let dataset = discover(&config.dataset)?;
        for pair in &dataset.pairs {
            let length = pair
                .duration_s
                .map_or_else(|| "?".into(), |d| format!("{d:.1}"));
            println!("{}\t{length} s", pair.id);
        }
        let s = &dataset.summary;
        eprintln!(
            "{}: {} listed, {} matched the filters, {} without audio, {} without MIDI, {} selected",
            s.root.display(),
            s.listed,
            s.matched,
            s.missing_audio,
            s.missing_midi,
            s.selected
        );
        return Ok(ExitCode::SUCCESS);
    }

    let baselines = if args.no_baselines {
        Vec::new()
    } else {
        baseline_renderers(&config.baselines)
    };
    let mut names: Vec<String> = baselines.iter().map(|b| b.name().to_string()).collect();
    let synths = if args.no_synth {
        Vec::new()
    } else {
        synthesizers(&args.synth_config, &mut names)?
    };
    let mut renderers: Vec<&dyn Renderer> = baselines.iter().map(|b| b.as_ref()).collect();
    renderers.extend(synths.iter().map(|s| s as &dyn Renderer));
    if renderers.is_empty() {
        return Err(
            "nothing to evaluate: the synthesizer and every baseline are switched off".into(),
        );
    }

    let started = std::time::Instant::now();
    let (report, json, markdown) = run(&config, &renderers)?;
    let d = &report.dataset;
    eprintln!(
        "{}: {} listed, {} matched the filters, {} skipped for missing audio, {} evaluated in {:.1} s",
        d.root.display(),
        d.listed,
        d.matched,
        d.missing_audio,
        d.selected,
        started.elapsed().as_secs_f64()
    );
    for item in &report.items {
        if let Some(error) = &item.error {
            eprintln!("warning: {}: {error}", item.id);
        }
        for result in &item.results {
            if let Some(error) = &result.error {
                eprintln!("warning: {}, {}: {error}", item.id, result.renderer);
            }
        }
    }
    print_summary(&report);
    eprintln!("wrote {} and {}", json.display(), markdown.display());
    if report.renderers.iter().all(|r| r.items == 0) {
        return Err("no pair could be scored; see the warnings above".into());
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    match run_cli(Args::parse()) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
