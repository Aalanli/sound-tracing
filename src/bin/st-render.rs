//! Render a MIDI file to WAV.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use sound_tracing::{Config, MidiPerformance, Synthesizer, WavFormat};

/// Render a MIDI file with the physically modelled piano.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// MIDI file to render.
    midi: Option<PathBuf>,
    /// Output WAV file.
    #[arg(short, long, default_value = "out.wav")]
    output: PathBuf,
    /// Configuration file (TOML). Defaults are used for anything it omits.
    #[arg(short, long)]
    config: Option<PathBuf>,
    /// Start of the part to render, seconds into the MIDI file.
    #[arg(long, default_value_t = 0.0)]
    start: f64,
    /// Length of the part to render, seconds. The whole file when omitted.
    #[arg(long)]
    duration: Option<f64>,
    /// Sample format of the output: pcm16, pcm24 or float32.
    #[arg(long, default_value = "float32")]
    format: String,
    /// Print the complete default configuration as TOML and exit.
    #[arg(long)]
    print_default_config: bool,
}

fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    if args.print_default_config {
        print!("{}", Config::default().to_toml_string()?);
        return Ok(());
    }
    let midi_path = args.midi.ok_or("a MIDI file is required")?;
    let format = match args.format.as_str() {
        "pcm16" => WavFormat::Pcm16,
        "pcm24" => WavFormat::Pcm24,
        "float32" => WavFormat::Float32,
        other => return Err(format!("unknown format \"{other}\"").into()),
    };
    let config = match &args.config {
        Some(path) => Config::from_toml_file(path)?,
        None => Config::default(),
    };
    let mut midi = MidiPerformance::from_file(&midi_path)?;
    if args.start > 0.0 || args.duration.is_some() {
        let end = args.duration.map_or(f64::INFINITY, |d| args.start + d);
        midi = midi.crop(args.start, end);
    }
    eprintln!(
        "{}: {} notes, {:.1} s",
        midi_path.display(),
        midi.notes.len(),
        midi.duration()
    );
    let started = std::time::Instant::now();
    let synth = Synthesizer::new(config)?;
    eprintln!(
        "model and room ready in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let started = std::time::Instant::now();
    let sound = synth.render_midi(&midi)?;
    eprintln!(
        "rendered {:.1} s of sound in {:.1} s",
        sound.duration_s(),
        started.elapsed().as_secs_f64()
    );
    sound.to_wav_with(&args.output, format)?;
    eprintln!("wrote {}", args.output.display());
    Ok(())
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
