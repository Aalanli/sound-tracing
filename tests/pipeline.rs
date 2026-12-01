//! End-to-end tests of the whole pipeline: forces or MIDI in, sound out.
//!
//! They check audible, physical behaviour (pitch, dynamics, damping, pedal,
//! sympathetic resonance), not sample values. They use a reduced configuration
//! so that they stay fast; run them with `cargo test --release`.

use rustfft::{FftPlanner, num_complex::Complex};
use sound_tracing::config::{Normalize, RoomMode};
use sound_tracing::midi::{Note, PedalEvent};
use sound_tracing::{
    Channel, Config, MidiPerformance, Pedal, Performance, PressWindow, Sound, Synthesizer,
    midi_to_sound,
};

/// A cheap configuration: fewer partials and board modes, one polarization,
/// no oversampling, direct sound plus a few reflections, physical levels.
fn fast_config() -> Config {
    let mut config = Config::default();
    config.render.normalize = Normalize::None;
    config.render.tail_s = 2.0;
    config.piano.strings.max_frequency_hz = 6_000.0;
    config.piano.strings.horizontal_polarization = false;
    config.piano.soundboard.max_frequency_hz = 6_000.0;
    config.piano.soundboard.max_modes = 300;
    config.solver.oversampling = 1;
    config.room.mode = RoomMode::ImageSource;
    config.room.image_source_order = 2;
    config
}

fn note(key: u8, velocity: u8, start: f64, end: f64) -> Note {
    Note {
        key,
        velocity,
        start,
        end,
    }
}

fn midi(notes: Vec<Note>) -> MidiPerformance {
    MidiPerformance {
        notes,
        pedals: Vec::new(),
    }
}

/// Magnitude spectrum of a stretch of a mono signal, Hann windowed.
/// Returns `(bin width in Hz, magnitudes)`.
fn spectrum(samples: &[f32], sample_rate: u32) -> (f64, Vec<f64>) {
    let n = samples.len().next_power_of_two();
    let mut buffer: Vec<Complex<f64>> = samples
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let w =
                0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / samples.len() as f64).cos();
            Complex::new(x as f64 * w, 0.0)
        })
        .collect();
    buffer.resize(n, Complex::new(0.0, 0.0));
    FftPlanner::new().plan_fft_forward(n).process(&mut buffer);
    let magnitudes = buffer[..n / 2].iter().map(|c| c.norm()).collect();
    (sample_rate as f64 / n as f64, magnitudes)
}

/// Frequency of the strongest spectral peak between `lo` and `hi` Hz.
fn peak_frequency(samples: &[f32], sample_rate: u32, lo: f64, hi: f64) -> f64 {
    let (df, mags) = spectrum(samples, sample_rate);
    let (a, b) = ((lo / df) as usize, (hi / df) as usize);
    let i = (a..b).max_by(|&i, &j| mags[i].total_cmp(&mags[j])).unwrap();
    // Parabolic interpolation on the log magnitudes around the peak.
    let (l, c, r) = (mags[i - 1].ln(), mags[i].ln(), mags[i + 1].ln());
    (i as f64 + 0.5 * (l - r) / (l - 2.0 * c + r)) * df
}

/// Level in dB of the strongest component within `width` Hz of `frequency`.
fn level_near(samples: &[f32], sample_rate: u32, frequency: f64, width: f64) -> f64 {
    let (df, mags) = spectrum(samples, sample_rate);
    let (a, b) = (
        ((frequency - width) / df) as usize,
        ((frequency + width) / df) as usize,
    );
    let peak = mags[a..=b].iter().copied().fold(0.0, f64::max);
    20.0 * (peak / samples.len() as f64).max(1e-30).log10()
}

/// Share of the power that lies above `frequency`, in dB.
fn share_above(samples: &[f32], sample_rate: u32, frequency: f64) -> f64 {
    let (df, mags) = spectrum(samples, sample_rate);
    let total: f64 = mags.iter().map(|m| m * m).sum();
    let above: f64 = mags[(frequency / df) as usize..]
        .iter()
        .map(|m| m * m)
        .sum();
    10.0 * (above / total).max(1e-30).log10()
}

fn rms_db(samples: &[f32]) -> f64 {
    let power: f64 =
        samples.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / samples.len().max(1) as f64;
    10.0 * power.max(1e-30).log10()
}

/// Mono samples between two times.
fn section(sound: &Sound, from_s: f64, to_s: f64) -> Vec<f32> {
    sound.slice(from_s, to_s - from_s).to_mono()
}

#[test]
fn a_note_sounds_at_its_pitch_and_starts_on_time() {
    let synth = Synthesizer::new(fast_config()).unwrap();
    let sound = synth
        .render_midi(&midi(vec![note(69, 80, 1.0, 2.0)]))
        .unwrap();
    assert_eq!(sound.sample_rate, 48_000);
    assert_eq!(sound.num_channels(), 2);
    assert!(sound.channels.iter().flatten().all(|x| x.is_finite()));

    // A4 is tuned to 440 Hz; the strings of the note are mistuned by under a cent.
    let f = peak_frequency(&section(&sound, 1.1, 1.9), sound.sample_rate, 300.0, 600.0);
    assert!((f - 440.0).abs() < 1.5, "fundamental at {f} Hz");

    // Nothing before the strike; sound within 30 ms after it (travel to the
    // microphones takes about 6 ms).
    let before = rms_db(&section(&sound, 0.0, 0.95));
    let after = rms_db(&section(&sound, 1.0, 1.03));
    assert!(
        after > before + 30.0,
        "level before the strike {before} dB, just after {after} dB"
    );
}

#[test]
fn louder_playing_is_louder_and_brighter() {
    let synth = Synthesizer::new(fast_config()).unwrap();
    let soft = synth
        .render_midi(&midi(vec![note(60, 35, 0.2, 1.2)]))
        .unwrap();
    let loud = synth
        .render_midi(&midi(vec![note(60, 115, 0.2, 1.2)]))
        .unwrap();
    let (soft, loud) = (section(&soft, 0.2, 0.7), section(&loud, 0.2, 0.7));
    assert!(
        rms_db(&loud) > rms_db(&soft) + 10.0,
        "levels: soft {} dB, loud {} dB",
        rms_db(&soft),
        rms_db(&loud)
    );
    // A harder blow compresses the felt further, where it is stiffer, so the
    // contact is shorter and the upper partials gain more than the lower ones.
    let (high_soft, high_loud) = (
        share_above(&soft, 48_000, 1_500.0),
        share_above(&loud, 48_000, 1_500.0),
    );
    println!(
        "velocity 35 against 115: level {:.1} and {:.1} dB, share above 1.5 kHz {high_soft:.1} and {high_loud:.1} dB",
        rms_db(&soft),
        rms_db(&loud)
    );
    assert!(
        high_loud > high_soft + 6.0,
        "share of power above 1.5 kHz: soft {high_soft} dB, loud {high_loud} dB"
    );
}

#[test]
fn releasing_the_key_damps_the_note_unless_the_pedal_holds_it() {
    let synth = Synthesizer::new(fast_config()).unwrap();
    let short = note(60, 80, 0.2, 0.5);
    let dry = synth.render_midi(&midi(vec![short])).unwrap();
    let pedalled = synth
        .render_midi(&MidiPerformance {
            notes: vec![short],
            pedals: vec![
                PedalEvent {
                    pedal: Pedal::Sustain,
                    time: 0.0,
                    value: 127,
                },
                PedalEvent {
                    pedal: Pedal::Sustain,
                    time: 2.2,
                    value: 0,
                },
            ],
        })
        .unwrap();
    let during = rms_db(&section(&dry, 0.25, 0.45));
    let dry_after = rms_db(&section(&dry, 1.2, 1.6));
    let pedalled_after = rms_db(&section(&pedalled, 1.2, 1.6));
    println!(
        "level while held {during:.1} dB; 0.7 s after release {dry_after:.1} dB without pedal, {pedalled_after:.1} dB with pedal"
    );
    assert!(
        dry_after < during - 35.0,
        "damped note: {during} dB while held, {dry_after} dB after release"
    );
    assert!(
        pedalled_after > dry_after + 20.0,
        "after release: {dry_after} dB without pedal, {pedalled_after} dB with pedal"
    );
}

/// The classic demonstration: hold C3 down silently, strike C4 staccato. Once
/// C4 is damped, the C3 strings keep ringing at C4's pitch, their second
/// partial. Holding D4 instead, which shares no low partial with C4, leaves
/// almost nothing.
#[test]
fn silently_held_keys_ring_in_sympathy_at_shared_partials() {
    let synth = Synthesizer::new(fast_config()).unwrap();
    // A slow press just above the 0.5 N down-weight: enough to sink the key
    // and lift the damper, too slow to throw the hammer as far as the string.
    let silent_hold = |key: u8| {
        PressWindow::new(
            Channel::Key(key),
            &[(0.0, 0.0), (0.2, 0.515), (3.0, 0.515), (3.1, 0.0)],
        )
    };
    let staccato_c4 = PressWindow::new(
        Channel::Key(60),
        &[(1.4, 0.0), (1.403, 12.0), (1.46, 12.0), (1.48, 0.0)],
    );
    let render = |held: Option<u8>| {
        let mut windows = vec![staccato_c4.clone()];
        windows.extend(held.map(silent_hold));
        let performance = Performance::new(windows).unwrap();
        let action = synth.run_action(&performance).unwrap();
        (action.strikes.clone(), synth.render(&performance).unwrap())
    };

    let (strikes_alone, alone) = render(None);
    let (strikes_c3, with_c3) = render(Some(48));
    let (strikes_d4, with_d4) = render(Some(62));
    assert_eq!(strikes_alone.len(), 1, "the staccato note strikes once");
    assert_eq!(strikes_c3.len(), 1, "the held key must not strike");
    assert_eq!(strikes_d4.len(), 1, "the held key must not strike");

    // Listen well after C4 has been damped.
    let listen = |sound: &Sound| level_near(&section(sound, 2.1, 2.9), 48_000, 261.6, 6.0);
    let (alone, c3, d4) = (listen(&alone), listen(&with_c3), listen(&with_d4));
    println!(
        "262 Hz after C4 is damped: {alone:.1} dB alone, {c3:.1} dB with C3 held, {d4:.1} dB with D4 held"
    );
    assert!(
        c3 > alone + 15.0,
        "262 Hz after release: {alone} dB alone, {c3} dB with C3 held"
    );
    assert!(
        c3 > d4 + 10.0,
        "262 Hz after release: {c3} dB with C3 held, {d4} dB with D4 held"
    );
}

#[test]
fn midi_bytes_to_wav_file() {
    let bytes = midi(vec![note(48, 70, 0.1, 0.6), note(64, 70, 0.3, 0.8)])
        .to_smf_bytes()
        .unwrap();
    let mut config = fast_config();
    config.render.normalize = Normalize::Peak;
    config.render.sample_rate = 44_100;
    let sound = midi_to_sound(&bytes, &config).unwrap();
    assert_eq!(sound.sample_rate, 44_100);
    assert!((sound.peak() - 10f32.powf(-1.0 / 20.0)).abs() < 1e-3);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("two_notes.wav");
    sound.to_wav(&path).unwrap();
    assert_eq!(Sound::from_wav(&path).unwrap(), sound);
}

#[test]
fn example_configurations_are_valid() {
    let fast = Config::from_toml_file("examples/fast.toml").unwrap();
    assert_eq!(fast.solver.oversampling, 1);
    assert!(!fast.piano.strings.horizontal_polarization);
}

/// The default configuration, with every feature on, renders a short phrase.
#[test]
#[ignore = "slow: full default model"]
fn default_configuration_renders() {
    let synth = Synthesizer::new(Config::default()).unwrap();
    let sound = synth
        .render_midi(&MidiPerformance {
            notes: vec![
                note(36, 90, 0.0, 1.0),
                note(60, 70, 0.25, 1.0),
                note(64, 70, 0.5, 1.0),
                note(67, 70, 0.75, 1.0),
                note(96, 60, 0.9, 1.0),
            ],
            pedals: vec![PedalEvent {
                pedal: Pedal::Sustain,
                time: 0.0,
                value: 127,
            }],
        })
        .unwrap();
    assert!(sound.duration_s() > 1.0);
    assert!(sound.channels.iter().flatten().all(|x| x.is_finite()));
    assert!(sound.rms() > 1e-4);
}
