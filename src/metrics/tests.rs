//! What the metrics mean, checked on signals built for the purpose.

use std::collections::BTreeMap;

use super::align::{AlignConfig, align};
use super::catalog::{Better, GROUPS, scalars};
use super::testutil::{additive, noise, piano_like, short_piece, with_noise};
use super::*;
use crate::harness::Renderer;
use crate::harness::baseline::{AdditiveConfig, AdditiveRenderer, SilenceRenderer};

/// A stereo "recording" of the short piece: piano-like tones with a little
/// noise, the right channel slightly different from the left.
fn recording() -> (MidiPerformance, Sound) {
    let midi = short_piece();
    let left = with_noise(additive(&piano_like(), &midi), 1, 2e-4);
    let other = AdditiveConfig {
        rolloff_db_per_octave: 9.0,
        ..piano_like()
    };
    let right = with_noise(additive(&other, &midi), 2, 2e-4);
    let sound = Sound::new(
        left.sample_rate,
        vec![left.channels[0].clone(), right.channels[0].clone()],
    )
    .unwrap();
    (midi, sound)
}

fn scaled(sound: &Sound, gain: f32) -> Sound {
    let mut out = sound.clone();
    out.scale(gain);
    out
}

fn settings() -> MetricsConfig {
    MetricsConfig {
        per_channel: true,
        ..Default::default()
    }
}

fn as_map(report: &MetricsReport) -> BTreeMap<String, f64> {
    scalars(report).into_iter().collect()
}

#[test]
fn identical_signals_score_perfectly() {
    let (midi, sound) = recording();
    let report = compare(&sound, &sound, Some(&midi), &settings()).unwrap();
    let values = as_map(&report);

    // Every catalogued metric sits at its ideal value.
    let mut checked = 0;
    for info in GROUPS.iter().flat_map(|g| g.metrics) {
        let value = *values
            .get(info.key)
            .unwrap_or_else(|| panic!("{} is missing from the report", info.key));
        match (info.key, info.better) {
            ("waveform.si_sdr_db", _) => assert_eq!(value, 100.0),
            ("waveform.error_to_signal_db", _) => assert_eq!(value, -100.0),
            (key, Better::Higher) if key.ends_with("_notes") || key.ends_with("_partials") => {
                assert!(value > 10.0, "{key} = {value}")
            }
            (key, Better::Higher) => assert!((value - 1.0).abs() < 1e-9, "{key} = {value}"),
            (key, Better::Lower | Better::Zero) => assert!(value.abs() < 1e-9, "{key} = {value}"),
            (key, Better::One) => assert!((value - 1.0).abs() < 1e-9, "{key} = {value}"),
            (_, Better::Info) => continue,
        }
        checked += 1;
    }
    assert!(checked >= 35, "only {checked} metrics were checked");

    // The same holds band by band, register by register and per channel.
    for row in &report.bands.bands {
        assert_eq!(row.level_diff_db, 0.0, "band {}", row.label);
        assert_eq!(row.envelope_error_db, 0.0, "band {}", row.label);
    }
    let notes = report.notes.as_ref().unwrap();
    assert_eq!(notes.overall.notes, midi.notes.len());
    assert_eq!(
        notes.overall.notes,
        notes.registers.iter().map(|r| r.notes).sum::<usize>()
    );
    let mut register_values = 0;
    for register in notes.registers.iter().filter(|r| r.paired_notes > 0) {
        assert_eq!(register.partial_recall, Some(1.0), "{}", register.label);
        assert_eq!(register.partial_precision, Some(1.0), "{}", register.label);
        let prefix = format!("notes.registers.{}.", register.label);
        for (key, &value) in values
            .range(prefix.clone()..)
            .take_while(|(k, _)| k.starts_with(&prefix))
        {
            if key.contains("_error") {
                assert_eq!(value, 0.0, "{key}");
                register_values += 1;
            } else if key.ends_with("_ratio") {
                assert_eq!(value, 1.0, "{key}");
                register_values += 1;
            }
        }
    }
    assert!(
        register_values >= 20,
        "only {register_values} register values were checked"
    );
    // The middle register has enough notes for the slopes against velocity.
    let middle = notes.registers.iter().find(|r| r.label == "C4-B4").unwrap();
    assert!(middle.paired_notes >= 6);
    assert!(middle.reference_brightness_slope_db_per_octave.unwrap() > 2.0);
    assert_eq!(middle.brightness_slope_error_db_per_octave, Some(0.0));
    assert_eq!(middle.level_slope_error_db, Some(0.0));
    assert!(middle.clean_partials >= middle.reference_usable_partials);
    assert!(middle.partials >= middle.clean_partials);
    assert_eq!(
        notes.reference_midi_offset_ms,
        notes.candidate_midi_offset_ms
    );
    assert_eq!(report.channels.len(), 2);
    for channel in &report.channels {
        assert_eq!(channel.waveform.mse, 0.0);
        assert_eq!(channel.spectrum.log_spectral_distance_db, 0.0);
        assert_eq!(channel.pitch.chroma_similarity, 1.0);
    }
    // The rest in the piece and its ending leave silences to analyse.
    assert!(report.release.as_ref().unwrap().gaps >= 2);
    assert!(
        report
            .stereo
            .as_ref()
            .unwrap()
            .reference_correlation
            .unwrap()
            < 0.999
    );
}

#[test]
fn gain_changes_only_the_metrics_that_depend_on_it() {
    let (midi, sound) = recording();
    let same = as_map(&compare(&sound, &sound, Some(&midi), &settings()).unwrap());
    let half = as_map(&compare(&sound, &scaled(&sound, 0.5), Some(&midi), &settings()).unwrap());

    // Independent of gain: unchanged by halving the candidate.
    let invariant = [
        "waveform.si_sdr_db",
        "spectrum.mel_cepstral_distortion_db",
        "bands.shape_error_db",
        "bands.tilt_db_per_octave",
        "bands.envelope_error_db",
        "dynamics.rms_envelope_correlation",
        "dynamics.onset_strength_correlation",
        "pitch.chroma_similarity",
        "pitch.semitone_similarity",
        "notes.overall.paired_partials",
        "notes.overall.partial_recall",
        "notes.overall.partial_precision",
        "notes.overall.tuning_error_cents",
        "notes.overall.tuning_abs_error_cents",
        "notes.overall.inharmonicity_ratio",
        "notes.overall.partial_profile_error_db",
        "notes.overall.partial_tilt_db_per_octave",
        "notes.overall.decay_ratio",
        "notes.overall.decay_error_db_per_s",
        "notes.overall.attack_error_ms",
        "notes.overall.centroid_ratio",
        "notes.overall.brightness_slope_error_db_per_octave",
        "notes.overall.level_slope_error_db",
        "release.decay_ratio",
        "release.drop_error_db",
        "stereo.correlation_error",
        "stereo.width_error_db",
    ];
    for key in invariant {
        let (a, b) = (same[key], half[key]);
        assert!((a - b).abs() < 1e-3, "{key}: {a} became {b}");
    }

    // Dependent on gain: these see the 6 dB.
    let six_db = 20.0 * 2f64.log10();
    assert!(half["waveform.mse"] > 0.0 && half["waveform.mae"] > 0.0);
    assert!((half["waveform.error_to_signal_db"] + six_db).abs() < 1e-6);
    assert!((half["spectrum.spectral_convergence"] - 0.5).abs() < 1e-6);
    assert!(half["spectrum.multi_resolution_stft"] > 0.5);
    assert!(half["spectrum.log_spectral_distance_db"] > 1.0);
    assert!(half["spectrum.log_mel_distance_db"] > 3.0);
    assert!((half["bands.level_error_db"] - six_db).abs() < 1e-3);
    assert!((half["bands.bands.1000.level_diff_db"] + six_db).abs() < 1e-3);
    assert!((half["dynamics.rms_envelope_error_db"] - six_db).abs() < 0.2);
    for key in [
        "waveform.mse",
        "spectrum.log_spectral_distance_db",
        "bands.level_error_db",
    ] {
        assert_eq!(same[key], 0.0, "{key}");
    }
}

#[test]
fn alignment_recovers_a_known_shift_and_gain() {
    let (_, sound) = recording();
    let rate = sound.sample_rate as f64;
    let config = AlignConfig::default();
    // The same sound 13.7 ms late (604 samples) and 9 dB down, then 31 ms
    // early and 4 dB up.
    for (shift, gain_db) in [(604isize, -9.0f64), (-1367, 4.0)] {
        let moved = scaled(
            &align::shifted(&sound, -shift, sound.frames()),
            10f32.powf(gain_db as f32 / 20.0),
        );
        let (aligned, alignment) = align(&sound, &moved, &config).unwrap();
        let expected = shift as f64 / rate;
        eprintln!(
            "shift {:+.3} ms found as {:+.3} ms; gain {gain_db:+.2} dB undone with {:+.3} dB",
            1000.0 * expected,
            1000.0 * alignment.offset_s,
            alignment.gain_db()
        );
        assert!(
            (alignment.offset_s - expected).abs() < 1e-3,
            "offset {} for a shift of {expected}",
            alignment.offset_s
        );
        assert!(
            (alignment.gain_db() + gain_db).abs() < 0.05,
            "gain {}",
            alignment.gain_db()
        );
        assert!(alignment.correlation > 0.9);
        assert_eq!(aligned.frames(), sound.frames());
        // Aligned, the spectra agree again. (The waveforms need not: the
        // offset is found to a fraction of a millisecond, not to the sample.)
        let report = compare(&sound, &aligned, None, &MetricsConfig::default()).unwrap();
        assert!(
            report.spectrum.spectral_convergence < 0.1,
            "{}",
            report.spectrum.spectral_convergence
        );
        assert!(report.bands.level_error_db < 0.1);
        assert!(report.notes.is_none() && report.release.is_none());
    }
}

#[test]
fn alignment_works_between_different_instruments_and_sample_rates() {
    let (midi, sound) = recording();
    // A plain additive render at 48 kHz, 37 ms late, twice as long as needed.
    let mut late = midi.clone();
    for note in &mut late.notes {
        note.start += 0.037;
        note.end += 0.037;
    }
    late.notes.push(testutil::note(60, 80, 12.0, 14.0));
    let other = AdditiveRenderer::default().render(&late).unwrap();
    assert_eq!(other.sample_rate, 48_000);
    let (aligned, alignment) = align(&sound, &other, &AlignConfig::default()).unwrap();
    eprintln!(
        "shift +37.000 ms of another instrument found as {:+.3} ms",
        1000.0 * alignment.offset_s
    );
    assert!(
        (alignment.offset_s - 0.037).abs() < 1e-3,
        "offset {}",
        alignment.offset_s
    );
    assert_eq!(aligned.sample_rate, sound.sample_rate);
    assert_eq!(aligned.frames(), sound.frames());
    let (a, b) = (
        align::rms(&align::mono(&sound)),
        align::rms(&align::mono(&aligned)),
    );
    assert!((a / b - 1.0).abs() < 1e-3);

    // With the search switched off nothing is shifted.
    let fixed = AlignConfig {
        search_window_s: 0.0,
        match_gain: false,
    };
    let (_, alignment) = align(&sound, &other, &fixed).unwrap();
    assert_eq!((alignment.offset_s, alignment.gain), (0.0, 1.0));
    // Silence cannot be aligned and is left alone.
    let silence = Sound::silence(48_000, 1, 48_000);
    let (aligned, alignment) = align(&sound, &silence, &AlignConfig::default()).unwrap();
    assert_eq!((alignment.offset_s, alignment.gain), (0.0, 1.0));
    assert_eq!(aligned.peak(), 0.0);
}

/// A steady signal with equal power in every third-octave band: twelve
/// sines per band at fixed pseudo-random frequencies and phases. `boost`
/// multiplies the amplitude of the sines of one band.
fn band_signal(rate: f64, seconds: f64, boosted_hz: f64, boost: f64) -> Sound {
    let bands = spectral::third_octave_bands(25.0, 16_000.0, 0.49 * rate);
    let mut rng = testutil::Lcg(5);
    let frames = (rate * seconds) as usize;
    let mut out = vec![0.0f64; frames];
    for band in &bands {
        let gain = if band.nominal_hz == boosted_hz {
            boost
        } else {
            1.0
        };
        for _ in 0..12 {
            // Keep clear of the band edges so that nothing leaks across.
            let hz = band.low_hz + (band.high_hz - band.low_hz) * (0.15 + 0.7 * rng.uniform());
            let phase = 2.0 * std::f64::consts::PI * rng.uniform();
            let step = 2.0 * std::f64::consts::PI * hz / rate;
            for (n, o) in out.iter_mut().enumerate() {
                *o += 0.003 * gain * (step * n as f64 + phase).sin();
            }
        }
    }
    Sound::mono(rate as u32, out.iter().map(|&v| v as f32).collect())
}

#[test]
fn a_band_limited_change_shows_in_its_band_and_nowhere_else() {
    let rate = 44_100.0;
    let reference = band_signal(rate, 6.0, 0.0, 1.0);
    for (band_hz, boost_db) in [(1000.0, 6.0), (125.0, -8.0), (6300.0, 3.0)] {
        let candidate = band_signal(rate, 6.0, band_hz, 10f64.powf(boost_db / 20.0));
        let report = compare(&reference, &candidate, None, &MetricsConfig::default()).unwrap();
        assert_eq!(report.bands.bands.len(), 29);
        for row in &report.bands.bands {
            assert!(row.active, "band {}", row.label);
            if row.center_hz == band_hz {
                assert!(
                    (row.level_diff_db - boost_db).abs() < 0.1,
                    "band {}: {} instead of {boost_db}",
                    row.label,
                    row.level_diff_db
                );
            } else {
                assert!(
                    row.level_diff_db.abs() < 0.1,
                    "band {} changed by {} when {band_hz} Hz was changed",
                    row.label,
                    row.level_diff_db
                );
            }
        }
        // One band out of 29 is off by boost_db.
        assert!((report.bands.level_error_db - boost_db.abs() / 29.0).abs() < 0.02);
        assert!(report.bands.shape_error_db > 0.4);
    }
}

/// One-pole low-pass at `cutoff_hz`.
fn low_pass(sound: &Sound, cutoff_hz: f64) -> Sound {
    let a = (-2.0 * std::f64::consts::PI * cutoff_hz / sound.sample_rate as f64).exp();
    let channels = sound
        .channels
        .iter()
        .map(|channel| {
            let mut state = 0.0f64;
            channel
                .iter()
                .map(|&x| {
                    state = a * state + (1.0 - a) * x as f64;
                    state as f32
                })
                .collect()
        })
        .collect();
    Sound {
        sample_rate: sound.sample_rate,
        channels,
    }
}

#[test]
fn a_mild_low_pass_is_closer_than_a_severe_one() {
    let (midi, sound) = recording();
    let config = MetricsConfig::default();
    let mild = as_map(&compare(&sound, &low_pass(&sound, 6000.0), Some(&midi), &config).unwrap());
    let severe = as_map(&compare(&sound, &low_pass(&sound, 600.0), Some(&midi), &config).unwrap());
    for key in [
        "spectrum.log_spectral_distance_db",
        "spectrum.spectral_convergence",
        "spectrum.multi_resolution_stft",
        "spectrum.log_mel_distance_db",
        "spectrum.mel_cepstral_distortion_db",
        "bands.level_error_db",
        "bands.shape_error_db",
        "notes.overall.partial_profile_error_db",
    ] {
        assert!(
            0.0 < mild[key] && mild[key] < severe[key],
            "{key}: mild {} against severe {}",
            mild[key],
            severe[key]
        );
        eprintln!("{key}: mild {:.3}, severe {:.3}", mild[key], severe[key]);
    }
    // Both are too dull, the severe one more so, and the note-level view
    // agrees with the band view.
    for key in [
        "bands.tilt_db_per_octave",
        "notes.overall.partial_tilt_db_per_octave",
    ] {
        assert!(
            severe[key] < mild[key] && mild[key] < 0.0,
            "{key}: {} {}",
            mild[key],
            severe[key]
        );
    }
    assert!(severe["notes.overall.centroid_ratio"] < mild["notes.overall.centroid_ratio"]);
    assert!(mild["notes.overall.centroid_ratio"] < 1.0);
    // A filter changes neither the tuning nor the decay rates.
    for values in [&mild, &severe] {
        assert!(values["notes.overall.tuning_abs_error_cents"] < 0.5);
        assert!((values["notes.overall.decay_ratio"] - 1.0).abs() < 0.05);
        assert!(values["pitch.chroma_similarity"] > 0.8);
    }
}

#[test]
fn the_additive_baseline_beats_silence() {
    let (midi, sound) = recording();
    let config = MetricsConfig::default();
    let score = |renderer: &dyn Renderer| -> BTreeMap<String, f64> {
        let rendered = renderer.render(&midi).unwrap();
        let (aligned, alignment) = align(&sound, &rendered, &AlignConfig::default()).unwrap();
        assert!(alignment.offset_s.abs() < 0.003, "{}", alignment.offset_s);
        as_map(&compare(&sound, &aligned, Some(&midi), &config).unwrap())
    };
    let silence = score(&SilenceRenderer::default());
    let naive = score(&AdditiveRenderer::default());
    let show = |value: Option<&f64>| value.map_or_else(|| "n/a".into(), |v| format!("{v:.4}"));
    for info in GROUPS.iter().flat_map(|g| g.metrics) {
        let (s, a) = (silence.get(info.key), naive.get(info.key));
        if s.is_some() || a.is_some() {
            eprintln!(
                "{:55} silence {:>10}   additive {:>10}",
                info.key,
                show(s),
                show(a)
            );
        }
    }
    for key in [
        "spectrum.log_spectral_distance_db",
        "spectrum.spectral_convergence",
        "spectrum.multi_resolution_stft",
        "spectrum.log_mel_distance_db",
        "spectrum.mel_cepstral_distortion_db",
        "bands.level_error_db",
        "bands.envelope_error_db",
        "dynamics.rms_envelope_error_db",
    ] {
        assert!(
            naive[key] < silence[key],
            "{key}: {} against {}",
            naive[key],
            silence[key]
        );
    }
    for key in [
        "dynamics.rms_envelope_correlation",
        "dynamics.onset_strength_correlation",
        "pitch.chroma_similarity",
        "pitch.semitone_similarity",
        "notes.overall.paired_notes",
        "notes.overall.paired_partials",
        "notes.overall.partial_recall",
    ] {
        assert!(
            naive[key] > silence[key],
            "{key}: {} against {}",
            naive[key],
            silence[key]
        );
    }
    // Silence has nothing to measure; the baseline has, and what is
    // measured shows how it differs from the "recording": it is 3 cents
    // flat, has no inharmonicity to speak of and decays more slowly.
    assert_eq!(silence["notes.overall.paired_partials"], 0.0);
    assert_eq!(silence["notes.overall.partial_recall"], 0.0);
    assert!(!silence.contains_key("notes.overall.tuning_error_cents"));
    assert!(naive["notes.overall.partial_recall"] > 0.5);
    assert!(naive["pitch.chroma_similarity"] > 0.9);
    // The differences between the two synthesizers come out as configured:
    // 3 cents flat, harmonic where the "recording" is stretched, a rolloff
    // of 6 instead of 8 dB per octave, a decay rate of 6 instead of 9 dB/s,
    // and no brightening with velocity where the "recording" has 6 dB per
    // octave over the velocity range.
    let near = |key: &str, expected: f64, tolerance: f64| {
        let value = naive[key];
        assert!(
            (value - expected).abs() < tolerance,
            "{key} = {value}, expected {expected}"
        );
    };
    near("notes.overall.tuning_error_cents", -3.2, 0.5);
    near("notes.overall.inharmonicity_ratio", 0.0, 0.05);
    near("notes.overall.partial_tilt_db_per_octave", 2.0, 0.5);
    near("notes.overall.decay_ratio", 6.0 / 9.0, 0.05);
    near(
        "notes.overall.brightness_slope_error_db_per_octave",
        -6.0,
        1.0,
    );
    assert!(naive["notes.overall.centroid_ratio"] > 1.1);
}

#[test]
fn degenerate_inputs_are_handled() {
    let (midi, sound) = recording();
    let config = MetricsConfig::default();
    // Shorter, longer and empty candidates are fitted to the reference.
    for seconds in [0.0, 2.0, 20.0] {
        let candidate = sound.slice(0.0, seconds);
        let padded = align::shifted(&sound, 0, (seconds * sound.sample_rate as f64) as usize);
        for candidate in [candidate, padded] {
            let report = compare(&sound, &candidate, Some(&midi), &config).unwrap();
            assert_eq!(report.duration_s, sound.duration_s());
            // Nothing that is not a number: such a value would be written
            // as null and the report could not be read back.
            let json = serde_json::to_string(&report).unwrap();
            assert!(
                serde_json::from_str::<MetricsReport>(&json).is_ok(),
                "{json}"
            );
            for (key, value) in scalars(&report) {
                assert!(value.is_finite(), "{key}");
            }
        }
    }
    // A reference much shorter than the analysis windows.
    for frames in [1, 100, 3000] {
        let tiny = sound.slice(1.0, frames as f64 / 44_100.0);
        assert_eq!(tiny.frames(), frames);
        let report = compare(&tiny, &tiny, Some(&midi), &config).unwrap();
        assert_eq!(report.waveform.mse, 0.0);
        let json = serde_json::to_string(&report).unwrap();
        assert!(
            serde_json::from_str::<MetricsReport>(&json).is_ok(),
            "{json}"
        );
    }
    let empty = Sound::new(44_100, vec![]).unwrap();
    assert!(compare(&sound, &empty, None, &config).is_ok());
    assert!(compare(&empty, &sound, None, &config).is_err());
    let silent = Sound::silence(44_100, 2, 44_100);
    assert!(compare(&silent, &sound, None, &config).is_err());
    // A report survives JSON.
    let report = compare(&sound, &sound.slice(0.0, 2.0), Some(&midi), &config).unwrap();
    let json = serde_json::to_string(&report).unwrap();
    let back: MetricsReport = serde_json::from_str(&json).unwrap();
    let (before, after) = (scalars(&report), scalars(&back));
    assert_eq!(before.len(), after.len());
    for ((key, a), (_, b)) in before.iter().zip(&after) {
        assert!(
            (a - b).abs() <= 1e-12 * a.abs(),
            "{key}: {a} read back as {b}"
        );
    }
    // Noise alone has no notes to find.
    let hiss = Sound::mono(44_100, noise(9, sound.frames(), 0.01));
    let report = compare(&sound, &hiss, Some(&midi), &config).unwrap();
    let notes = report.notes.unwrap();
    assert_eq!(notes.overall.paired_partials, 0);
    assert!(report.pitch.chroma_similarity < 0.8);
}

#[test]
fn settings_validate_and_round_trip() {
    let config = MetricsConfig::default();
    config.validate().unwrap();
    let text = toml::to_string_pretty(&config).unwrap();
    let back: MetricsConfig = toml::from_str(&text).unwrap();
    assert_eq!(back, config);
    assert!(toml::from_str::<MetricsConfig>("[notes]\nguard_cent = 3.0\n").is_err());
    let bad: MetricsConfig = toml::from_str("[notes]\nguard_cents = -3.0\n").unwrap();
    assert!(bad.validate().is_err());
    let bad: MetricsConfig = toml::from_str("[spectrum]\nfloor_db = 10.0\n").unwrap();
    assert!(bad.validate().is_err());
}

#[test]
fn every_catalogued_metric_exists_in_a_report() {
    let (midi, sound) = recording();
    let report = compare(&sound, &sound, Some(&midi), &settings()).unwrap();
    let values = as_map(&report);
    for info in GROUPS.iter().flat_map(|g| g.metrics) {
        assert!(
            values.contains_key(info.key),
            "{} is not in the report",
            info.key
        );
    }
    // The middle register has enough notes for every per-register metric.
    let register = &report.notes.as_ref().unwrap().registers[3].label;
    assert_eq!(register, "C4-B4");
    for metric in catalog::REGISTER_METRICS {
        let fields = metric.reference_field.into_iter().chain([metric.field]);
        for field in fields {
            let key = format!("notes.registers.{register}.{field}");
            assert!(values.contains_key(&key), "{key} is not in the report");
        }
    }
    assert!(values.contains_key("channels.ch2.bands.bands.31.5.level_diff_db"));
}

/// How long the metrics take on thirty seconds of dense music (twenty
/// notes per second with pedal). Prints the time; run with `--ignored
/// --nocapture`.
#[test]
#[ignore = "a timing measurement, not a check"]
fn timing_of_a_thirty_second_excerpt() {
    let mut rng = testutil::Lcg(42);
    let mut notes = Vec::new();
    for i in 0..600 {
        let start = 0.2 + 0.049 * i as f64;
        let key = 36 + (rng.uniform() * 60.0) as u8;
        let velocity = 30 + (rng.uniform() * 90.0) as u8;
        notes.push(testutil::note(
            key,
            velocity,
            start,
            start + 0.1 + 0.5 * rng.uniform(),
        ));
    }
    let mut midi = testutil::performance(notes);
    midi.pedals = (0..15)
        .flat_map(|i| {
            let t = 2.0 * i as f64;
            [
                testutil::sustain(t + 0.1, 127),
                testutil::sustain(t + 1.6, 0),
            ]
        })
        .collect();
    let left = with_noise(additive(&piano_like(), &midi), 3, 3e-4);
    let reference = Sound::new(
        44_100,
        vec![left.channels[0].clone(), left.channels[0].clone()],
    )
    .unwrap()
    .slice(0.0, 30.0);
    let candidate = AdditiveRenderer::default().render(&midi).unwrap();
    let started = std::time::Instant::now();
    let (aligned, _) = align(&reference, &candidate, &AlignConfig::default()).unwrap();
    let aligning = started.elapsed();
    let started = std::time::Instant::now();
    let report = compare(&reference, &aligned, Some(&midi), &MetricsConfig::default()).unwrap();
    let comparing = started.elapsed();
    let started = std::time::Instant::now();
    let signal_only = MetricsConfig {
        notes: NotesConfig {
            enabled: false,
            ..Default::default()
        },
        release: ReleaseConfig {
            enabled: false,
            ..Default::default()
        },
        ..Default::default()
    };
    compare(&reference, &aligned, Some(&midi), &signal_only).unwrap();
    let signal = started.elapsed();
    let notes = report.notes.unwrap().overall;
    eprintln!(
        "30 s, {} notes ({} usable, {} partials): resample and align {:.2} s, compare {:.2} s (of which {:.2} s without the note-level groups) on {} threads",
        notes.notes,
        notes.reference_usable_notes,
        notes.reference_usable_partials,
        aligning.as_secs_f64(),
        comparing.as_secs_f64(),
        signal.as_secs_f64(),
        rayon::current_num_threads(),
    );
}
