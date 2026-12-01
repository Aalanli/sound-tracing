//! The note-level estimators against synthetic notes with known tuning,
//! inharmonicity and decay.

use super::*;
use crate::harness::baseline::AdditiveConfig;
use crate::metrics::score::{ScoreOptions, equal_tempered_hz, score_notes};
use crate::metrics::testutil::{additive, note, performance, samples_f64, with_noise};
use crate::midi::MidiPerformance;

/// A piano-like additive synthesizer with every parameter known.
fn ground_truth_synth() -> AdditiveConfig {
    AdditiveConfig {
        sample_rate: 44_100,
        partials: 20,
        max_frequency_hz: 11_000.0,
        tuning_cents: 7.0,
        inharmonicity_scale: 1.5,
        decay_db_per_s: 8.0,
        decay_frequency_exponent: 0.6,
        rolloff_db_per_octave: 5.0,
        ..Default::default()
    }
}

/// Measure the notes of `midi` in a noisy render of it.
fn measure(config: &AdditiveConfig, midi: &MidiPerformance) -> (NotePlan, Vec<NoteMeasurement>) {
    // Noise 70 dB below full scale, as in a quiet recording.
    let sound = with_noise(additive(config, midi), 11, 3e-4);
    let x = samples_f64(&sound);
    let rate = sound.sample_rate as f64;
    let settings = NotesConfig::default();
    let score = score_notes(midi, &ScoreOptions::default());
    let plan = plan_notes(&score, sound.duration_s(), rate, &settings);
    let offset = estimate_midi_offset(&x, rate, &plan, &settings);
    // The synthetic notes fade in over a few milliseconds from their MIDI
    // onset, so the offset found is about half the fade.
    assert!(offset.abs() < 0.005, "MIDI offset {offset}");
    let measured = measure_notes(&x, rate, &plan, offset, &settings);
    (plan, measured)
}

/// One note at a time across the keyboard.
fn isolated_notes() -> MidiPerformance {
    let keys = [
        24u8, 28, 33, 40, 45, 52, 57, 60, 64, 69, 76, 81, 88, 93, 100,
    ];
    performance(
        keys.iter()
            .enumerate()
            .map(|(i, &key)| {
                // Far enough apart that even the undamped top strings have
                // died away before the next note.
                let start = 0.3 + 2.4 * i as f64;
                note(key, 90, start, start + 1.4)
            })
            .collect(),
    )
}

#[test]
fn tuning_inharmonicity_and_decay_match_the_ground_truth() {
    let config = ground_truth_synth();
    let midi = isolated_notes();
    let (_, measured) = measure(&config, &midi);
    let (mut worst_tuning, mut worst_b, mut worst_decay, mut worst_level) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut decays = 0;
    for m in &measured {
        let nominal = equal_tempered_hz(m.key as f64, 440.0);
        let true_tuning = 1200.0 * (config.partial_hz(m.key, 1) / nominal).log2();
        let tuning = m
            .tuning_cents
            .unwrap_or_else(|| panic!("no tuning for key {}", m.key));
        let b = m
            .inharmonicity
            .unwrap_or_else(|| panic!("no B for key {}", m.key));
        let b_error = b / config.inharmonicity(m.key) - 1.0;
        worst_tuning = worst_tuning.max((tuning - true_tuning).abs());
        worst_b = worst_b.max(b_error.abs());
        assert!(
            m.partials.len() >= 2,
            "key {}: {} partials",
            m.key,
            m.partials.len()
        );
        let mut note_decay = 0.0f64;
        for p in &m.partials {
            // Frequencies of the partials themselves, in cents.
            let cents = 1200.0 * (p.frequency_hz / config.partial_hz(m.key, p.n)).log2();
            assert!(
                cents.abs() < 2.0,
                "key {} partial {}: {cents} cents",
                m.key,
                p.n
            );
            if let Some(decay) = p.decay_db_per_s {
                let error = decay / config.decay_db_per_s(m.key, p.n) - 1.0;
                note_decay = note_decay.max(error.abs());
                decays += 1;
            }
            // Level in the first frame: the onset level less the decay up
            // to the middle of the frame.
            let level_error = p.level_db - config.partial_level_db(m.velocity, p.n);
            worst_level = worst_level.max(level_error.abs());
        }
        worst_decay = worst_decay.max(note_decay);
        eprintln!(
            "key {:3}: tuning error {:+.3} cents, B error {:+.2} %, {} partials, worst decay error {:.1} %",
            m.key,
            tuning - true_tuning,
            100.0 * b_error,
            m.partials.len(),
            100.0 * note_decay
        );
    }
    eprintln!(
        "worst: tuning {worst_tuning:.3} cents, B {:.2} %, decay {:.1} % ({decays} partial decays), level {worst_level:.2} dB",
        100.0 * worst_b,
        100.0 * worst_decay
    );
    assert!(worst_tuning < 1.0, "tuning error {worst_tuning} cents");
    assert!(worst_b < 0.10, "B error {worst_b}");
    assert!(worst_decay < 0.15, "decay error {worst_decay}");
    assert!(decays > 60, "only {decays} decay rates");
}

#[test]
fn partials_shared_with_another_note_are_rejected() {
    let config = ground_truth_synth();
    // C3 and C4 struck together: every partial of C4 coincides with an even
    // partial of C3. G4 joins later; its partials fall on every third
    // partial of C3.
    let midi = performance(vec![
        note(48, 90, 0.3, 2.3),
        note(60, 90, 0.3, 2.3),
        note(67, 90, 1.0, 2.3),
    ]);
    let (plan, measured) = measure(&config, &midi);
    let (c3, c4) = (&plan.notes[0], &plan.notes[1]);
    assert_eq!((c3.key, c4.key), (48, 60));

    assert!(c4.partials.len() >= 20);
    assert!(
        c4.partials
            .iter()
            .all(|p| !p.level_clean && !p.frequency_clean)
    );
    assert!(measured[1].partials.is_empty());
    assert!(measured[1].tuning_cents.is_none() && measured[1].inharmonicity.is_none());

    for p in c3.partials.iter().filter(|p| p.n <= 16) {
        let odd = p.n % 2 == 1;
        assert_eq!(p.level_clean, odd, "partial {}", p.n);
        assert_eq!(p.frequency_clean, odd, "partial {}", p.n);
        // The later note only limits how long a partial can be followed.
        if odd {
            let expected = if p.n % 3 == 0 { 1.0 } else { f64::INFINITY };
            assert_eq!(p.clean_until_s, expected, "partial {}", p.n);
        }
    }
    let c3_measured = &measured[0];
    assert!(c3_measured.partials.len() >= 6);
    assert!(c3_measured.partials.iter().all(|p| p.n % 2 == 1));
    // What is left is enough to recover the string's parameters, and it is
    // still right although two other notes are sounding.
    let tuning = c3_measured.tuning_cents.unwrap();
    let truth = 1200.0 * (config.partial_hz(48, 1) / equal_tempered_hz(48.0, 440.0)).log2();
    assert!((tuning - truth).abs() < 1.0, "{tuning} against {truth}");
    let b = c3_measured.inharmonicity.unwrap();
    assert!((b / config.inharmonicity(48) - 1.0).abs() < 0.1, "{b}");
    for p in &c3_measured.partials {
        let truth = config.decay_db_per_s(48, p.n);
        match p.decay_db_per_s {
            // Partials 3, 9 and 15 can only be followed for 0.7 s.
            Some(decay) => assert!(
                (decay / truth - 1.0).abs() < 0.15,
                "partial {}: {decay}",
                p.n
            ),
            None => assert!(p.n % 3 == 0 || p.n > 16, "partial {} has no decay", p.n),
        }
    }

    // Without the other notes every partial of C4 is usable.
    let alone = performance(vec![note(60, 90, 0.3, 2.3)]);
    let (_, measured) = measure(&config, &alone);
    assert!(measured[0].partials.len() >= 18);
}

#[test]
fn the_sustain_pedal_keeps_a_released_note_among_the_interferers() {
    let settings = NotesConfig::default();
    let mut midi = performance(vec![note(48, 90, 0.3, 0.6), note(60, 90, 1.5, 2.5)]);
    let plan_of = |midi: &MidiPerformance| {
        let score = score_notes(midi, &ScoreOptions::default());
        plan_notes(&score, 3.0, 44_100.0, &settings)
    };
    // C3 is long gone when C4 starts.
    assert!(
        plan_of(&midi).notes[1]
            .partials
            .iter()
            .all(|p| p.level_clean)
    );
    // With the pedal down it still rings, and shares every partial of C4.
    midi.pedals = vec![
        crate::metrics::testutil::sustain(0.5, 127),
        crate::metrics::testutil::sustain(2.8, 0),
    ];
    assert!(
        plan_of(&midi).notes[1]
            .partials
            .iter()
            .all(|p| !p.level_clean)
    );
}

#[test]
fn attack_time_follows_the_rise_of_the_note() {
    let midi = performance(vec![note(64, 100, 0.5, 1.5), note(52, 100, 2.0, 3.0)]);
    let attack_of = |attack_s: f64| -> Vec<f64> {
        let config = AdditiveConfig {
            attack_s,
            ..ground_truth_synth()
        };
        let (_, measured) = measure(&config, &midi);
        measured.iter().map(|m| m.attack_ms.unwrap()).collect()
    };
    let (fast, slow) = (attack_of(0.004), attack_of(0.030));
    for (f, s) in fast.iter().zip(&slow) {
        // A linear fade-in over T rises from 10 % to 90 % in 0.8 T; the
        // smoothing of the envelope adds a few milliseconds.
        assert!(*f < 10.0, "fast attack measured as {f} ms");
        assert!((s - 24.0).abs() < 6.0, "30 ms fade-in measured as {s} ms");
    }
}

#[test]
fn brightness_and_level_slopes_against_velocity_are_recovered() {
    use crate::metrics::testutil::Lcg;
    // Loud notes are brighter: the rolloff is 6 dB per octave shallower at
    // full velocity than at zero.
    let config = AdditiveConfig {
        brightness_db_per_octave: 6.0,
        velocity_range_db: 30.0,
        ..ground_truth_synth()
    };
    let flat = AdditiveConfig {
        brightness_db_per_octave: 0.0,
        velocity_range_db: 30.0,
        ..ground_truth_synth()
    };
    let mut rng = Lcg(3);
    let notes: Vec<_> = (0..24)
        .map(|i| {
            let key = 60 + (rng.uniform() * 12.0) as u8;
            let velocity = 30 + (rng.uniform() * 90.0) as u8;
            let start = 0.3 + 0.8 * i as f64;
            note(key, velocity, start, start + 0.6)
        })
        .collect();
    let midi = performance(notes);
    let (plan, bright) = measure(&config, &midi);
    let (_, dull) = measure(&flat, &midi);
    let metrics = compare_notes(&plan, &bright, &dull, 0.0, 0.0, &NotesConfig::default());
    let c4 = metrics
        .registers
        .iter()
        .find(|r| r.label == "C4-B4")
        .unwrap();
    assert_eq!(c4.notes, 24);
    // The spectral slope of the first synthesizer flattens by 6 dB per
    // octave over the velocity range; that of the second does not change.
    let (reference, candidate) = (
        c4.reference_brightness_slope_db_per_octave.unwrap(),
        c4.candidate_brightness_slope_db_per_octave.unwrap(),
    );
    eprintln!("brightness slopes: {reference:.3} (true 6), {candidate:.3} (true 0)");
    assert!(
        (reference - 6.0).abs() < 0.5,
        "brightness slope {reference}"
    );
    assert!(
        candidate.abs() < 0.3,
        "flat synthesizer has slope {candidate}"
    );
    let error = c4.brightness_slope_error_db_per_octave.unwrap();
    assert!((error - (candidate - reference)).abs() < 1e-12);
    // The partials of the flat synthesizer all gain 30 dB over the velocity
    // range; in the other the upper ones gain more.
    let (reference, candidate) = (
        c4.reference_level_slope_db.unwrap(),
        c4.candidate_level_slope_db.unwrap(),
    );
    eprintln!("level slopes: {reference:.3} (true above 30), {candidate:.3} (true 30)");
    assert!((candidate - 30.0).abs() < 1.0, "level slope {candidate}");
    assert!(
        reference > 35.0 && reference < 60.0,
        "level slope {reference}"
    );
    assert!((c4.level_slope_error_db.unwrap() - (candidate - reference)).abs() < 1e-12);
    // The partial profiles differ, more at the extremes of velocity.
    assert!(c4.partial_profile_error_db.unwrap() > 0.5);
    // The whole keyboard gives the same answer here, as only one register
    // has notes.
    let overall = metrics
        .overall
        .reference_brightness_slope_db_per_octave
        .unwrap();
    assert!((overall - 6.0).abs() < 0.5);
    assert_eq!(metrics.overall.notes, 24);
}
