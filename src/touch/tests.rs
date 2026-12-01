//! Tests of the MIDI converter. Every test converts MIDI to forces and then
//! runs the action model on the result, so what is checked is what the
//! hammers do, not what the converter intended.

use super::*;
use crate::action;
use crate::config::{AttackShape, Config, ReleaseReference};
use crate::curve::Curve;
use crate::input::{Channel, FIRST_KEY, LAST_KEY};
use crate::midi::{Note, PedalEvent};
use crate::stage::{ActionOutput, HammerStrike};

fn midi(notes: &[(u8, u8, f64, f64)]) -> MidiPerformance {
    MidiPerformance {
        notes: notes
            .iter()
            .map(|&(key, velocity, start, end)| Note {
                key,
                velocity,
                start,
                end,
            })
            .collect(),
        pedals: Vec::new(),
    }
}

fn play(midi: &MidiPerformance, config: &Config) -> (TouchOutput, ActionOutput) {
    let output = performance_from_midi(midi, config).unwrap();
    output.performance.validate().unwrap();
    let action = action::simulate(&output.performance, config).unwrap();
    (output, action)
}

fn strikes_of(action: &ActionOutput, key: u8) -> Vec<HammerStrike> {
    action
        .strikes
        .iter()
        .copied()
        .filter(|s| s.key == key)
        .collect()
}

fn key_windows(output: &TouchOutput, key: u8) -> Vec<&PressWindow> {
    output.performance.windows_for(Channel::Key(key)).collect()
}

/// The first time after `time` at which the damper of `key` is back on the
/// strings.
fn damper_down_after(action: &ActionOutput, key: u8, time: f64) -> Option<f64> {
    let lift = &action.damper_lift[(key - FIRST_KEY) as usize];
    let found = lift
        .times
        .iter()
        .zip(&lift.values)
        .find(|&(&t, &v)| t > time && v == 0.0);
    found.map(|(&t, _)| t)
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |a, v| a.max(v.abs()))
}

/// Assert that every note produced exactly one strike, within 1 ms of its
/// note-on and within 3 % of the hammer speed its velocity asks for. Returns
/// the largest time error (seconds) and speed error (fraction).
fn assert_faithful(midi: &MidiPerformance, config: &Config) -> (f64, f64) {
    let (output, action) = play(midi, config);
    let report = compare(midi, &output, &action, config);
    assert_eq!(report.struck, report.notes, "notes without a strike");
    assert_eq!(report.extra_strikes, 0, "strikes without a note");
    assert_eq!(action.strikes.len(), midi.notes.len());
    let (time, speed) = (largest(&report.time_errors), largest(&report.speed_errors));
    assert!(time < 1.0e-3, "strike off by {} ms", time * 1e3);
    assert!(speed < 0.03, "hammer speed off by {} %", speed * 100.0);
    (time, speed)
}

/// Per-note comparison of the strikes the action produces with the MIDI.
struct NoteReport {
    notes: usize,
    struck: usize,
    extra_strikes: usize,
    /// Strike time minus note-on, seconds, per struck note.
    time_errors: Vec<f64>,
    /// Hammer speed over target speed minus one, per struck note.
    speed_errors: Vec<f64>,
    /// Time since the previous note-on of the same key, seconds, per struck
    /// note (infinite for the first note of a key).
    since_previous: Vec<f64>,
}

/// Match the strikes of each key to its notes in time order. A strike
/// belongs to the last note that was due when it happened.
fn compare(
    midi: &MidiPerformance,
    output: &TouchOutput,
    action: &ActionOutput,
    config: &Config,
) -> NoteReport {
    // The converter is never early by more than half of this.
    const EARLY: f64 = 2.0e-4;
    let mut report = NoteReport {
        notes: 0,
        struck: 0,
        extra_strikes: 0,
        time_errors: Vec::new(),
        speed_errors: Vec::new(),
        since_previous: Vec::new(),
    };
    for key in FIRST_KEY..=LAST_KEY {
        let mut notes: Vec<&Note> = midi.notes.iter().filter(|n| n.key == key).collect();
        notes.sort_by(|a, b| a.start.total_cmp(&b.start));
        let strikes = strikes_of(action, key);
        report.notes += notes.len();
        let mut next = 0;
        for (i, note) in notes.iter().enumerate() {
            let on = note.start + output.lead_in_s;
            let limit = notes
                .get(i + 1)
                .map_or(f64::INFINITY, |n| n.start + output.lead_in_s - EARLY);
            while next < strikes.len() && strikes[next].time < on - EARLY {
                next += 1;
                report.extra_strikes += 1;
            }
            if next < strikes.len() && strikes[next].time < limit {
                let strike = strikes[next];
                next += 1;
                report.struck += 1;
                report.time_errors.push(strike.time - on);
                let target = config.touch.hammer_velocity.eval(note.velocity as f64);
                report.speed_errors.push(strike.velocity / target - 1.0);
                let previous = if i > 0 {
                    note.start - notes[i - 1].start
                } else {
                    f64::INFINITY
                };
                report.since_previous.push(previous);
            }
        }
        report.extra_strikes += strikes.len() - next;
    }
    report
}

/// When the dampers come down, compared with the note-offs.
struct DamperReport {
    /// `(note length, damper-down time minus note-off)` in seconds, for
    /// every struck note whose damper came down before the key was struck
    /// again.
    errors: Vec<(f64, f64)>,
    /// Struck notes whose key was struck again before the damper was down.
    stayed_up: usize,
}

/// Measure the damper timing of every note. The pedals are left out of the
/// action run, so that the damper lift shows the keys alone.
fn compare_dampers(midi: &MidiPerformance, output: &TouchOutput, config: &Config) -> DamperReport {
    const EARLY: f64 = 2.0e-4;
    let keys_only: Vec<PressWindow> = output
        .performance
        .windows
        .iter()
        .filter(|window| matches!(window.channel, Channel::Key(_)))
        .cloned()
        .collect();
    let action = action::simulate(&Performance::new(keys_only).unwrap(), config).unwrap();
    let lead = output.lead_in_s;
    let mut report = DamperReport {
        errors: Vec::new(),
        stayed_up: 0,
    };
    for key in FIRST_KEY..=LAST_KEY {
        let mut notes: Vec<&Note> = midi.notes.iter().filter(|n| n.key == key).collect();
        notes.sort_by(|a, b| a.start.total_cmp(&b.start));
        let strikes = strikes_of(&action, key);
        let mut next = 0;
        // Notes with their strike, as in `compare`.
        let mut struck: Vec<(&Note, f64, f64)> = Vec::new();
        for (i, note) in notes.iter().enumerate() {
            let limit = notes
                .get(i + 1)
                .map_or(f64::INFINITY, |n| n.start + lead - EARLY);
            while next < strikes.len() && strikes[next].time < note.start + lead - EARLY {
                next += 1;
            }
            if next < strikes.len() && strikes[next].time < limit {
                // A key cannot be down twice: the note ends with the next.
                let off = notes.get(i + 1).map_or(note.end, |n| note.end.min(n.start));
                struck.push((note, off, strikes[next].time));
                next += 1;
            }
        }
        for (i, &(note, off, strike)) in struck.iter().enumerate() {
            let again = struck
                .get(i + 1)
                .map_or(f64::INFINITY, |&(_, _, time)| time);
            match damper_down_after(&action, key, strike) {
                Some(down) if down < again => {
                    report.errors.push((off - note.start, down - lead - off));
                }
                _ => report.stayed_up += 1,
            }
        }
    }
    report
}

/// One line on a set of damper timing errors (seconds).
fn damper_line(label: &str, errors: &[f64]) -> String {
    let mut signed: Vec<f64> = errors.iter().map(|e| e * 1e3).collect();
    signed.sort_by(f64::total_cmp);
    let mut sizes: Vec<f64> = signed.iter().map(|e| e.abs()).collect();
    sizes.sort_by(f64::total_cmp);
    format!(
        "  damper down minus note-off, {label} ({} notes), ms: median {:+.3}, 5 % {:+.3}, 95 % {:+.3}; |error| 90 % {:.3}, 99 % {:.3}, max {:.3}; over 3 ms: {}",
        errors.len(),
        percentile(&signed, 0.5),
        percentile(&signed, 0.05),
        percentile(&signed, 0.95),
        percentile(&sizes, 0.9),
        percentile(&sizes, 0.99),
        percentile(&sizes, 1.0),
        sizes.iter().filter(|&&e| e > 3.0).count()
    )
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

#[test]
fn every_note_strikes_on_time_at_its_speed() {
    for shape in [
        AttackShape::Constant,
        AttackShape::Ramp,
        AttackShape::HalfSine,
    ] {
        let mut config = Config::default();
        config.touch.attack_shape = shape;
        let mut notes = Vec::new();
        for key in [24u8, 60, 100] {
            for (i, velocity) in [1u8, 20, 64, 100, 127].into_iter().enumerate() {
                // Four seconds apart: a pianissimo ramp is two seconds long.
                let start = 0.3 + 4.0 * i as f64;
                notes.push((key, velocity, start, start + 0.5));
            }
        }
        let midi = midi(&notes);
        let (time, speed) = assert_faithful(&midi, &config);
        println!(
            "{shape:?}: largest strike time error {:.4} ms, largest speed error {:.4} %",
            time * 1e3,
            speed * 100.0
        );
        // One strike per note also means: none from the hold or the release.
        let (output, action) = play(&midi, &config);
        for key in [24u8, 60, 100] {
            let strikes = strikes_of(&action, key);
            assert_eq!(strikes.len(), 5);
            for (strike, velocity) in strikes.iter().zip([1u8, 20, 64, 100, 127]) {
                let target = config.touch.hammer_velocity.eval(velocity as f64);
                assert!((strike.velocity / target - 1.0).abs() < 0.03);
            }
            assert_eq!(key_windows(&output, key).len(), 5);
        }
        assert!(output.lead_in_s >= config.touch.lead_in_s);
    }
}

#[test]
fn default_touch_lands_in_the_literature_ranges() {
    // Askenfelt and Jansson: about 1 m/s at piano and 5 m/s at fortissimo;
    // 20 to 40 ms from the start of the key motion to the impact at
    // fortissimo, over 80 to 100 ms at pianissimo; finger forces from the
    // 0.5 N threshold to tens of newtons.
    let config = Config::default();
    let template = Attack::new(&config.touch, 0.0);
    let mut measured = Vec::new();
    for key in [21u8, 60, 108] {
        let p = action::KeyParams::new(&config, key);
        for speed in [0.35, 1.0, 2.0, 5.0] {
            let rest = action::KeyState::rest();
            let wanted = p.let_off_speed_for(speed);
            let force = attack::solve_amplitude(&p, rest, 0, 0.0, &template, wanted);
            let trial =
                attack::try_attack(&p, rest, 0, 0.0, &template.with_amplitude(force), false);
            let (latency, reached) = trial.let_off.unwrap().strike.unwrap();
            println!(
                "key {key:3}: {speed:4.2} m/s needs {force:6.2} N, strikes after {:6.1} ms, key down after {:6.1} ms",
                latency * 1e3,
                trial.end * 1e3
            );
            assert!((reached / speed - 1.0).abs() < 1e-4);
            if key == 60 {
                measured.push((force, latency));
            }
        }
    }
    let [pianissimo, piano, _, fortissimo] = measured[..] else {
        panic!("four speeds");
    };
    assert!(pianissimo.0 > 0.5 && pianissimo.0 < 0.8 && pianissimo.1 > 0.1);
    assert!(piano.0 > 0.8 && piano.0 < 2.0 && piano.1 > 0.08 && piano.1 < 0.13);
    assert!(fortissimo.0 > 10.0 && fortissimo.0 < 50.0);
    assert!(
        fortissimo.1 > 0.018 && fortissimo.1 < 0.04,
        "{}",
        fortissimo.1
    );
}

#[test]
fn fast_repetition_strikes_every_note() {
    let config = Config::default();
    // Ten notes a second on one key.
    for velocity in [40u8, 64, 100, 127] {
        let notes: Vec<_> = (0..30)
            .map(|i| (60u8, velocity, 0.1 * i as f64, 0.1 * i as f64 + 0.06))
            .collect();
        let (time, speed) = assert_faithful(&midi(&notes), &config);
        println!(
            "10 Hz repetition at velocity {velocity}: time error up to {:.4} ms, speed error up to {:.5} %",
            time * 1e3,
            speed * 100.0
        );
    }
    // The same with changing loudness and held to the next note.
    let notes: Vec<_> = (0..30)
        .map(|i| {
            (
                72u8,
                [50u8, 90, 64][i % 3],
                0.1 * i as f64,
                0.1 * (i + 1) as f64,
            )
        })
        .collect();
    let (time, speed) = assert_faithful(&midi(&notes), &config);
    println!(
        "10 Hz repetition, mixed velocities, legato: time error up to {:.4} ms, speed error up to {:.5} %",
        time * 1e3,
        speed * 100.0
    );
}

#[test]
fn trill_on_two_keys_strikes_every_note() {
    let config = Config::default();
    // Fourteen notes a second, each held past the start of the next.
    let interval = 1.0 / 14.0;
    let notes: Vec<_> = (0..42)
        .map(|i| {
            let start = interval * i as f64;
            ([60u8, 62][i % 2], 60u8, start, start + 1.2 * interval)
        })
        .collect();
    let midi = midi(&notes);
    let (time, speed) = assert_faithful(&midi, &config);
    println!(
        "two-key trill at 14 notes/s: time error up to {:.4} ms, speed error up to {:.5} %",
        time * 1e3,
        speed * 100.0
    );
    // The two notes overlap: the damper of the first is still up when the
    // second is struck. The windows of each key do not overlap.
    let (output, action) = play(&midi, &config);
    let lift = &action.damper_lift[(60 - FIRST_KEY) as usize];
    assert!(lift.value_at(output.lead_in_s + interval) > 0.1);
    let down = damper_down_after(&action, 60, output.lead_in_s).unwrap() - output.lead_in_s;
    assert!(
        down > interval && down < 1.2 * interval + 0.005,
        "damper down at {down}"
    );
    let (low, high) = (key_windows(&output, 60), key_windows(&output, 62));
    for windows in [low, high] {
        assert_eq!(windows.len(), 21);
        assert!(
            windows
                .windows(2)
                .all(|pair| pair[0].end() <= pair[1].start())
        );
    }
}

#[test]
fn repetition_beyond_the_action_is_thinned_not_delayed() {
    let config = Config::default();
    // Twenty-five soft notes a second: no piano action repeats that fast.
    let period = 0.04;
    let notes: Vec<_> = (0..50)
        .map(|i| (60u8, 30u8, period * i as f64, period * i as f64 + 0.02))
        .collect();
    let midi = midi(&notes);
    let (output, action) = play(&midi, &config);
    let strikes = strikes_of(&action, 60);
    assert!(
        strikes.len() >= 15 && strikes.len() < 50,
        "{} strikes",
        strikes.len()
    );
    let target = config.touch.hammer_velocity.eval(30.0);
    for strike in &strikes {
        // Every strike has the right speed and belongs to a note that was
        // due less than three periods earlier: the lateness does not grow.
        assert!((strike.velocity / target - 1.0).abs() < 0.03);
        let time = strike.time - output.lead_in_s;
        let late = time - period * (time / period).floor();
        assert!(
            time > -1e-3 && time < 50.0 * period + 3.0 * period,
            "strike at {time}"
        );
        assert!(late >= 0.0);
    }
    let last = strikes.last().unwrap().time - output.lead_in_s;
    assert!(last > 45.0 * period, "last strike at {last}");
    // The strikes are spread over the whole run.
    assert!(
        strikes
            .windows(2)
            .all(|pair| pair[1].time - pair[0].time < 4.0 * period)
    );
}

#[test]
fn damper_lands_at_the_note_off() {
    // The default: a note-off marks the damper reaching the strings.
    let config = Config::default();
    assert_eq!(config.touch.release_reference, ReleaseReference::DamperDown);
    let velocities = [1u8, 20, 64, 100, 127];
    let durations = [0.15, 0.2718, 1.0];
    let mut notes = Vec::new();
    for key in [24u8, 60, 100] {
        for (i, velocity) in velocities.into_iter().enumerate() {
            for (j, duration) in durations.into_iter().enumerate() {
                // Not on the time grid of the action.
                let start = 0.5 + 2.000_037 * (3 * i + j) as f64;
                notes.push((key, velocity, start, start + duration));
            }
        }
    }
    let midi = midi(&notes);
    assert_faithful(&midi, &config);
    let (output, action) = play(&midi, &config);
    let lead = output.lead_in_s;
    let mut worst = 0.0f64;
    for &(key, velocity, start, end) in &notes {
        let lift = &action.damper_lift[(key - FIRST_KEY) as usize];
        assert_eq!(lift.value_at(lead + start), 1.0);
        let down = damper_down_after(&action, key, lead + start).unwrap() - lead;
        let error = down - end;
        worst = worst.max(error.abs());
        assert!(
            error.abs() < 3.0e-3,
            "key {key}, velocity {velocity}, {} ms long: damper down {} ms after the note-off",
            1e3 * (end - start),
            1e3 * error
        );
    }
    println!(
        "damper_down: the damper lands within {:.3} ms of the note-off for notes of 150 ms and more",
        1e3 * worst
    );

    // The lead by which the finger lets go comes from the action model.
    let mut calibrator = Calibrator::new(&config);
    for key in [24u8, 60, 100] {
        let lead = calibrator.release_lead(key, config.touch.hold_force_n);
        println!(
            "key {key}: the release begins {:.1} ms before the damper lands",
            1e3 * lead
        );
        assert!(lead > 0.05 && lead < 0.15, "key {key}: lead {lead}");
        // A softly held key starts to rise sooner once the force falls.
        assert!(calibrator.release_lead(key, 0.6) < lead);
    }
}

#[test]
fn repeated_notes_keep_their_damper_timing() {
    // Notes on one key that leave the damper time to land in between: at
    // 2.5 notes a second the key is back at rest before the next attack, at
    // 5 a second the next attack catches it on its way up, just after the
    // damper has landed. Either way every strike and every damper is on
    // time.
    let config = Config::default();
    // The periods keep the notes off the time grid of the action.
    for (period, length) in [(0.400_37, 0.2), (0.200_37, 0.12)] {
        let notes: Vec<_> = (0..12)
            .map(|i| {
                let start = period * i as f64;
                (60u8, [45u8, 64, 100][i % 3], start, start + length)
            })
            .collect();
        let midi = midi(&notes);
        assert_faithful(&midi, &config);
        let (output, action) = play(&midi, &config);
        let lead = output.lead_in_s;
        let mut worst = 0.0f64;
        for &(_, _, start, end) in &notes {
            let down = damper_down_after(&action, 60, lead + start).unwrap() - lead;
            worst = worst.max((down - end).abs());
        }
        println!(
            "{:.1} notes a second on one key: dampers within {:.3} ms of the note-offs",
            1.0 / period,
            1e3 * worst
        );
        assert!(worst < 3.0e-3, "damper off by {worst} s");
    }
}

#[test]
fn staccato_note_is_let_go_as_soon_as_its_key_has_landed() {
    // A 20 ms note is far shorter than the time a key needs to come back
    // up. The strike comes first: the key is let go the moment it is down,
    // as fast as the configuration allows, and the damper lands late.
    let config = Config::default();
    let fastest = config.touch.fast_release_s;
    for key in [24u8, 60, 100] {
        for velocity in [1u8, 20, 64, 100, 127] {
            let midi = midi(&[(key, velocity, 1.0, 1.02)]);
            assert_faithful(&midi, &config);
            let (output, action) = play(&midi, &config);
            let lead = output.lead_in_s;
            // The force is the attack and then straight down to zero.
            let window = key_windows(&output, key)[0];
            let [.., down, end] = window.samples[..] else {
                panic!("a window has more than two samples");
            };
            assert!(down.force > 0.5 && end.force == 0.0);
            assert!((end.t - down.t - fastest).abs() < 1e-9);
            let strike = strikes_of(&action, key)[0];
            assert!(down.t > strike.time && down.t < strike.time + 0.01);

            let lift = &action.damper_lift[(key - FIRST_KEY) as usize];
            assert_eq!(lift.value_at(lead + 1.0), 1.0);
            let late = damper_down_after(&action, key, lead + 1.0).unwrap() - lead - 1.02;
            println!(
                "20 ms note, key {key}, velocity {velocity:3}: damper down {:5.1} ms after the note-off",
                1e3 * late
            );
            assert!(
                late > 0.03 && late < 0.09,
                "damper down {late} s after the note-off"
            );
        }
    }
}

#[test]
fn notes_between_staccato_and_full_length_land_their_damper_when_they_can() {
    // From about 90 ms on (a little more for soft notes) a key can be back
    // up by the note-off, by letting go during the settle or right at the
    // landing with a slower release.
    let config = Config::default();
    for velocity in [20u8, 64, 110] {
        let mut previous = f64::NEG_INFINITY;
        for i in 0..14 {
            let duration = 0.02 + 0.01 * i as f64;
            let midi = midi(&[(60, velocity, 1.0, 1.0 + duration)]);
            assert_faithful(&midi, &config);
            let (output, action) = play(&midi, &config);
            let down = damper_down_after(&action, 60, output.lead_in_s + 1.0).unwrap()
                - output.lead_in_s
                - 1.0;
            // Never before the note-off by more than the tolerance, and
            // never later for a longer note.
            assert!(
                down > duration - 1e-3,
                "{duration} s note: damper down after {down} s"
            );
            assert!(down >= previous - 1e-4);
            if duration >= 0.12 {
                assert!(
                    (down - duration).abs() < 1e-3,
                    "{duration} s note: {down} s"
                );
            }
            previous = down;
        }
    }
}

#[test]
fn key_release_reference_starts_the_release_at_the_note_off() {
    // The behaviour before the release reference existed.
    let config = Config::from_toml_str("[touch]\nrelease_reference = \"key_release\"\n").unwrap();
    assert_eq!(config.touch.release_reference, ReleaseReference::KeyRelease);
    let release = config.touch.release_s;
    let midi = midi(&[(60, 64, 1.0, 1.02), (67, 64, 3.0, 4.0), (72, 5, 5.0, 5.5)]);
    assert_faithful(&midi, &config);
    let (output, action) = play(&midi, &config);
    let lead = output.lead_in_s;

    // The long notes: the hold lasts to the note-off, the release follows.
    for (key, off, hold) in [
        (67u8, 4.0, config.touch.hold_force_n as f32),
        (72, 5.5, 0.0),
    ] {
        let window = key_windows(&output, key)[0];
        let [.., held, end] = window.samples[..] else {
            panic!("a window has more than two samples");
        };
        assert!((held.t - (lead + off)).abs() < 1e-9);
        assert!((end.t - (lead + off + release)).abs() < 1e-9);
        assert_eq!(end.force, 0.0);
        if hold > 0.0 {
            assert_eq!(held.force, hold);
        } else {
            // A pianissimo note is held with its own peak force.
            assert!(held.force > 0.5 && held.force < 0.7);
        }
        let lift = &action.damper_lift[(key - FIRST_KEY) as usize];
        assert_eq!(lift.value_at(lead + off), 1.0);
    }
    // The damper follows by the release time and the rise of the key.
    let down = damper_down_after(&action, 67, lead + 3.0).unwrap() - lead - 4.0;
    println!(
        "key_release, held note: damper down {:.1} ms after the note-off",
        1e3 * down
    );
    assert!((down - 0.101).abs() < 2e-3, "{down}");
    // The 20 ms note: released once the force has settled after the attack.
    let window = key_windows(&output, 60)[0];
    let [.., held, end] = window.samples[..] else {
        panic!("a window has more than two samples");
    };
    assert!((end.t - held.t - release).abs() < 1e-9);
    assert!(held.t >= lead + 1.02);
    let down = damper_down_after(&action, 60, lead + 1.0).unwrap() - lead - 1.02;
    println!(
        "key_release, 20 ms note: damper down {:.1} ms after the note-off",
        1e3 * down
    );
    assert!((down - 0.1025).abs() < 2e-3, "{down}");
}

#[test]
fn pedal_controllers_reproduce() {
    let config = Config::default();
    let event = |pedal, time, value| PedalEvent { pedal, time, value };
    let mut midi = midi(&[(60, 64, 5.0, 7.0), (62, 64, 6.5, 7.0)]);
    midi.pedals = vec![
        event(Pedal::Sustain, 1.0, 127),
        event(Pedal::UnaCorda, 1.0, 127),
        event(Pedal::Sustain, 2.0, 0),
        event(Pedal::UnaCorda, 2.5, 0),
        event(Pedal::Sustain, 3.0, 55),
        event(Pedal::Sustain, 4.0, 0),
        event(Pedal::Sostenuto, 6.0, 127),
        event(Pedal::Sostenuto, 9.0, 0),
    ];
    let (output, action) = play(&midi, &config);
    let lead = output.lead_in_s;

    // What the configuration says a sustain controller value lifts.
    let expected_lift = |value: f64| {
        let pedals = &config.piano.pedals;
        let force = config.touch.pedals.sustain_force_n.eval(value);
        let position = action::pedal::target_position(&pedals.sustain, force);
        ((position - pedals.sustain_lift_start)
            / (pedals.sustain_lift_end - pedals.sustain_lift_start))
            .clamp(0.0, 1.0)
    };
    assert_eq!(expected_lift(127.0), 1.0);
    assert_eq!(expected_lift(0.0), 0.0);
    let half = expected_lift(55.0);
    assert!(half > 0.3 && half < 0.7, "half pedal lifts {half}");
    for key in [21u8, 60, 61, 108] {
        let lift = &action.damper_lift[(key - FIRST_KEY) as usize];
        assert_eq!(lift.value_at(lead + 0.9), 0.0);
        assert_eq!(lift.value_at(lead + 1.5), 1.0);
        assert_eq!(lift.value_at(lead + 2.5), 0.0);
        assert!(
            (lift.value_at(lead + 3.5) - half).abs() < 0.01,
            "{}",
            lift.value_at(lead + 3.5)
        );
        assert_eq!(lift.value_at(lead + 4.5), 0.0);
    }
    assert_eq!(action.una_corda.value_at(lead + 0.9), 0.0);
    assert_eq!(action.una_corda.value_at(lead + 1.5), 1.0);
    assert_eq!(action.una_corda.value_at(lead + 3.0), 0.0);
    // The sostenuto pedal holds the key that was down when it went down.
    let lift_of =
        |key: u8, time: f64| action.damper_lift[(key - FIRST_KEY) as usize].value_at(lead + time);
    assert_eq!(lift_of(60, 8.0), 1.0);
    assert_eq!(lift_of(62, 8.0), 0.0);
    assert_eq!(lift_of(64, 8.0), 0.0);
    assert_eq!(lift_of(60, 9.5), 0.0);
    assert_eq!(action.strikes.len(), 2);
}

#[test]
fn uncalibrated_notes_use_the_force_curve() {
    let mut config = Config::default();
    config.touch.calibrate = false;
    config.touch.peak_force_n = Curve::linear(&[(1.0, 1.0), (127.0, 13.6)]);
    let piece = midi(&[(60, 21, 1.0, 1.5), (60, 81, 3.0, 3.5)]);
    let (output, action) = play(&piece, &config);
    let windows = key_windows(&output, 60);
    let peak = |window: &PressWindow| window.samples.iter().map(|s| s.force).fold(0.0, f32::max);
    assert_eq!(peak(windows[0]), 3.0);
    assert_eq!(peak(windows[1]), 9.0);
    // The hammer speeds are whatever those forces give, not the targets:
    // the same as pressing the key by hand with that force.
    let p = action::KeyParams::new(&config, 60);
    let strikes = strikes_of(&action, 60);
    assert_eq!(strikes.len(), 2);
    for (strike, (force, on)) in strikes.iter().zip([(3.0f32, 1.0), (9.0, 3.0)]) {
        let rise = config.touch.attack_rise_s;
        let by_hand = PressWindow::new(
            Channel::Key(60),
            &[(0.2, 0.0), (0.2 + rise, force), (1.0, force), (1.02, 0.0)],
        );
        let (_, speed) = action::run_key(&p, &by_hand.samples).strikes()[0];
        assert!((strike.velocity / speed - 1.0).abs() < 1e-3);
        // The onset reference still holds: the strike is at the note-on.
        assert!((strike.time - output.lead_in_s - on).abs() < 1e-3);
    }
    let fast = config.touch.hammer_velocity.eval(81.0);
    assert!((strikes[1].velocity / fast - 1.0).abs() > 0.1);

    // The default curve is the calibration of a middle key, so without
    // calibration the hammer speeds stay near the targets.
    let mut config = Config::default();
    config.touch.calibrate = false;
    let velocities = [1u8, 20, 40, 64, 90, 110, 127];
    let notes: Vec<_> = velocities
        .iter()
        .enumerate()
        .map(|(i, &velocity)| (60u8, velocity, 1.0 + i as f64, 1.5 + i as f64))
        .collect();
    let (_, action) = play(&midi(&notes), &config);
    let strikes = strikes_of(&action, 60);
    assert_eq!(strikes.len(), velocities.len());
    for (strike, velocity) in strikes.iter().zip(velocities) {
        let target = config.touch.hammer_velocity.eval(velocity as f64);
        assert!(
            (strike.velocity / target - 1.0).abs() < 0.05,
            "velocity {velocity}: {} m/s for {target} m/s",
            strike.velocity
        );
    }
}

#[test]
fn key_start_reference_starts_the_force_at_the_note_on() {
    let mut config = Config::default();
    config.touch.onset_reference = OnsetReference::KeyStart;
    let midi = midi(&[(60, 64, 1.0, 1.5), (72, 127, 2.0, 2.01), (48, 1, 3.0, 3.2)]);
    let (output, action) = play(&midi, &config);
    assert_eq!(output.lead_in_s, config.touch.lead_in_s);
    for (key, velocity, on, least, most) in [
        (60u8, 64.0, 1.0, 0.04, 0.07),
        (72, 127.0, 2.0, 0.015, 0.03),
        (48, 1.0, 3.0, 0.15, 0.3),
    ] {
        let windows = key_windows(&output, key);
        assert_eq!(windows.len(), 1);
        assert!((windows[0].start() - (output.lead_in_s + on)).abs() < 1e-12);
        assert_eq!(windows[0].samples[0].force, 0.0);
        // The sound comes later, by the travel time of the action, even
        // when the note-off comes before the hammer arrives.
        let strikes = strikes_of(&action, key);
        assert_eq!(strikes.len(), 1);
        let delay = strikes[0].time - output.lead_in_s - on;
        assert!(delay > least && delay < most, "key {key}: delay {delay}");
        let target = config.touch.hammer_velocity.eval(velocity);
        assert!((strikes[0].velocity / target - 1.0).abs() < 0.03);
    }
}

#[test]
fn lead_in_shifts_everything_and_grows_when_needed() {
    // A note at MIDI time zero fits into the default lead-in.
    let config = Config::default();
    let midi = midi(&[(60, 64, 0.0, 0.5), (64, 1, 0.0, 0.5)]);
    let (output, action) = play(&midi, &config);
    assert_eq!(output.lead_in_s, config.touch.lead_in_s);
    assert_eq!(action.strikes.len(), 2);
    for strike in &action.strikes {
        assert!((strike.time - output.lead_in_s).abs() < 1e-3);
    }

    // Without a configured lead-in the converter makes the room it needs.
    let mut config = Config::default();
    config.touch.lead_in_s = 0.0;
    let (output, action) = play(&midi, &config);
    assert!(
        output.lead_in_s > 0.15 && output.lead_in_s < 0.3,
        "{}",
        output.lead_in_s
    );
    assert_eq!(action.strikes.len(), 2);
    for strike in &action.strikes {
        assert!((strike.time - output.lead_in_s).abs() < 1e-3);
    }
    let first = output.performance.windows[0].start();
    assert!((0.0..1e-9).contains(&first), "first force at {first}");

    // A custom lead-in is used as is when it is enough.
    config.touch.lead_in_s = 1.25;
    let (output, action) = play(&midi, &config);
    assert_eq!(output.lead_in_s, 1.25);
    assert!((action.strikes[0].time - 1.25).abs() < 1e-3);
    // Nothing to play is fine too.
    let (output, action) = play(&MidiPerformance::default(), &config);
    assert!(output.performance.windows.is_empty());
    assert!(action.strikes.is_empty());
}

#[test]
fn chords_and_legato_between_keys() {
    let config = Config::default();
    let mut notes = vec![
        // A chord across the keyboard, every note with its own loudness.
        (36u8, 90u8, 1.0, 2.0),
        (48, 30, 1.0, 2.0),
        (60, 64, 1.0, 2.0),
        (64, 110, 1.0, 2.0),
        (67, 5, 1.0, 2.0),
        (72, 127, 1.0, 2.0),
        (96, 50, 1.0, 2.0),
    ];
    // A legato line: every note is held into the next.
    for (i, key) in [60u8, 62, 64, 65, 67].into_iter().enumerate() {
        let start = 3.0 + 0.25 * i as f64;
        notes.push((key, 70, start, start + 0.35));
    }
    let midi = midi(&notes);
    assert_faithful(&midi, &config);
    let (output, action) = play(&midi, &config);
    // The chord sounds together although its keys start at different times.
    let chord: Vec<_> = action.strikes.iter().take(7).collect();
    let times: Vec<f64> = chord
        .iter()
        .map(|s| s.time - output.lead_in_s - 1.0)
        .collect();
    assert!(largest(&times) < 1e-3, "{times:?}");
    let starts: Vec<f64> = [36u8, 48, 67, 72]
        .iter()
        .map(|&key| key_windows(&output, key)[0].start())
        .collect();
    assert!(starts[2] < starts[1] && starts[1] < starts[0] && starts[0] < starts[3]);
    // In the legato line the dampers of neighbours overlap.
    let lift = |key: u8, time: f64| {
        action.damper_lift[(key - FIRST_KEY) as usize].value_at(output.lead_in_s + time)
    };
    assert_eq!(lift(62, 3.3), 1.0);
    assert_eq!(lift(64, 3.55), 1.0);
    assert_eq!(lift(62, 3.55), 1.0);
    assert_eq!(lift(62, 3.9), 0.0);
}

#[test]
fn untidy_midi_gives_a_valid_performance() {
    let config = Config::default();
    let midi = midi(&[
        // Overlapping notes on one key: each ends where the next begins.
        (60, 64, 1.0, 3.0),
        (60, 80, 1.5, 2.0),
        (60, 50, 2.4, 4.0),
        // The same note twice at the same instant.
        (62, 70, 1.0, 1.4),
        (62, 70, 1.0, 1.4),
        // Off the keyboard, without duration, out of order.
        (10, 64, 1.0, 2.0),
        (120, 64, 1.0, 2.0),
        (64, 64, 2.0, 2.0),
        (65, 64, 0.5, 0.7),
    ]);
    let (output, action) = play(&midi, &config);
    for key in FIRST_KEY..=LAST_KEY {
        let windows = key_windows(&output, key);
        assert!(
            windows
                .windows(2)
                .all(|pair| pair[0].end() <= pair[1].start())
        );
    }
    assert_eq!(strikes_of(&action, 60).len(), 3);
    assert_eq!(strikes_of(&action, 62).len(), 1);
    assert_eq!(strikes_of(&action, 65).len(), 1);
    assert_eq!(action.strikes.len(), 5);
    let on_time: Vec<f64> = strikes_of(&action, 60)
        .iter()
        .zip([1.0, 1.5, 2.4])
        .map(|(strike, on)| strike.time - output.lead_in_s - on)
        .collect();
    assert!(largest(&on_time) < 1e-3, "{on_time:?}");
    assert!(
        output
            .performance
            .windows
            .windows(2)
            .all(|pair| pair[0].start() <= pair[1].start())
    );
}

#[test]
fn a_second_note_on_a_returning_key_is_on_time_at_any_distance() {
    // The second note finds the key at rest, on its way up, or still down,
    // depending on the gap. None of that may show in the result.
    let config = Config::default();
    for (first, second) in [(47u8, 21u8), (64, 64), (100, 10), (5, 5)] {
        let (mut worst_time, mut worst_speed) = (0.0f64, 0.0f64);
        for i in 0..150 {
            let gap = 0.02 + 0.004 * i as f64;
            let midi = midi(&[(58, first, 0.0, 0.414), (58, second, 0.414 + gap, 1.5)]);
            let (output, action) = play(&midi, &config);
            assert_eq!(action.strikes.len(), 2, "gap {gap}");
            let strike = action.strikes[1];
            let time = strike.time - output.lead_in_s - 0.414 - gap;
            let target = config.touch.hammer_velocity.eval(second as f64);
            worst_time = worst_time.max(time.abs());
            worst_speed = worst_speed.max((strike.velocity / target - 1.0).abs());
        }
        assert!(
            worst_time < 2.0e-4,
            "{first} then {second}: {} ms",
            worst_time * 1e3
        );
        assert!(
            worst_speed < 1.0e-3,
            "{first} then {second}: {} %",
            worst_speed * 100.0
        );
    }
}

/// A dense piece from a fixed pseudo-random sequence: `count` notes at 33
/// notes a second with the sustain pedal changed every half second.
fn dense_piece(count: usize) -> MidiPerformance {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut random = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as f64 / (1u64 << 31) as f64
    };
    let mut notes = Vec::with_capacity(count);
    let mut time = 0.0;
    for _ in 0..count {
        time += 0.001 + 0.059 * random();
        notes.push(Note {
            key: 30 + (60.0 * random()) as u8,
            velocity: 15 + (100.0 * random()) as u8,
            start: time,
            end: time + 0.05 + 0.5 * random(),
        });
    }
    let pedals = (0..(2.0 * time) as usize)
        .map(|i| PedalEvent {
            pedal: Pedal::Sustain,
            time: 0.5 * i as f64,
            value: if i % 2 == 0 { 100 } else { 20 },
        })
        .collect();
    MidiPerformance { notes, pedals }
}

#[test]
fn dense_piece_converts_quickly_and_faithfully() {
    // Five minutes at 33 notes a second. Unoptimized builds get a shorter
    // piece and no stopwatch.
    let count = if cfg!(debug_assertions) {
        1_000
    } else {
        10_000
    };
    let midi = dense_piece(count);
    let config = Config::default();
    let clock = std::time::Instant::now();
    let output = performance_from_midi(&midi, &config).unwrap();
    let seconds = clock.elapsed().as_secs_f64();
    let samples: usize = output
        .performance
        .windows
        .iter()
        .map(|w| w.samples.len())
        .sum();
    println!(
        "{count} notes over {:.0} s converted in {seconds:.3} s: {} windows, {samples} force samples",
        midi.duration(),
        output.performance.windows.len()
    );
    if !cfg!(debug_assertions) {
        assert!(seconds < 5.0, "conversion took {seconds} s");
    }
    assert_eq!(output, performance_from_midi(&midi, &config).unwrap());
    output.performance.validate().unwrap();

    // Random notes fall on keys that are still down or have just been
    // played, more often than in music. Those notes are late, and a few
    // cannot be played at all. The rest must be exact.
    let action = action::simulate(&output.performance, &config).unwrap();
    let report = compare(&midi, &output, &action, &config);
    let late: Vec<f64> = report
        .time_errors
        .iter()
        .copied()
        .filter(|error| error.abs() > 1e-3)
        .collect();
    println!(
        "struck {} of {} notes; {} more than 1 ms late, at most {:.1} ms; largest speed error {:.4} %",
        report.struck,
        report.notes,
        late.len(),
        1e3 * largest(&late),
        100.0 * largest(&report.speed_errors)
    );
    assert_eq!(report.extra_strikes, 0);
    assert!(report.struck as f64 >= 0.99 * report.notes as f64);
    assert!(largest(&report.speed_errors) < 0.03);
    assert!(late.iter().all(|&error| error > 0.0));
    // A key is back in time for any note that comes a quarter of a second
    // after the one before.
    for (error, since) in report.time_errors.iter().zip(&report.since_previous) {
        assert!(
            error.abs() < 1e-3 || *since < 0.25,
            "{} ms off, {since} s after the note before",
            error * 1e3
        );
    }
}

/// Repetition on one key against rate and loudness: `cargo test --release
/// repetition_rate_table -- --ignored --nocapture`.
#[test]
#[ignore]
fn repetition_rate_table() {
    let config = Config::default();
    for velocity in [10u8, 40, 64, 100, 127] {
        for rate in [4.0f64, 6.0, 8.0, 10.0, 11.0, 12.0, 13.0, 14.0, 16.0, 20.0] {
            let period = 1.0 / rate;
            let notes: Vec<_> = (0..20)
                .map(|i| (60u8, velocity, i as f64 * period, (i as f64 + 0.6) * period))
                .collect();
            let midi = midi(&notes);
            let (output, action) = play(&midi, &config);
            let report = compare(&midi, &output, &action, &config);
            let peak = key_windows(&output, 60)
                .iter()
                .flat_map(|w| w.samples.iter())
                .map(|s| s.force)
                .fold(0.0, f32::max);
            println!(
                "velocity {velocity:3}, {rate:4.1} Hz: {:2}/20 struck, time error up to {:7.2} ms, speed error up to {:.4} %, peak force {peak:5.1} N",
                report.struck,
                1e3 * largest(&report.time_errors),
                100.0 * largest(&report.speed_errors),
            );
        }
    }
}

/// Statistics over real MIDI files: `ST_MIDI_DIR=/path cargo test --release
/// midi_directory_statistics -- --ignored --nocapture`.
#[test]
#[ignore]
fn midi_directory_statistics() {
    let Ok(directory) = std::env::var("ST_MIDI_DIR") else {
        println!("set ST_MIDI_DIR to a directory of MIDI files");
        return;
    };
    let config = Config::default();
    let mut paths: Vec<_> = std::fs::read_dir(&directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "mid" || e == "midi"))
        .collect();
    paths.sort();
    for path in paths {
        let midi = MidiPerformance::from_file(&path).unwrap();
        let clock = std::time::Instant::now();
        let output = performance_from_midi(&midi, &config).unwrap();
        let convert = clock.elapsed().as_secs_f64();
        let clock = std::time::Instant::now();
        let action = action::simulate(&output.performance, &config).unwrap();
        let simulate = clock.elapsed().as_secs_f64();
        let report = compare(&midi, &output, &action, &config);
        let mut times: Vec<f64> = report.time_errors.iter().map(|e| e.abs() * 1e3).collect();
        times.sort_by(f64::total_cmp);
        let mut speeds: Vec<f64> = report
            .speed_errors
            .iter()
            .map(|e| e.abs() * 100.0)
            .collect();
        speeds.sort_by(f64::total_cmp);
        let samples: usize = output
            .performance
            .windows
            .iter()
            .map(|w| w.samples.len())
            .sum();
        let breakpoints: usize = action.damper_lift.iter().map(|l| l.len()).sum();
        println!("{}", path.file_name().unwrap().to_string_lossy());
        println!(
            "  {:.1} s, {} notes, {} pedal events, lead-in {:.3} s",
            midi.duration(),
            midi.notes.len(),
            midi.pedals.len(),
            output.lead_in_s
        );
        println!(
            "  struck {}/{} ({:.3} %), strikes without a note {}, keybed impacts {}",
            report.struck,
            report.notes,
            100.0 * report.struck as f64 / report.notes.max(1) as f64,
            report.extra_strikes,
            action.impacts.len()
        );
        println!(
            "  |strike time error| ms: median {:.4}, 90 % {:.4}, 99 % {:.4}, 99.9 % {:.4}, max {:.4}; over 1 ms: {}",
            percentile(&times, 0.5),
            percentile(&times, 0.9),
            percentile(&times, 0.99),
            percentile(&times, 0.999),
            percentile(&times, 1.0),
            times.iter().filter(|&&t| t > 1.0).count()
        );
        println!(
            "  |speed error| %: median {:.4}, 90 % {:.4}, 99 % {:.4}, 99.9 % {:.4}, max {:.4}; over 3 %: {}",
            percentile(&speeds, 0.5),
            percentile(&speeds, 0.9),
            percentile(&speeds, 0.99),
            percentile(&speeds, 0.999),
            percentile(&speeds, 1.0),
            speeds.iter().filter(|&&s| s > 3.0).count()
        );
        println!(
            "  conversion {:.3} s, {} windows, {} force samples; action {:.3} s, {} damper breakpoints, end {:.2} s",
            convert,
            output.performance.windows.len(),
            samples,
            simulate,
            breakpoints,
            action.end_time
        );
        let dampers = compare_dampers(&midi, &output, &config);
        let mut lengths: Vec<f64> = dampers
            .errors
            .iter()
            .map(|&(length, _)| length * 1e3)
            .collect();
        lengths.sort_by(f64::total_cmp);
        println!(
            "  note lengths, ms: 5 % {:.1}, 25 % {:.1}, median {:.1}, 75 % {:.1}, 95 % {:.1}",
            percentile(&lengths, 0.05),
            percentile(&lengths, 0.25),
            percentile(&lengths, 0.5),
            percentile(&lengths, 0.75),
            percentile(&lengths, 0.95)
        );
        let all: Vec<f64> = dampers.errors.iter().map(|&(_, error)| error).collect();
        let long: Vec<f64> = dampers
            .errors
            .iter()
            .filter(|&&(length, _)| length >= 0.15)
            .map(|&(_, error)| error)
            .collect();
        let short: Vec<f64> = dampers
            .errors
            .iter()
            .filter(|&&(length, _)| length < 0.15)
            .map(|&(_, error)| error)
            .collect();
        println!("{}", damper_line("all notes", &all));
        println!("{}", damper_line("150 ms and longer", &long));
        println!("{}", damper_line("shorter than 150 ms", &short));
        println!(
            "  key struck again before the damper was down: {} notes",
            dampers.stayed_up
        );
        // The same with the release at the note-off, for comparison.
        let mut at_note_off = config.clone();
        at_note_off.touch.release_reference = ReleaseReference::KeyRelease;
        let output = performance_from_midi(&midi, &at_note_off).unwrap();
        let dampers = compare_dampers(&midi, &output, &at_note_off);
        let all: Vec<f64> = dampers.errors.iter().map(|&(_, error)| error).collect();
        println!("{}", damper_line("all notes, key_release", &all));
        println!(
            "  key struck again before the damper was down, key_release: {} notes",
            dampers.stayed_up
        );
    }
}
