//! Tests of the action model against the behaviour of a real action.
//!
//! The reference figures are those of Askenfelt and Jansson, "From touch to
//! string vibrations" (1990, 1991): hammer speeds of about 1 m/s at piano and
//! 5 m/s at fortissimo, 20 to 40 ms from the start of the key motion to the
//! hammer impact at fortissimo and more than 80 to 100 ms at pianissimo.

use super::*;
use crate::input::{LAST_KEY, PressWindow};

fn key_window(key: u8, samples: &[(f64, f32)]) -> PressWindow {
    PressWindow::new(Channel::Key(key), samples)
}

fn pedal_window(pedal: Pedal, samples: &[(f64, f32)]) -> PressWindow {
    PressWindow::new(Channel::Pedal(pedal), samples)
}

/// A pressed note: the force rises over 5 ms, stays until `end` and is let
/// go over 20 ms.
fn note(key: u8, start: f64, force: f32, end: f64) -> PressWindow {
    key_window(
        key,
        &[
            (start, 0.0),
            (start + 0.005, force),
            (end, force),
            (end + 0.02, 0.0),
        ],
    )
}

/// A pedal pushed with `force` from `start` to `end`, with 20 ms ramps.
fn pedal_press(pedal: Pedal, start: f64, force: f32, end: f64) -> PressWindow {
    pedal_window(
        pedal,
        &[
            (start, 0.0),
            (start + 0.02, force),
            (end, force),
            (end + 0.02, 0.0),
        ],
    )
}

fn run_with(windows: Vec<PressWindow>, config: &Config) -> ActionOutput {
    simulate(&Performance::new(windows).unwrap(), config).unwrap()
}

fn run(windows: Vec<PressWindow>) -> ActionOutput {
    run_with(windows, &Config::default())
}

fn lift_of(output: &ActionOutput, key: u8) -> &Envelope {
    &output.damper_lift[(key - FIRST_KEY) as usize]
}

/// The state of a key after every step of a run from rest.
fn trajectory(p: &KeyParams, samples: &[(f64, f32)]) -> Vec<(f64, KeyState, StepEvents)> {
    let window = key_window(p.key, samples);
    let mut state = KeyState::rest();
    let mut track = ForceTrack::single(&window.samples);
    let start = (window.start() / p.dt).floor() as i64;
    let mut out = Vec::new();
    drive_key(
        p,
        &mut state,
        &mut track,
        start,
        None,
        |n, state, events| {
            out.push((n as f64 * p.dt, *state, *events));
        },
    );
    out
}

/// Time from the start of the force to the strike, and hammer speed, for a
/// press with a 5 ms rise to `force`.
fn strike_of(p: &KeyParams, force: f32) -> Option<(f64, f64)> {
    let window = note(p.key, 0.1, force, 3.0);
    let strikes = run_key(p, &window.samples).strikes();
    assert!(strikes.len() <= 1);
    strikes.first().map(|&(time, speed)| (time - 0.1, speed))
}

#[test]
fn force_below_the_down_weight_moves_nothing() {
    let config = Config::default();
    let down_weight = config.piano.action.down_weight_n as f32;
    let output = run(vec![note(60, 0.1, down_weight - 0.01, 2.0)]);
    assert!(output.strikes.is_empty());
    assert!(output.impacts.is_empty());
    assert_eq!(output.damper_lift.len(), KEY_COUNT);
    assert!(
        output
            .damper_lift
            .iter()
            .all(|lift| lift.max_value() == 0.0)
    );
    // Just above the down-weight the key does go down.
    let output = run(vec![note(60, 0.1, down_weight + 0.01, 3.0)]);
    assert!(lift_of(&output, 60).max_value() > 0.99);
}

#[test]
fn slow_weak_press_lifts_the_damper_without_a_strike() {
    // 0.02 N above the down-weight: the key takes most of a second to go
    // down and the hammer leaves too slowly to cross the let-off gap.
    let p = KeyParams::new(&Config::default(), 60);
    let window = note(60, 0.1, 0.52, 3.0);
    let run_one = run_key(&p, &window.samples);
    assert_eq!(run_one.let_offs.len(), 1);
    let let_off = run_one.let_offs[0];
    assert!(let_off.strike.is_none());
    assert!(let_off.hammer_speed > 0.0 && let_off.hammer_speed < 0.2);
    assert!(
        let_off.time - 0.1 > 0.4,
        "let-off after {} s",
        let_off.time - 0.1
    );

    let output = run(vec![window]);
    assert!(output.strikes.is_empty());
    let lift = lift_of(&output, 60);
    assert_eq!(lift.value_at(0.1), 0.0);
    assert!((lift.value_at(2.5) - 1.0).abs() < 1e-9);
    assert_eq!(lift.value_at(output.end_time), 0.0);
}

#[test]
fn hammer_speed_rises_and_latency_falls_with_force() {
    let config = Config::default();
    let forces = [0.6f32, 0.8, 1.2, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 45.0];
    for key in [21u8, 60, 108] {
        let p = KeyParams::new(&config, key);
        let mut previous: Option<(f64, f64)> = None;
        for &force in &forces {
            let (latency, speed) = strike_of(&p, force).expect("a strike");
            println!(
                "key {key:3}: {force:5.1} N -> {speed:5.2} m/s after {:6.1} ms",
                latency * 1e3
            );
            if let Some((last_latency, last_speed)) = previous {
                assert!(speed > last_speed, "key {key}, {force} N: speed not rising");
                assert!(
                    latency < last_latency,
                    "key {key}, {force} N: latency not falling"
                );
            }
            previous = Some((latency, speed));
        }
    }

    // Middle C against the literature.
    let p = KeyParams::new(&config, 60);
    // Pianissimo: a force barely above the 0.5 N threshold, a long travel.
    let (latency, speed) = strike_of(&p, 0.6).unwrap();
    assert!(speed > 0.2 && speed < 0.5, "pp speed {speed}");
    assert!(latency > 0.1, "pp latency {latency}");
    // Piano: about 1 m/s.
    let (latency, speed) = strike_of(&p, 1.2).unwrap();
    assert!(speed > 0.8 && speed < 1.2, "p speed {speed}");
    assert!(latency > 0.08 && latency < 0.16, "p latency {latency}");
    // Fortissimo: about 5 m/s with tens of newtons, in 20 to 40 ms.
    let (latency, speed) = strike_of(&p, 20.0).unwrap();
    assert!(speed > 4.5 && speed < 6.0, "ff speed {speed}");
    assert!(latency > 0.018 && latency < 0.04, "ff latency {latency}");
}

#[test]
fn hammer_energy_is_bounded_by_the_work_of_the_finger() {
    let config = Config::default();
    for key in [21u8, 60, 108] {
        let p = KeyParams::new(&config, key);
        // A share of the kinetic energy at let-off is the hammer's.
        let share = (p.engaged_mass - p.key_mass) / p.engaged_mass;
        let mut traces: Vec<Vec<(f64, f32)>> = Vec::new();
        for force in [0.6f32, 1.0, 2.0, 5.0, 12.0, 30.0, 60.0] {
            // Pressed touch: rise, then constant.
            traces.push(vec![(0.1, 0.0), (0.104, force), (1.5, force), (1.52, 0.0)]);
            // A steady ramp.
            traces.push(vec![(0.1, 0.0), (0.6, 10.0 * force), (0.62, 0.0)]);
            // Struck touch: a short pulse, then the key coasts.
            let pulse: Vec<(f64, f32)> = (0..=16)
                .map(|i| {
                    let phase = i as f64 / 16.0;
                    let value = 8.0 * force as f64 * (std::f64::consts::PI * phase).sin();
                    (0.1 + 0.008 * phase, value.max(0.0) as f32)
                })
                .collect();
            traces.push(pulse);
        }
        let mut thrown = 0;
        for samples in &traces {
            let steps = trajectory(&p, samples);
            for pair in steps.windows(2) {
                let ((_, before, _), (_, after, events)) = (pair[0], pair[1]);
                let Some(let_off) = events.let_off else {
                    continue;
                };
                thrown += 1;
                let hammer_energy = 0.5 * p.hammer_mass * let_off.hammer_speed.powi(2);
                assert!(
                    hammer_energy <= after.finger_work,
                    "key {key}: hammer has {hammer_energy} J, finger gave {} J",
                    after.finger_work
                );
                // The key went down in one motion, so the balance is exact:
                // the finger's work up to the let-off point, less what went
                // into moving the action against the down-weight, is kinetic
                // energy, and the hammer holds its share of it.
                let part = (p.let_off_x - before.x) / (after.x - before.x);
                let work = before.finger_work + part * (after.finger_work - before.finger_work);
                let expected = share * (work - p.down_weight * p.let_off_x);
                assert!(
                    (hammer_energy - expected).abs() <= 2e-3 * expected + 1e-9,
                    "key {key}: hammer energy {hammer_energy} J, expected {expected} J"
                );
            }
        }
        assert!(thrown >= 18, "only {thrown} presses threw the hammer");
    }
}

#[test]
fn splitting_a_window_changes_nothing() {
    let whole = vec![
        key_window(
            60,
            &[
                (1.000, 0.0),
                (1.004, 6.0),
                (1.035, 6.0),
                (1.045, 1.0),
                (2.500, 1.0),
                (2.520, 0.0),
            ],
        ),
        pedal_window(
            Pedal::Sustain,
            &[(0.9, 0.0), (1.0, 30.0), (4.0, 30.0), (4.2, 0.0)],
        ),
        note(64, 1.2, 12.0, 1.9),
    ];
    let split = vec![
        key_window(60, &[(1.000, 0.0), (1.004, 6.0)]),
        key_window(60, &[(1.004, 6.0), (1.035, 6.0), (1.045, 1.0)]),
        key_window(60, &[(1.045, 1.0), (2.500, 1.0)]),
        key_window(60, &[(2.500, 1.0), (2.520, 0.0)]),
        pedal_window(Pedal::Sustain, &[(0.9, 0.0), (1.0, 30.0), (4.0, 30.0)]),
        pedal_window(Pedal::Sustain, &[(4.0, 30.0), (4.2, 0.0)]),
        note(64, 1.2, 12.0, 1.9),
    ];
    let a = run(whole);
    let b = run(split);
    assert_eq!(a.strikes.len(), 2);
    assert_eq!(a, b);
}

#[test]
fn repetition_needs_the_key_to_rise_past_the_reset_point() {
    let p = KeyParams::new(&Config::default(), 60);
    // First press, let go at 0.2 s; a second press starting at `again`.
    let presses = |again: f64| {
        vec![
            (0.1, 0.0),
            (0.105, 5.0),
            (0.2, 5.0),
            (0.205, 0.0),
            (again, 0.0),
            (again + 0.005, 5.0),
            (again + 0.2, 5.0),
            (again + 0.22, 0.0),
        ]
    };
    let state_at = |samples: &[(f64, f32)], time: f64| {
        trajectory(&p, samples)
            .iter()
            .find(|(t, _, _)| *t >= time)
            .map(|(_, state, _)| *state)
            .unwrap()
    };

    // 100 ms after the release the key is above the reset point and has
    // picked the hammer up again: the second press throws it.
    let late = presses(0.305);
    let state = state_at(&late, 0.305);
    assert!(state.x < p.reset_x && state.x > 0.0 && state.engaged);
    let output = run(vec![key_window(60, &late)]);
    assert_eq!(output.strikes.len(), 2);
    assert!(output.strikes[1].time > 0.305);
    // Both throws together took less energy than the finger put in.
    let steps = trajectory(&p, &late);
    let thrown: f64 = steps
        .iter()
        .filter_map(|(_, _, events)| events.let_off)
        .map(|let_off| 0.5 * p.hammer_mass * let_off.hammer_speed.powi(2))
        .sum();
    let work = steps.last().unwrap().1.finger_work;
    assert!(
        thrown > 0.0 && thrown < work,
        "hammer {thrown} J, finger {work} J"
    );

    // 30 ms after the release the key has left the keybed but is still
    // below the reset point: the second press finds no hammer to throw.
    let early = presses(0.235);
    let state = state_at(&early, 0.235);
    assert!(state.x > p.reset_x && state.x < p.rearm_x && !state.engaged);
    let output = run(vec![key_window(60, &early)]);
    assert_eq!(output.strikes.len(), 1);
    // The key still lands on the keybed a second time.
    assert_eq!(output.impacts.len(), 2);
}

#[test]
fn damper_follows_the_key_and_returns() {
    let output = run(vec![note(60, 0.5, 3.0, 1.5)]);
    assert_eq!(output.damper_lift.len(), KEY_COUNT);
    let lift = lift_of(&output, 60);
    assert_eq!(lift.value_at(0.4), 0.0);
    assert!((lift.value_at(1.0) - 1.0).abs() < 1e-9);
    assert!((lift.value_at(1.5) - 1.0).abs() < 1e-9);
    // Let go over 20 ms from 1.5 s; the key takes about 0.1 s to rise.
    let down = lift.times[lift.values.iter().rposition(|&v| v > 0.0).unwrap() + 1];
    println!(
        "after the force is gone: damper down after {:.1} ms, key at rest after {:.1} ms",
        (down - 1.52) * 1e3,
        (output.end_time - 1.52) * 1e3
    );
    assert!(down > 1.52 && down < 1.65, "damper down at {down}");
    assert_eq!(lift.value_at(1.75), 0.0);
    assert_eq!(*lift.values.last().unwrap(), 0.0);
    assert!(lift.values.iter().all(|&v| (0.0..=1.0).contains(&v)));
    assert!(lift.times.windows(2).all(|pair| pair[1] > pair[0]));
    // No other damper moved.
    for key in (FIRST_KEY..=LAST_KEY).filter(|&key| key != 60) {
        assert!(lift_of(&output, key).is_empty());
    }
}

#[test]
fn sustain_pedal_lifts_every_damper_until_released() {
    let full = Config::default().piano.pedals.sustain.full_force_n as f32 + 5.0;
    let output = run(vec![
        pedal_press(Pedal::Sustain, 1.0, full, 3.0),
        note(60, 1.2, 3.0, 1.6),
    ]);
    assert_eq!(output.damper_lift.len(), KEY_COUNT);
    for key in FIRST_KEY..=LAST_KEY {
        let lift = lift_of(&output, key);
        assert_eq!(lift.value_at(0.9), 0.0, "key {key}");
        for time in [1.3, 1.7, 2.0, 2.5, 3.0] {
            assert!(
                (lift.value_at(time) - 1.0).abs() < 1e-9,
                "key {key} at {time}"
            );
        }
        assert_eq!(lift.value_at(3.5), 0.0, "key {key}");
    }
    assert!(output.end_time > 3.02 && output.end_time < 3.5);
}

#[test]
fn half_pedal_gives_partial_lift() {
    let config = Config::default();
    let pedals = &config.piano.pedals;
    // The force that holds the pedal halfway through the lifting range.
    let position = 0.5 * (pedals.sustain_lift_start + pedals.sustain_lift_end);
    let mechanics = &pedals.sustain;
    let force =
        mechanics.rest_force_n + position * (mechanics.full_force_n - mechanics.rest_force_n);
    let output = run(vec![pedal_press(Pedal::Sustain, 1.0, force as f32, 3.0)]);
    for key in [21u8, 60, 108] {
        let lift = lift_of(&output, key);
        assert!(
            (lift.value_at(2.0) - 0.5).abs() < 0.01,
            "key {key}: {}",
            lift.value_at(2.0)
        );
        assert_eq!(lift.value_at(3.5), 0.0);
    }
    // Inside the free play of the pedal nothing lifts.
    let force = mechanics.rest_force_n
        + 0.5 * pedals.sustain_lift_start * (mechanics.full_force_n - mechanics.rest_force_n);
    let output = run(vec![pedal_press(Pedal::Sustain, 1.0, force as f32, 3.0)]);
    assert!(
        output
            .damper_lift
            .iter()
            .all(|lift| lift.max_value() == 0.0)
    );
}

#[test]
fn sostenuto_latches_only_the_keys_held_when_it_engages() {
    let full = Config::default().piano.pedals.sostenuto.full_force_n as f32 + 5.0;
    let output = run(vec![
        // Down when the pedal engages.
        note(60, 0.5, 3.0, 2.0),
        pedal_press(Pedal::Sostenuto, 1.0, full, 4.0),
        // Pressed after the pedal.
        note(64, 1.5, 3.0, 2.0),
        // Released before the pedal.
        note(67, 0.2, 3.0, 0.6),
    ]);
    let (held, later, earlier, untouched) = (
        lift_of(&output, 60),
        lift_of(&output, 64),
        lift_of(&output, 67),
        lift_of(&output, 62),
    );
    // While the keys are down both dampers are up.
    assert!((held.value_at(1.8) - 1.0).abs() < 1e-9);
    assert!((later.value_at(1.8) - 1.0).abs() < 1e-9);
    // After both keys are released only the latched damper stays up.
    for time in [2.5, 3.0, 3.9] {
        assert!((held.value_at(time) - 1.0).abs() < 1e-9, "at {time}");
        assert_eq!(later.value_at(time), 0.0, "at {time}");
        assert_eq!(earlier.value_at(time), 0.0, "at {time}");
        assert_eq!(untouched.value_at(time), 0.0, "at {time}");
    }
    // Letting the pedal go drops it.
    assert_eq!(held.value_at(4.5), 0.0);
    assert!(output.end_time > 4.0 && output.end_time < 4.5);
    assert!(untouched.is_empty());

    // The rod catches whatever is up, so with the sustain pedal down it
    // catches every damper.
    let output = run(vec![
        pedal_press(Pedal::Sustain, 0.5, full, 1.5),
        pedal_press(Pedal::Sostenuto, 1.0, full, 3.0),
    ]);
    for key in [21u8, 60, 108] {
        assert!((lift_of(&output, key).value_at(2.5) - 1.0).abs() < 1e-9);
        assert_eq!(lift_of(&output, key).value_at(3.5), 0.0);
    }
}

#[test]
fn una_corda_follows_its_pedal() {
    let config = Config::default();
    let mechanics = &config.piano.pedals.una_corda;
    let half = 0.5 * (mechanics.rest_force_n + mechanics.full_force_n);
    let output = run(vec![
        pedal_press(
            Pedal::UnaCorda,
            1.0,
            mechanics.full_force_n as f32 + 5.0,
            2.0,
        ),
        pedal_press(Pedal::UnaCorda, 3.0, half as f32, 4.0),
    ]);
    let shift = &output.una_corda;
    assert_eq!(shift.value_at(0.5), 0.0);
    assert!((shift.value_at(1.5) - 1.0).abs() < 1e-9);
    assert!(shift.value_at(2.5).abs() < 1e-9);
    assert!((shift.value_at(3.5) - 0.5).abs() < 1e-6);
    assert!(shift.value_at(4.5).abs() < 1e-9);
    // One time constant into the first push the pedal is on its way.
    let partway = shift.value_at(1.02 + mechanics.time_constant_s);
    assert!(partway > 0.3 && partway < 0.95, "{partway}");
    // The dampers do not care.
    assert!(output.damper_lift.iter().all(|lift| lift.is_empty()));
    assert!(output.strikes.is_empty());
}

#[test]
fn keybed_impacts_grow_with_key_speed() {
    let config = Config::default();
    let thump = &config.piano.action.thump;
    let forces = [0.8f32, 2.0, 5.0, 12.0, 30.0];
    let windows: Vec<PressWindow> = forces
        .iter()
        .enumerate()
        .map(|(i, &force)| note(60, 0.5 + i as f64, force, 1.0 + i as f64))
        .collect();
    let output = run(windows.clone());
    assert_eq!(output.impacts.len(), forces.len());
    assert!(
        output
            .impacts
            .windows(2)
            .all(|pair| pair[1].impulse > pair[0].impulse)
    );
    assert!(
        output
            .impacts
            .iter()
            .all(|impact| impact.key == 60 && impact.impulse > 0.0)
    );

    // The impulse is the momentum of the key at the landing times the
    // configured transfer, and the landing comes just after the strike.
    let p = KeyParams::new(&config, 60);
    let events = output.impacts.iter().zip(&output.strikes);
    for (window, (impact, strike)) in windows.iter().zip(events) {
        let landing = run_key(&p, &window.samples).landings[0];
        assert_eq!(impact.time, landing.time);
        assert!((impact.impulse - thump.transfer * p.key_mass * landing.speed).abs() < 1e-12);
        assert!(impact.time > strike.time - 0.002 && impact.time < strike.time + 0.01);
    }

    let mut silent = config.clone();
    silent.piano.action.thump.enabled = false;
    let quiet = run_with(windows, &silent);
    assert!(quiet.impacts.is_empty());
    assert_eq!(quiet.strikes, output.strikes);
}

#[test]
fn output_is_sorted_deterministic_and_ends_after_the_last_motion() {
    let full = 40.0f32;
    let windows = vec![
        note(72, 0.30, 9.0, 0.5),
        note(48, 0.31, 2.0, 2.4),
        note(60, 0.25, 0.9, 1.0),
        note(72, 0.90, 20.0, 1.3),
        note(36, 0.90, 4.0, 1.4),
        pedal_press(Pedal::Sustain, 0.6, full, 2.0),
        pedal_press(Pedal::UnaCorda, 0.1, full, 2.8),
    ];
    let performance = Performance::new(windows).unwrap();
    let config = Config::default();
    let output = simulate(&performance, &config).unwrap();
    assert_eq!(output, simulate(&performance, &config).unwrap());

    assert_eq!(output.strikes.len(), 5);
    assert_eq!(output.impacts.len(), 5);
    assert!(
        output
            .strikes
            .windows(2)
            .all(|pair| pair[0].time <= pair[1].time)
    );
    assert!(
        output
            .impacts
            .windows(2)
            .all(|pair| pair[0].time <= pair[1].time)
    );
    assert!(output.strikes.iter().all(|strike| strike.velocity > 0.0));

    // The last thing to move is the una corda pedal, let go from 2.8 s over
    // 20 ms and settling with its 15 ms time constant.
    assert!(
        output.end_time > 2.82 && output.end_time < 3.2,
        "{}",
        output.end_time
    );
    assert!(
        output
            .strikes
            .iter()
            .all(|strike| strike.time <= output.end_time)
    );
    assert!(
        output
            .impacts
            .iter()
            .all(|impact| impact.time <= output.end_time)
    );
    assert!(
        output
            .damper_lift
            .iter()
            .all(|lift| lift.last_time() <= output.end_time)
    );
    assert!(output.una_corda.last_time() <= output.end_time);

    // With only a key, the end is when that key is back at rest: let go from
    // 2.0 s over 20 ms, then about 0.14 s of travel.
    let output = run(vec![note(60, 0.5, 3.0, 2.0)]);
    assert!(
        output.end_time > 2.1 && output.end_time < 2.3,
        "{}",
        output.end_time
    );
    assert!(output.end_time >= lift_of(&output, 60).last_time());
    // An empty performance is fine.
    let output = run(vec![]);
    assert_eq!(output.damper_lift.len(), KEY_COUNT);
    assert_eq!(output.end_time, 0.0);
}

#[test]
fn envelopes_stay_sparse_over_a_long_performance() {
    // Ten minutes: 3000 notes on 30 keys, with the sustain pedal changed
    // once a second.
    let mut windows = Vec::new();
    for i in 0..3000 {
        let key = 40 + (i * 7 % 30) as u8;
        let start = 0.5 + i as f64 * 0.2;
        windows.push(note(key, start, 1.0 + (i % 9) as f32, start + 0.15));
    }
    for i in 0..600 {
        let start = 0.4 + i as f64;
        windows.push(pedal_press(Pedal::Sustain, start, 40.0, start + 0.7));
    }
    let output = run(windows);
    assert_eq!(output.strikes.len(), 3000);
    let breakpoints: usize = output.damper_lift.iter().map(|lift| lift.len()).sum();
    println!("{breakpoints} damper breakpoints for 3000 notes and 600 pedal changes");
    // Every damper follows the pedal: 88 dampers times 600 changes.
    let per_change = breakpoints as f64 / (88.0 * 600.0);
    assert!(
        per_change < 40.0,
        "{per_change} breakpoints per damper and pedal change"
    );
    assert!(breakpoints < 2_000_000);
    for lift in &output.damper_lift {
        assert!(lift.times.windows(2).all(|pair| pair[1] > pair[0]));
        assert!(lift.values.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }
}

#[test]
fn a_held_key_is_not_stepped_through() {
    let p = KeyParams::new(&Config::default(), 60);
    let samples = [
        (0.1, 0.0),
        (0.105, 5.0),
        (0.2, 5.0),
        (0.21, 1.0),
        (600.0, 1.0),
        (600.02, 0.0),
    ];
    let steps = trajectory(&p, &samples);
    // Ten minutes at 0.1 ms would be six million steps.
    assert!(steps.len() < 5000, "{} steps", steps.len());
    let (time, state, _) = steps.last().unwrap();
    assert!(state.is_at_rest());
    assert!(*time > 600.02 && *time < 600.3);
}

#[test]
fn halving_the_time_step_changes_little() {
    let coarse = Config::default();
    let mut fine = coarse.clone();
    fine.piano.action.time_step_s = 0.5 * coarse.piano.action.time_step_s;
    let (mut worst_speed, mut worst_time) = (0.0f64, 0.0f64);
    for key in [21u8, 60, 108] {
        for force in [0.6f32, 1.2, 5.0, 20.0, 45.0] {
            let window = note(key, 0.1, force, 1.0);
            let strike = |config: &Config| {
                run_key(&KeyParams::new(config, key), &window.samples).strikes()[0]
            };
            let ((t0, v0), (t1, v1)) = (strike(&coarse), strike(&fine));
            worst_speed = worst_speed.max((v1 / v0 - 1.0).abs());
            worst_time = worst_time.max((t1 - t0).abs());
        }
    }
    println!(
        "0.1 ms against 0.05 ms steps: hammer speed differs by up to {:.4} %, strike time by up to {:.4} ms",
        100.0 * worst_speed,
        1e3 * worst_time
    );
    assert!(worst_speed < 2e-3, "{worst_speed}");
    assert!(worst_time < 1e-4, "{worst_time}");
}
