//! Tests of the physics of the coupled scheme on small hand-built models.

use std::f64::consts::PI;

use crate::config::{Config, SolverConfig};
use crate::curve::Envelope;
use crate::stage::{ActionOutput, BoardModel, KeybedImpact, PianoModel};

use super::kernels::Simd;
use super::testing::*;
use super::{Simulation, simulate};

const RATE: f64 = 96_000.0;

fn solver() -> SolverConfig {
    SolverConfig::default()
}

/// One middle-C string (key 60) on `board`, with a default hammer.
fn one_string(board: BoardModel, spec: &StringSpec) -> PianoModel {
    let mut model = blank_model(board);
    add_key(
        &mut model,
        spec.key,
        vec![spec.build()],
        &HammerSpec::default(),
    );
    model
}

#[test]
fn free_mode_rings_at_its_frequency_and_decay() {
    // A string on a rigid bridge: its modes do not interact.
    let spec = StringSpec {
        f1: 440.0,
        n_modes: 4,
        decay: 3.0,
        decay_quadratic: 0.0,
        ..StringSpec::default()
    };
    let model = one_string(rigid_board(), &spec);
    let action = steady_action(1.0, 1.0);
    let mut sim = Simulation::with_rate(&model, &action, &solver(), RATE, 0.003).unwrap();
    let dt = sim.dt();
    let mode = 2; // third partial
    let omega = model.strings[0].modes[mode].omega;
    let sigma = model.strings[0].modes[mode].decay;
    let ringing = (omega * omega - sigma * sigma).sqrt();
    let exact = |t: f64| (-sigma * t).exp() * (ringing * t).cos();
    sim.set_string_mode(0, mode, exact(0.0), exact(-dt));

    let steps = 96_000;
    let mut samples = Vec::with_capacity(steps);
    let mut worst = 0.0f64;
    for n in 0..steps {
        let q = sim.string_mode(0, mode);
        worst = worst.max((q - exact(n as f64 * dt)).abs());
        samples.push(q);
        sim.step();
    }
    println!("free mode: largest deviation from the analytic solution {worst:.3e}");
    assert!(worst < 1e-9);

    // Frequency from the zero crossings, decay from the peaks.
    let mut crossings = Vec::new();
    for n in 1..steps {
        if samples[n - 1] < 0.0 && samples[n] >= 0.0 {
            let frac = -samples[n - 1] / (samples[n] - samples[n - 1]);
            crossings.push((n as f64 - 1.0 + frac) * dt);
        }
    }
    let periods = (crossings.len() - 1) as f64;
    let measured = 2.0 * PI * periods / (crossings[crossings.len() - 1] - crossings[0]);
    let mut peak_t = Vec::new();
    let mut peak_ln = Vec::new();
    for n in 1..steps - 1 {
        if samples[n] > samples[n - 1] && samples[n] >= samples[n + 1] && samples[n] > 0.0 {
            // Parabola through the three samples around the maximum.
            let (a, b, c) = (samples[n - 1], samples[n], samples[n + 1]);
            let offset = 0.5 * (a - c) / (a - 2.0 * b + c);
            peak_t.push((n as f64 + offset) * dt);
            peak_ln.push((b - 0.25 * (a - c) * offset).ln());
        }
    }
    let (slope, _) = fit_line(&peak_t, &peak_ln);
    println!(
        "free mode: frequency {:.6} Hz (model {:.6}), decay {:.6} 1/s (model {:.6})",
        measured / (2.0 * PI),
        ringing / (2.0 * PI),
        -slope,
        sigma
    );
    assert!((measured / ringing - 1.0).abs() < 1e-7);
    assert!((-slope / sigma - 1.0).abs() < 1e-5);
}

/// A string with many modes coupled to a light board with several modes.
fn coupled_model(string_decay: f64, board_decay: f64) -> PianoModel {
    let spec = StringSpec {
        decay: string_decay,
        decay_quadratic: 0.0,
        inharmonicity: 3.0e-4,
        ..StringSpec::default()
    };
    let board = board(
        &[
            (70.0, board_decay, 0.08),
            (181.0, board_decay, 0.11),
            (433.0, board_decay, 0.09),
            (1210.0, board_decay, 0.07),
            (3890.0, board_decay, 0.13),
        ],
        1,
    );
    one_string(board, &spec)
}

/// Set every string mode of the coupled model moving; the board starts at rest.
fn excite(sim: &mut Simulation<'_>, model: &PianoModel) {
    let mut rng = Rng(7);
    for n in 0..model.strings[0].modes.len() {
        let amp = 1e-4 / (n + 1) as f64;
        sim.set_string_mode(0, n, amp * rng.range(-1.0, 1.0), amp * rng.range(-1.0, 1.0));
    }
}

#[test]
fn energy_is_conserved_without_losses() {
    let model = coupled_model(0.0, 0.0);
    let action = steady_action(1.0, 2.0);
    let mut sim = Simulation::with_rate(&model, &action, &solver(), RATE, 0.003).unwrap();
    excite(&mut sim, &model);
    let start = sim.energy();
    assert!(start.strings > 0.0 && start.board == 0.0);
    let mut worst = 0.0f64;
    let mut board_share = 0.0f64;
    for _ in 0..144_000 {
        sim.step();
        let e = sim.energy();
        worst = worst.max((e.total() / start.total() - 1.0).abs());
        board_share = board_share.max(e.board / start.total());
    }
    println!(
        "lossless coupled string and board, 1.5 s: relative energy drift {worst:.3e}; \
         the board held up to {:.1} % of the energy",
        100.0 * board_share
    );
    assert!(worst < 1e-9);
    // Energy does move between the parts: the test is not trivially uncoupled.
    assert!(board_share > 0.01);
}

#[test]
fn energy_never_increases_with_losses() {
    let model = coupled_model(1.5, 40.0);
    let action = steady_action(1.0, 2.0);
    let mut sim = Simulation::with_rate(&model, &action, &solver(), RATE, 0.003).unwrap();
    excite(&mut sim, &model);
    sim.track_losses(true);
    let start = sim.energy().total();
    let mut previous = start;
    let mut worst_rise = 0.0f64;
    for _ in 0..96_000 {
        sim.step();
        let e = sim.energy().total();
        worst_rise = worst_rise.max((e - previous) / start);
        previous = e;
    }
    let lost = sim.audit().damping_loss;
    println!(
        "lossy coupled string and board, 1 s: energy {start:.3e} → {previous:.3e} J, largest \
         rise in one step {worst_rise:.1e} of the start, tracked loss closes the balance to {:.1e}",
        ((previous + lost) / start - 1.0).abs()
    );
    assert!(previous < 0.5 * start);
    assert!(worst_rise < 1e-14);
    assert!(((previous + lost) / start - 1.0).abs() < 1e-10);
}

#[test]
fn default_config_still_validates() {
    Config::default().validate().unwrap();
}

/// Key 60 with three identical strings on a rigid bridge, struck once.
fn struck_unison(velocity: f64, time: f64, lossless_strings: bool) -> (PianoModel, ActionOutput) {
    let spec = StringSpec {
        decay: if lossless_strings { 0.0 } else { 0.5 },
        decay_quadratic: if lossless_strings { 0.0 } else { 6.0e-9 },
        ..StringSpec::default()
    };
    let mut model = blank_model(rigid_board());
    add_key(
        &mut model,
        60,
        vec![spec.build(), spec.build(), spec.build()],
        &HammerSpec::default(),
    );
    let mut action = steady_action(1.0, 1.0);
    action.strikes.push(strike(60, time, velocity));
    (model, action)
}

#[test]
fn hammer_contact_is_plausible_and_balances_energy() {
    let velocity = 2.0;
    let (model, action) = struck_unison(velocity, 0.0012345, true);
    let mut sim = Simulation::with_rate(&model, &action, &solver(), RATE, 0.003).unwrap();
    let mut peak_felt = 0.0f64;
    for _ in 0..(0.02 * RATE) as usize {
        sim.step();
        peak_felt = peak_felt.max(sim.energy().hammers);
    }
    assert_eq!(sim.active_hammers(), 0, "the hammer has left");
    assert_eq!(sim.contact_solver_failures(), 0);
    let record = sim.strike_log()[0];
    let contact = record.contact_duration().unwrap();
    let rebound = record.rebound_velocity.unwrap();
    let energy = sim.energy();
    let audit = sim.audit();
    let hammer_mass = model.keys[39].hammer.mass;
    let hammer_loss = 0.5 * hammer_mass * (velocity * velocity - rebound * rebound);
    let residual = hammer_loss - energy.strings - energy.board - record.hysteresis_loss;
    println!(
        "middle C, 2 m/s: contact {:.3} ms, peak force {:.2} N, impulse {:.4} N·s, rebound {:.4} m/s;\n\
         hammer lost {:.6e} J = strings {:.6e} J + felt hysteresis {:.6e} J, residual {:.1e} of the hammer energy",
        1e3 * contact,
        record.peak_force,
        record.impulse,
        rebound,
        hammer_loss,
        energy.strings + energy.board,
        record.hysteresis_loss,
        residual / record.energy_in,
    );
    assert!(
        (1.0e-3..3.0e-3).contains(&contact),
        "contact time {contact}"
    );
    assert!((10.0..60.0).contains(&record.peak_force));
    assert!(rebound < 0.0 && -rebound < velocity, "rebound {rebound}");
    // Momentum: the impulse on the hammer is its change of momentum.
    assert!((record.impulse / (hammer_mass * (velocity - rebound)) - 1.0).abs() < 1e-9);
    assert!(record.hysteresis_loss > 0.0);
    assert!((record.energy_in / (0.5 * hammer_mass * velocity * velocity) - 1.0).abs() < 1e-12);
    assert!(residual.abs() < 1e-10 * record.energy_in);
    assert!(
        ((energy.total() + audit.hysteresis_loss + audit.hammer_removed) / audit.injected - 1.0)
            .abs()
            < 1e-10
    );
    // The felt did store energy on the way.
    assert!(peak_felt > 0.5 * record.energy_in);
    // All three strings got the same share.
    let shares: Vec<f64> = (0..3).map(|s| sim.string_energy(s)).collect();
    assert!((shares[0] / shares[2] - 1.0).abs() < 1e-9 && shares[0] > 0.0);
}

#[test]
fn hammer_contact_converges_with_the_time_step() {
    let run = |oversampling: u32| {
        let (model, action) = struck_unison(2.0, 0.0012345, true);
        let rate = 48_000.0 * oversampling as f64;
        let mut sim = Simulation::with_rate(&model, &action, &solver(), rate, 0.003).unwrap();
        sim.run((0.02 * rate) as u64);
        let record = sim.strike_log()[0];
        [
            record.rebound_velocity.unwrap(),
            record.peak_force,
            record.hysteresis_loss,
            sim.energy().strings,
        ]
    };
    let results: Vec<[f64; 4]> = [1, 2, 4, 8].into_iter().map(run).collect();
    for (name, i) in [
        ("rebound velocity", 0),
        ("peak force", 1),
        ("hysteresis loss", 2),
        ("string energy", 3),
    ] {
        let d: Vec<f64> = results
            .windows(2)
            .map(|w| (w[1][i] - w[0][i]).abs())
            .collect();
        println!(
            "{name}: {:.6e} at 384 kHz; change per halving of the step {:.2e}, {:.2e}, {:.2e} (relative {:.1e}, {:.1e}, {:.1e})",
            results[3][i],
            d[0],
            d[1],
            d[2],
            d[0] / results[3][i].abs(),
            d[1] / results[3][i].abs(),
            d[2] / results[3][i].abs(),
        );
        assert!(
            d[1] < 0.5 * d[0] && d[2] < 0.5 * d[1],
            "{name} does not converge: {d:?}"
        );
        assert!(
            d[0] < 0.01 * results[3][i].abs(),
            "{name} is far off at 48 kHz"
        );
    }
}

#[test]
fn strike_time_is_resolved_below_one_step() {
    // The force pulse moves by exactly the shift of the strike time, also
    // when the shift is a fraction of a step.
    let centre = |time: f64| {
        let (model, action) = struck_unison(2.0, time, true);
        let mut sim = Simulation::with_rate(&model, &action, &solver(), 48_000.0, 0.003).unwrap();
        let (mut moment, mut total) = (0.0, 0.0);
        for n in 0..960 {
            sim.step();
            let force = sim.hammer_force(60);
            moment += force * n as f64 / 48_000.0;
            total += force;
        }
        (
            moment / total,
            sim.strike_log()[0].rebound_velocity.unwrap(),
        )
    };
    let dt = 1.0 / 48_000.0;
    let (t0, v0) = centre(0.005);
    for fraction in [0.25, 0.5, 0.9, 1.7] {
        let (t, v) = centre(0.005 + fraction * dt);
        let shift = (t - t0) / dt;
        println!(
            "strike moved by {fraction} steps: force pulse moved by {shift:.4} steps, rebound changed by {:.1e}",
            (v - v0).abs()
        );
        assert!(
            (shift - fraction).abs() < 0.02,
            "shift {shift} for {fraction}"
        );
        assert!((v / v0 - 1.0).abs() < 2e-4);
    }
}

/// A heavy, well-damped board with a few modes and one source that radiates
/// the sum of the modal accelerations: stiff enough to leave the string's
/// partials where the model puts them, mobile enough to be heard.
fn listening_board() -> BoardModel {
    board(
        &[
            (150.0, 30.0, 50.0),
            (900.0, 100.0, 40.0),
            (3000.0, 300.0, 60.0),
            (7000.0, 500.0, 50.0),
        ],
        1,
    )
}

/// Render one strike on a single stiff string struck at an eighth of its
/// length, and return the output signal.
fn render_strike(velocity: f64, seconds: f64) -> (PianoModel, Vec<f64>) {
    let spec = StringSpec {
        inharmonicity: 3.0e-4,
        strike_fraction: 0.125,
        n_modes: 30,
        ..StringSpec::default()
    };
    let mut model = one_string(listening_board(), &spec);
    add_source(&mut model, 1.0, 0.0);
    let mut action = steady_action(1.0, seconds);
    action.strikes.push(strike(60, 0.01, velocity));
    let mut config = Config::default();
    config.render.tail_s = 0.0;
    let output = simulate(&model, &action, &config).unwrap();
    (model, to_f64(&output.signals[0]))
}

#[test]
fn struck_string_has_its_partials_and_a_node_at_the_strike_point() {
    let (model, signal) = render_strike(2.0, 2.0);
    let (magnitudes, bin_hz) = spectrum(&signal, 48_000.0);
    let partial = |n: usize| model.strings[0].modes[n - 1].omega / (2.0 * PI);
    let mut worst = 0.0f64;
    let mut levels = Vec::new();
    for n in 1..=20 {
        let (frequency, level) = peak_near(&magnitudes, bin_hz, partial(n), 4.0);
        levels.push(level);
        if n % 8 != 0 {
            worst = worst.max((frequency - partial(n)).abs());
        }
    }
    // Stiff string: the partials are not harmonic, so this is not a test of
    // multiples of the fundamental.
    assert!(partial(20) - 20.0 * partial(1) > 250.0);
    let db = |x: f64| 20.0 * x.log10();
    let suppression_8 = db(0.5 * (levels[6] + levels[8]) / levels[7]);
    let suppression_16 = db(0.5 * (levels[14] + levels[16]) / levels[15]);
    println!(
        "struck string: partials 1 to 20 within {worst:.4} Hz of the model; partials 8 and 16 \
         (node at the strike point) lie {suppression_8:.1} dB and {suppression_16:.1} dB below their neighbours"
    );
    assert!(worst < 0.1);
    assert!(suppression_8 > 40.0 && suppression_16 > 40.0);
}

#[test]
fn faster_strike_is_brighter() {
    // Spectral centroid, share of the power above 4 kHz, and total power.
    let analyse = |velocity: f64| {
        let (_, signal) = render_strike(velocity, 1.0);
        let (magnitudes, bin_hz) = spectrum(&signal, 48_000.0);
        let power = |lo: f64, hi: f64| -> f64 {
            magnitudes
                .iter()
                .enumerate()
                .filter(|(i, _)| (lo..hi).contains(&(*i as f64 * bin_hz)))
                .map(|(_, m)| m * m)
                .sum()
        };
        let total = power(50.0, 12_000.0);
        (
            centroid(&magnitudes, bin_hz, 50.0, 12_000.0),
            10.0 * (power(4_000.0, 12_000.0) / total).log10(),
            total,
        )
    };
    let (soft_centroid, soft_high, soft_power) = analyse(0.8);
    let (mid_centroid, mid_high, mid_power) = analyse(2.0);
    let (hard_centroid, hard_high, hard_power) = analyse(5.0);
    println!(
        "strikes at 0.8, 2 and 5 m/s: spectral centroid {soft_centroid:.0}, {mid_centroid:.0}, \
         {hard_centroid:.0} Hz; power above 4 kHz relative to the total {soft_high:.1}, {mid_high:.1}, \
         {hard_high:.1} dB; total level +{:.1} dB and +{:.1} dB",
        10.0 * (mid_power / soft_power).log10(),
        10.0 * (hard_power / mid_power).log10()
    );
    assert!(mid_centroid > 1.05 * soft_centroid && hard_centroid > 1.05 * mid_centroid);
    assert!(mid_high > soft_high + 5.0 && hard_high > mid_high + 5.0);
    // A linear hammer would scale the level by the velocity squared and
    // leave the spectrum alone: here the level grows faster.
    assert!(hard_power / mid_power > 1.1 * (5.0f64 / 2.0).powi(2));
    assert!(mid_power / soft_power > 1.1 * (2.0f64 / 0.8).powi(2));
}

#[test]
fn bridge_loss_matches_the_board_mobility() {
    // One board mode, far from the string partials and heavily damped, so
    // that its mobility Y(ω) = iω·Φ²/(M·(ω_b² − ω² + 2iσ_b·ω)) is smooth.
    let (f_b, sigma_b, mass, phi) = (600.0, 300.0, 0.1, 0.8);
    let mut board = board(&[(f_b, sigma_b, mass)], 1);
    board.bridge_shapes.data[0] = phi;
    let spec = StringSpec {
        f1: 440.0,
        n_modes: 8,
        decay: 0.3,
        decay_quadratic: 0.0,
        ..StringSpec::default()
    };
    let model = one_string(board, &spec);
    let string = &model.strings[0];
    let action = steady_action(1.0, 3.0);
    for mode in [0usize, 2, 4] {
        let omega = string.modes[mode].omega;
        let omega_b = 2.0 * PI * f_b;
        let detune = omega_b * omega_b - omega * omega;
        let re_y = phi * phi * 2.0 * sigma_b * omega * omega
            / (mass * (detune * detune + 4.0 * sigma_b * sigma_b * omega * omega));
        let expected = string.tension / string.length * re_y;

        let mut sim = Simulation::with_rate(&model, &action, &solver(), RATE, 0.003).unwrap();
        sim.set_string_mode(0, mode, 1e-4, 1e-4);
        let (mut times, mut logs) = (Vec::new(), Vec::new());
        for n in 0..(2.5 * RATE) as usize {
            sim.step();
            if n % 960 == 0 && n as f64 > 0.2 * RATE {
                times.push(sim.time());
                logs.push(sim.string_energy(0).ln());
            }
        }
        let (slope, _) = fit_line(&times, &logs);
        let measured = -0.5 * slope - string.modes[mode].decay;
        println!(
            "partial {} at {:.0} Hz: decay added by the bridge {measured:.4} 1/s, \
             (T/L)·Re Y = {expected:.4} 1/s, ratio {:.3}",
            mode + 1,
            omega / (2.0 * PI),
            measured / expected
        );
        assert!((measured / expected - 1.0).abs() < 0.1);
    }
}

/// Two keys on a shared bridge point of a moderately mobile board: key 57
/// with one string at 220 Hz, key 69 with one string at `f_b`.
fn two_keys(f_b: f64) -> PianoModel {
    let board = board(
        &[
            (100.0, 15.0, 2.5),
            (350.0, 30.0, 2.0),
            (800.0, 60.0, 3.0),
            (1500.0, 90.0, 2.5),
        ],
        1,
    );
    let mut model = blank_model(board);
    let low = StringSpec {
        key: 57,
        f1: 220.0,
        length: 0.9,
        n_modes: 40,
        ..StringSpec::default()
    };
    let high = StringSpec {
        key: 69,
        f1: f_b,
        length: 0.42,
        n_modes: 20,
        ..StringSpec::default()
    };
    add_key(&mut model, 57, vec![low.build()], &HammerSpec::default());
    add_key(&mut model, 69, vec![high.build()], &HammerSpec::default());
    model
}

#[test]
fn undamped_string_resonates_with_a_shared_partial() {
    // Strike the 220 Hz string; the other string is free to ring. Its first
    // partial either coincides with the second partial of the struck string
    // (440 Hz) or lies a semitone higher.
    let run = |f_b: f64| {
        let model = two_keys(f_b);
        let mut action = steady_action(1.0, 2.0);
        action.strikes.push(strike(57, 0.01, 2.0));
        let mut sim = Simulation::with_rate(&model, &action, &solver(), RATE, 0.003).unwrap();
        let mut peak = 0.0f64;
        for n in 0..(1.5 * RATE) as usize {
            sim.step();
            if n % 64 == 0 {
                peak = peak.max(sim.string_energy(1));
            }
        }
        (peak, sim.string_energy(0))
    };
    let (tuned, struck) = run(440.0);
    let (detuned, _) = run(440.0 * 2f64.powf(1.0 / 12.0));
    println!(
        "sympathetic string: peak energy {tuned:.3e} J when a partial coincides, {detuned:.3e} J a \
         semitone away ({:.1} dB less); struck string then holds {struck:.3e} J",
        10.0 * (tuned / detuned).log10()
    );
    assert!(tuned > 100.0 * detuned);
    assert!(detuned > 0.0);
}

#[test]
fn sympathetic_strings_can_be_switched_off() {
    let model = two_keys(440.0);
    let mut action = steady_action(1.0, 1.0);
    action.strikes.push(strike(57, 0.01, 2.0));
    let config = SolverConfig {
        sympathetic_strings: false,
        ..SolverConfig::default()
    };
    let mut sim = Simulation::with_rate(&model, &action, &config, RATE, 0.003).unwrap();
    sim.run(100);
    assert_eq!(
        sim.awake_string_count(),
        0,
        "nothing is simulated before the strike"
    );
    sim.run((0.5 * RATE) as u64);
    assert!(sim.is_awake(0) && !sim.is_awake(1));
    assert_eq!(sim.string_energy(1), 0.0);
    assert!(sim.string_energy(0) > 0.0);
}

/// Envelope in dB of the summed first partials of two strings, sampled
/// every 20 ms: what the pair sends into the bridge at the fundamental.
fn pair_envelope(detune_hz: f64, stiffness_ratio: f64) -> Vec<f64> {
    let board = board(&[(300.0, 40.0, 1.5), (1100.0, 80.0, 2.0)], 1);
    let mut model = blank_model(board);
    let spec = |f1: f64| StringSpec {
        key: 69,
        f1,
        length: 0.42,
        n_modes: 12,
        decay: 0.3,
        decay_quadratic: 0.0,
        ..StringSpec::default()
    };
    add_key(
        &mut model,
        69,
        vec![spec(440.0).build(), spec(440.0 + detune_hz).build()],
        &HammerSpec::default(),
    );
    model.keys[48].hammer.contacts[1].stiffness *= stiffness_ratio;
    let mut action = steady_action(1.0, 4.0);
    action.strikes.push(strike(69, 0.01, 2.0));
    let mut sim = Simulation::with_rate(&model, &action, &solver(), RATE, 0.003).unwrap();
    let omega = 2.0 * PI * 440.0;
    let mut envelope = Vec::new();
    let mut previous = 0.0;
    for n in 0..(4.0 * RATE) as usize {
        sim.step();
        let sum = sim.string_mode(0, 0) + sim.string_mode(1, 0);
        if n % 1920 == 0 && n as f64 > 0.05 * RATE {
            let rate = (sum - previous) * RATE;
            envelope.push(10.0 * (sum * sum + rate * rate / (omega * omega)).log10());
        }
        previous = sum;
    }
    envelope
}

/// Largest deviation of an envelope in dB from its best straight line.
fn deviation_from_exponential(envelope: &[f64]) -> f64 {
    let times: Vec<f64> = (0..envelope.len()).map(|i| i as f64).collect();
    let (slope, offset) = fit_line(&times, envelope);
    envelope
        .iter()
        .zip(&times)
        .map(|(e, t)| (e - (offset + slope * t)).abs())
        .fold(0.0, f64::max)
}

#[test]
fn mistuned_unison_beats() {
    let equal = deviation_from_exponential(&pair_envelope(0.0, 1.0));
    let mistuned_envelope = pair_envelope(0.7, 0.5);
    let mistuned = deviation_from_exponential(&mistuned_envelope);
    // Count the dips of the beating envelope: minima over ±0.3 s that lie
    // at least 2 dB below the envelope 0.3 s to either side.
    let reach = 15;
    let dips = (reach..mistuned_envelope.len() - reach)
        .filter(|&i| {
            let window = &mistuned_envelope[i - reach..=i + reach];
            let lowest = window.iter().cloned().fold(f64::INFINITY, f64::min);
            mistuned_envelope[i] == lowest
                && window[0] > lowest + 2.0
                && window[2 * reach] > lowest + 2.0
        })
        .count();
    println!(
        "unison pair, fundamental at the bridge: identical strings stay within {equal:.2} dB of an \
         exponential decay; 0.7 Hz apart and struck unequally they deviate by {mistuned:.1} dB with {dips} dips in 4 s"
    );
    assert!(equal < 0.5);
    assert!(mistuned > 3.0);
    // 0.7 Hz of mistuning: about three beats in four seconds.
    assert!((2..=4).contains(&dips));
}

#[test]
fn damper_sets_the_decay_and_silent_strings_sleep() {
    // One string on a rigid bridge: its energy decays by the modal rates alone.
    let spec = StringSpec {
        decay: 0.5,
        decay_quadratic: 0.0,
        damper_decay: 60.0,
        ..StringSpec::default()
    };
    let model = one_string(rigid_board(), &spec);
    let mut action = steady_action(0.0, 1.0);
    action.damper_lift[39] = Envelope {
        times: vec![0.0, 0.30, 0.31],
        values: vec![1.0, 1.0, 0.0],
    };
    action.strikes.push(strike(60, 0.01, 2.0));
    let mut sim = Simulation::with_rate(&model, &action, &solver(), RATE, 0.003).unwrap();
    let (mut up_t, mut up_e, mut down_t, mut down_e) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut asleep_at = None;
    for n in 0..(0.8 * RATE) as usize {
        sim.step();
        let t = sim.time();
        if n % 96 == 0 {
            if (0.05..0.29).contains(&t) {
                up_t.push(t);
                up_e.push(sim.string_energy(0).ln());
            } else if (0.32..0.42).contains(&t) {
                down_t.push(t);
                down_e.push(sim.string_energy(0).ln());
            }
        }
        if asleep_at.is_none() && t > 0.31 && !sim.is_awake(0) {
            asleep_at = Some(t);
        }
    }
    let (up, _) = fit_line(&up_t, &up_e);
    let (down, _) = fit_line(&down_t, &down_e);
    println!(
        "energy decay rate: {:.4} 1/s with the damper up (2·decay = 1.0), {:.3} 1/s with it down \
         (2·(decay + damper_decay) = 121.0); asleep at {:.3} s",
        -up,
        -down,
        asleep_at.unwrap_or(f64::NAN)
    );
    assert!((-up / 1.0 - 1.0).abs() < 1e-3);
    assert!((-down / 121.0 - 1.0).abs() < 1e-3);
    // −100 dB of energy takes ln(10¹⁰)/121 = 0.19 s from the damper's landing.
    let asleep_at = asleep_at.expect("the damped string is put to sleep");
    assert!((0.45..0.56).contains(&asleep_at), "asleep at {asleep_at}");
    assert_eq!(sim.awake_string_count(), 0);
    assert_eq!(sim.string_energy(0), 0.0);
}

#[test]
fn sleeping_does_not_change_the_output() {
    // Two keys on a mobile board, played and released one after the other.
    let mut model = two_keys(440.0);
    add_source(&mut model, 1.0, 0.002);
    let render = |action: &ActionOutput, threshold_db: f64| {
        let mut config = Config::default();
        config.render.tail_s = 0.0;
        config.solver.sleep_threshold_db = threshold_db;
        simulate(&model, action, &config).unwrap().signals.remove(0)
    };
    // Largest difference between sleeping at −100 dB and never sleeping,
    // in dB relative to the peak of the output.
    let compare = |action: &ActionOutput| {
        let sleeping = render(action, -100.0);
        let awake = render(action, -1000.0);
        assert_eq!(sleeping.len(), awake.len());
        let peak = awake.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let difference = sleeping
            .iter()
            .zip(&awake)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        20.0 * (difference as f64 / peak as f64).log10()
    };
    let asleep_at = |action: &ActionOutput, threshold_db: f64, time: f64| {
        let config = SolverConfig {
            sleep_threshold_db: threshold_db,
            ..SolverConfig::default()
        };
        let mut sim = Simulation::with_rate(&model, action, &config, RATE, 0.003).unwrap();
        sim.run((time * RATE) as u64);
        sim.awake_string_count() == 0
    };

    // Both notes are played and damped, then nothing else happens: all a
    // sleeping string gives up is its own motion below the threshold.
    let mut action = steady_action(0.0, 1.2);
    action.damper_lift[36] = Envelope {
        times: vec![0.0, 0.25, 0.27],
        values: vec![1.0, 1.0, 0.0],
    };
    action.damper_lift[48] = Envelope {
        times: vec![0.0, 0.30, 0.31, 0.60, 0.62],
        values: vec![0.0, 0.0, 1.0, 1.0, 0.0],
    };
    action.strikes.push(strike(57, 0.02, 2.5));
    action.strikes.push(strike(69, 0.35, 1.5));
    assert!(asleep_at(&action, -100.0, 0.9) && !asleep_at(&action, -1000.0, 0.9));
    let quiet = compare(&action);

    // The first key is played again while the second lies damped. Awake, the
    // damped string still answers the bridge a little, with a partial in
    // common and only its damper to stop it; asleep it does not. That
    // response is what sleeping gives up.
    action.strikes.push(strike(57, 0.9, 1.0));
    action.damper_lift[36] = Envelope {
        times: vec![0.0, 0.25, 0.27, 0.85, 0.86],
        values: vec![1.0, 1.0, 0.0, 0.0, 1.0],
    };
    let replayed = compare(&action);
    println!(
        "sleeping at −100 dB against never sleeping: outputs differ by {quiet:.1} dB of the peak when \
         nothing follows, by {replayed:.1} dB when another note is played next to the damped string"
    );
    assert!(quiet < -90.0);
    assert!(replayed < -40.0);
}

#[test]
fn una_corda_scales_the_contact_at_the_strike_time() {
    // Two strings on a rigid bridge. The shifted hammer misses the first
    // (scale 0) and meets the second with softer felt (scale 0.6).
    let spec = StringSpec {
        decay: 0.0,
        decay_quadratic: 0.0,
        ..StringSpec::default()
    };
    let mut model = blank_model(rigid_board());
    add_key(
        &mut model,
        60,
        vec![spec.build(), spec.build()],
        &HammerSpec::default(),
    );
    model.keys[39].hammer.contacts[0].una_corda_stiffness_scale = 0.0;
    model.keys[39].hammer.contacts[1].una_corda_stiffness_scale = 0.6;
    let run = |una_corda: Envelope| {
        let mut action = steady_action(1.0, 1.0);
        action.una_corda = una_corda;
        action.strikes.push(strike(60, 0.05, 2.0));
        let mut sim = Simulation::with_rate(&model, &action, &solver(), RATE, 0.003).unwrap();
        sim.run((0.1 * RATE) as u64);
        (
            sim.string_energy(0),
            sim.string_energy(1),
            sim.strike_log()[0],
        )
    };
    let (normal_0, normal_1, normal) = run(Envelope::constant(0.0));
    let (shifted_0, shifted_1, shifted) = run(Envelope::constant(1.0));
    let (half_0, half_1, _) = run(Envelope::constant(0.5));
    // The pedal goes down only after the strike: the strike is a normal one.
    let (late_0, late_1, _) = run(Envelope {
        times: vec![0.0, 0.06, 0.08],
        values: vec![0.0, 0.0, 1.0],
    });
    println!(
        "una corda: string energies {normal_0:.3e}/{normal_1:.3e} J at rest position, \
         {half_0:.3e}/{half_1:.3e} J half shifted, {shifted_0:.3e}/{shifted_1:.3e} J fully shifted; \
         peak force {:.1} N → {:.1} N",
        normal.peak_force, shifted.peak_force
    );
    assert!(normal_0 > 1e-4 && (normal_0 / normal_1 - 1.0).abs() < 1e-9);
    assert!(
        shifted_0 < 1e-12 * shifted_1,
        "the missed string stays silent"
    );
    assert!(shifted_1 > 1e-4);
    assert!(half_0 > 1e-4 && half_0 < half_1);
    assert_eq!((late_0, late_1), (normal_0, normal_1));
    assert!(shifted.peak_force < normal.peak_force);
}

#[test]
fn keybed_impact_moves_the_board_in_proportion() {
    // One lossless board mode; the keybed pulse is short against its period.
    let (f, mass, shape) = (20.0, 2.0, 0.7);
    let mut board = board(&[(f, 0.0, mass)], 1);
    board.keybed_shape[0] = shape;
    let model = blank_model(board);
    let pulse = 0.003;
    let start = 0.010_103; // not on a step
    let amplitude = |impulse: f64| {
        let mut action = steady_action(0.0, 1.0);
        action.impacts.push(KeybedImpact {
            key: 60,
            time: start,
            impulse,
        });
        let mut sim = Simulation::with_rate(&model, &action, &solver(), RATE, pulse).unwrap();
        sim.track_losses(true);
        sim.run((0.05 * RATE) as u64);
        // Amplitude and phase of the free ringing from two successive samples.
        let theta = 2.0 * PI * f * sim.dt();
        let before = sim.board_mode(0);
        sim.step();
        let now = sim.board_mode(0);
        let quadrature = (before - now * theta.cos()) / theta.sin();
        let phase = quadrature.atan2(now) - 2.0 * PI * f * (sim.time() - start - 0.5 * pulse);
        (
            now.hypot(quadrature),
            phase,
            sim.energy().board,
            sim.audit().keybed_work,
        )
    };
    let omega = 2.0 * PI * f;
    // Spectrum of a unit-area half sine of length T at ω.
    let shape_factor = (0.5 * omega * pulse).cos() / (1.0 - (omega * pulse / PI).powi(2));
    let impulse = 0.02;
    let expected = impulse * shape * shape_factor / (mass * omega);
    let (a1, phase, energy, work) = amplitude(impulse);
    let (a2, _, _, _) = amplitude(2.0 * impulse);
    // A sine starting at the centre of the pulse: phase −90° from a cosine.
    let phase_error = (phase + 0.5 * PI).rem_euclid(2.0 * PI);
    let phase_error = phase_error.min(2.0 * PI - phase_error);
    println!(
        "keybed pulse of {impulse} N·s: board mode rings with amplitude {a1:.6e} m (impulse response \
         predicts {expected:.6e} m), phase error {phase_error:.1e} rad; twice the impulse gives {:.12} times the amplitude",
        a2 / a1
    );
    assert!((a1 / expected - 1.0).abs() < 1e-6);
    assert!(phase_error < 1e-6);
    assert!((a2 / a1 - 2.0).abs() < 1e-12);
    // The work done by the pulse is the energy the board ends up with.
    assert!((work / energy - 1.0).abs() < 1e-10);
}

// ---------------------------------------------------------------------------
// The full-size model: stress test and timing
// ---------------------------------------------------------------------------

/// Random strikes on random keys between `from` and `to` seconds.
fn random_strikes(
    rng: &mut Rng,
    count: usize,
    from: f64,
    to: f64,
) -> Vec<crate::stage::HammerStrike> {
    let mut strikes: Vec<_> = (0..count)
        .map(|_| {
            strike(
                21 + (rng.next_u64() % 88) as u8,
                rng.range(from, to),
                rng.range(0.5, 6.0),
            )
        })
        .collect();
    strikes.sort_by(|a, b| a.time.total_cmp(&b.time));
    strikes
}

#[test]
fn full_size_model_keeps_its_energy_balance_under_random_strikes() {
    // Pedal down: every string is awake and nothing moves the dampers, so
    // the energy balance must close exactly.
    let model = large_model(true, 1200, 6);
    let mut rng = Rng(42);
    let mut action = steady_action(1.0, 0.25);
    action.strikes = random_strikes(&mut rng, 48, 0.0, 0.12);
    // The same key again while its strings ring, and a few keybed thumps.
    let again = action.strikes[5];
    action
        .strikes
        .push(strike(again.key, again.time + 0.06, 3.0));
    action.strikes.sort_by(|a, b| a.time.total_cmp(&b.time));
    for i in 0..10 {
        action.impacts.push(KeybedImpact {
            key: 60,
            time: 0.01 * i as f64,
            impulse: 0.005,
        });
    }
    let mut sim = Simulation::new(&model, &action, &Config::default()).unwrap();
    sim.track_losses(true);
    let steps = (0.2 * RATE) as usize;
    let mut worst = 0.0f64;
    let mut peak = 0.0f64;
    for n in 0..steps {
        sim.step();
        if n % 96 == 95 {
            let energy = sim.energy().total();
            let audit = sim.audit();
            let input = audit.injected + audit.keybed_work;
            let balance =
                energy + audit.hysteresis_loss + audit.damping_loss + audit.hammer_removed - input;
            assert!(
                energy.is_finite() && energy <= input * (1.0 + 1e-9),
                "step {n}: {energy} of {input}"
            );
            worst = worst.max((balance / input).abs());
            peak = peak.max(energy);
        }
    }
    let audit = sim.audit();
    println!(
        "full-size model, {} strings awake, {} strikes in 0.2 s: {:.3} J put in by hammers and {:.2e} J by the \
         keybed, {:.3} J left with the hammers, {:.3} J lost in felt, {:.3} J to damping, {:.3} J still in \
         strings and board; balance closes to {worst:.1e}",
        sim.awake_string_count(),
        sim.strike_log().len(),
        audit.injected,
        audit.keybed_work,
        audit.hammer_removed,
        audit.hysteresis_loss,
        audit.damping_loss,
        sim.energy().total(),
    );
    assert_eq!(sim.awake_string_count(), model.strings.len());
    assert_eq!(sim.strike_log().len(), action.strikes.len());
    assert_eq!(sim.contact_solver_failures(), 0);
    assert_eq!(sim.active_hammers(), 0);
    assert!(
        sim.strike_log()
            .iter()
            .all(|r| r.rebound_velocity.is_some_and(|v| v < 0.0))
    );
    assert!(peak > 0.0 && worst < 1e-9);
}

/// A performance on the full-size model with pedal changes, repeated notes
/// and thumps; returns the action output.
fn busy_performance(seconds: f64, seed: u64) -> ActionOutput {
    let mut rng = Rng(seed);
    let mut action = steady_action(0.0, seconds);
    action.strikes = random_strikes(&mut rng, (40.0 * seconds) as usize, 0.0, seconds);
    for strike in &action.strikes {
        action.impacts.push(KeybedImpact {
            key: strike.key,
            time: strike.time + 0.002,
            impulse: 0.002 * strike.velocity,
        });
    }
    // Every struck key holds its damper up for a while around its strikes;
    // the sustain pedal goes down and up five times a second on top of that.
    for k in 0..88 {
        let mut times = vec![0.0];
        let mut values = vec![0.0];
        let pedal = |t: f64| if (t % 0.2) > 0.1 { 1.0 } else { 0.0 };
        let mut t = 0.0;
        while t < seconds {
            let own = action
                .strikes
                .iter()
                .any(|s| (s.key - 21) as usize == k && t > s.time - 0.02 && t < s.time + 0.25);
            let lift: f64 = if own { 1.0 } else { pedal(t) };
            times.push(t);
            values.push(lift);
            t += 0.01;
        }
        action.damper_lift[k] = Envelope { times, values };
    }
    action.una_corda = Envelope {
        times: vec![0.0, 0.4 * seconds, 0.5 * seconds],
        values: vec![0.0, 0.0, 1.0],
    };
    action
}

#[test]
fn full_size_model_renders_a_busy_performance() {
    // Dampers move and strings fall asleep and wake: no exact balance, but
    // the energy must stay below what the hammers brought.
    let model = large_model(true, 1200, 6);
    let action = busy_performance(0.25, 3);
    let mut config = Config::default();
    config.render.tail_s = 0.0;
    let output = simulate(&model, &action, &config).unwrap();
    assert_eq!(output.signals.len(), 24);
    assert!(output.signals.iter().flatten().all(|x| x.is_finite()));
    assert!(output.signals.iter().all(|s| s.iter().any(|&x| x != 0.0)));

    let mut sim = Simulation::new(&model, &action, &config).unwrap();
    let mut counts = (usize::MAX, 0usize);
    for n in 0..(0.25 * RATE) as usize {
        sim.step();
        if n % 480 == 479 {
            let energy = sim.energy().total();
            assert!(energy.is_finite() && energy <= sim.audit().injected * 1.001 + 1e-6);
            counts = (
                counts.0.min(sim.awake_string_count()),
                counts.1.max(sim.awake_string_count()),
            );
        }
    }
    assert_eq!(sim.contact_solver_failures(), 0);
    // The undamped top keys are always awake; everything is with the pedal down.
    assert!(
        counts.0 < 200 && counts.1 == model.strings.len(),
        "{counts:?}"
    );
}

#[test]
#[ignore = "long: three seconds of dense playing on the full-size model"]
fn full_size_model_long_stress() {
    let model = large_model(true, 1200, 6);
    let action = busy_performance(3.0, 11);
    let mut config = Config::default();
    config.render.tail_s = 0.5;
    let output = simulate(&model, &action, &config).unwrap();
    let peak = output
        .signals
        .iter()
        .flatten()
        .fold(0.0f32, |m, x| m.max(x.abs()));
    println!(
        "long stress: {} samples per source, peak {peak:.3e} Pa·m",
        output.signals[0].len()
    );
    assert!(output.signals.iter().flatten().all(|x| x.is_finite()));
    assert!(peak > 0.0 && peak < 1e4);
}

/// CPU time used by this process so far (all threads), seconds.
fn cpu_seconds() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    // Fields 14 and 15 (user and system time in clock ticks of 10 ms) follow
    // the command name, which ends at the last parenthesis.
    let rest = stat.rsplit(')').next().unwrap_or("");
    let fields: Vec<&str> = rest.split_whitespace().collect();
    let ticks = |i: usize| {
        fields
            .get(i)
            .and_then(|f| f.parse::<f64>().ok())
            .unwrap_or(0.0)
    };
    (ticks(11) + ticks(12)) / 100.0
}

/// Time stepping alone, on one core: seconds per second of audio, and the
/// largest number of strings awake.
fn time_stepping(
    model: &PianoModel,
    action: &ActionOutput,
    config: &Config,
    simd: Simd,
) -> (f64, usize) {
    let mut sim = Simulation::new(model, action, config).unwrap();
    sim.set_simd(simd);
    let steps = (action.end_time * RATE) as u64;
    let mut awake = 0;
    let start = std::time::Instant::now();
    for n in 0..steps {
        sim.step();
        if n % 9600 == 4800 {
            awake = awake.max(sim.awake_string_count());
        }
    }
    (start.elapsed().as_secs_f64() / action.end_time, awake)
}

/// Render `action` on `model` and print the cost per second of audio.
fn time_render(name: &str, model: &PianoModel, action: &ActionOutput, config: &Config) {
    let (stepping, awake) = time_stepping(model, action, config, Simd::detect());
    let (wall, cpu) = (std::time::Instant::now(), cpu_seconds());
    let output = simulate(model, action, config).unwrap();
    let seconds = output.signals[0].len() as f64 / output.sample_rate as f64;
    println!(
        "  {name}: {awake} strings awake; per second of audio {:.2} s wall and {:.2} s CPU for the \
         whole render, of which {stepping:.2} s is time stepping",
        wall.elapsed().as_secs_f64() / seconds,
        (cpu_seconds() - cpu) / seconds,
    );
}

#[test]
#[ignore = "timing: run alone with --test-threads=1 --nocapture"]
fn timing_on_the_full_size_model() {
    let mut config = Config::default();
    config.render.tail_s = 0.0;
    config.render.tail_threshold_db = -300.0;
    let seconds = 2.0;
    // 504 board modes is the size of the default model; 1200 is the upper
    // limit of the configuration.
    for board_modes in [504, 1200] {
        let mut model = large_model(true, board_modes, 6);
        let modes: usize = model.strings.iter().map(|s| s.modes.len()).sum();
        println!(
            "full-size model: {} string polarizations, {modes} string modes, {} board modes, {} bridge \
             points, {} sources; {} Hz internally",
            model.strings.len(),
            model.board.modes.len(),
            model.board.bridge_shapes.rows,
            model.radiation.sources.len(),
            config.render.sample_rate * config.solver.oversampling,
        );

        // (b) Pedal down: everything awake, a note every 50 ms.
        let mut rng = Rng(5);
        let mut all = steady_action(1.0, seconds);
        all.strikes = random_strikes(&mut rng, 40, 0.0, seconds);
        time_render("all strings awake (pedal down)", &model, &all, &config);
        for simd in Simd::available() {
            let (stepping, _) = time_stepping(&model, &all, &config, simd);
            println!("    time stepping with {simd:?} kernels: {stepping:.2} s");
        }

        // The same instrument with nothing held: only the top keys, which
        // have no dampers, are awake.
        let mut idle = steady_action(0.0, seconds);
        idle.strikes = vec![strike(100, 0.1, 2.0)];
        time_render(
            "no key held (undamped top keys only)",
            &model,
            &idle,
            &config,
        );

        // (a) Ten polarizations awake: one two-string and one three-string
        // key held and struck repeatedly. The top keys get dampers for this
        // run so that nothing else is awake.
        for key in &mut model.keys {
            key.has_damper = true;
        }
        let mut few = steady_action(0.0, seconds);
        few.damper_lift[(35 - 21) as usize] = Envelope::constant(1.0);
        few.damper_lift[(60 - 21) as usize] = Envelope::constant(1.0);
        for i in 0..8 {
            few.strikes.push(strike(35, 0.05 + 0.25 * i as f64, 2.0));
            few.strikes.push(strike(60, 0.15 + 0.25 * i as f64, 3.0));
        }
        time_render("two keys held", &model, &few, &config);

        // Nothing awake at all: the cost of the board and of the output alone.
        let nothing = steady_action(0.0, seconds);
        time_render("nothing awake", &model, &nothing, &config);
    }
}

#[test]
fn strings_without_modes_are_inert() {
    // The model builder leaves `modes` empty when even the first partial
    // lies above its frequency limit, and the two polarizations of a string
    // may differ in their number of modes.
    let spec = StringSpec {
        key: 100,
        f1: 2637.0,
        length: 0.08,
        n_modes: 3,
        ..StringSpec::default()
    };
    let mut model = blank_model(listening_board());
    add_source(&mut model, 1.0, 0.0);
    // Key 100: one polarization with three modes, the other with none, under
    // one contact. Key 104: nothing but empty strings.
    let mut empty = spec.build();
    empty.modes.clear();
    let live = add_key(
        &mut model,
        100,
        vec![spec.build(), empty.clone()],
        &HammerSpec::default(),
    );
    let contacts = &mut model.keys[79].hammer.contacts;
    let second = contacts.pop().unwrap().strings[0].0;
    contacts[0].strings.push((second, 0.07));
    let dead = add_key(
        &mut model,
        104,
        vec![empty.clone(), empty],
        &HammerSpec::default(),
    );
    model.keys[79].has_damper = false;
    model.keys[83].has_damper = false;

    let mut action = steady_action(1.0, 0.2);
    action.strikes.push(strike(100, 0.01, 2.0));
    action.strikes.push(strike(104, 0.02, 2.0));
    let mut sim = Simulation::with_rate(&model, &action, &solver(), RATE, 0.003).unwrap();
    sim.track_losses(true);
    sim.run((0.1 * RATE) as u64);
    assert!(sim.is_awake(live[0]));
    assert!(!sim.is_awake(live[1]) && !sim.is_awake(dead[0]) && !sim.is_awake(dead[1]));
    assert_eq!(sim.awake_string_count(), 1);
    assert_eq!(
        sim.strike_log().len(),
        1,
        "the key without modes is not struck"
    );
    assert!(sim.string_energy(live[0]) > 0.0);
    assert_eq!(sim.string_energy(dead[0]), 0.0);
    let (energy, audit) = (sim.energy(), sim.audit());
    assert!(energy.total().is_finite());
    assert!(
        ((energy.total() + audit.hysteresis_loss + audit.damping_loss + audit.hammer_removed)
            / audit.injected
            - 1.0)
            .abs()
            < 1e-10
    );
    let mut config = Config::default();
    config.render.tail_s = 0.0;
    let output = simulate(&model, &action, &config).unwrap();
    assert!(output.signals[0].iter().all(|x| x.is_finite()));
    assert!(output.signals[0].iter().any(|&x| x != 0.0));
}

/// Frequency of a lossless ringing signal sampled at `rate`, from the first
/// and the last of its upward zero crossings.
fn ringing_frequency(samples: &[f64], rate: f64) -> f64 {
    let mut crossings = Vec::new();
    for n in 1..samples.len() {
        if samples[n - 1] < 0.0 && samples[n] >= 0.0 {
            let frac = -samples[n - 1] / (samples[n] - samples[n - 1]);
            crossings.push((n as f64 - 1.0 + frac) / rate);
        }
    }
    (crossings.len() - 1) as f64 / (crossings[crossings.len() - 1] - crossings[0])
}

#[test]
fn sleeping_string_still_stiffens_the_board() {
    // One lossless board mode at 50 Hz and a short, tight string whose
    // tension adds 1.9 % to the mode's stiffness.
    let (f_board, mass) = (50.0, 2.0);
    let spec = StringSpec {
        f1: 880.0,
        length: 0.2,
        n_modes: 10,
        decay: 0.0,
        decay_quadratic: 0.0,
        ..StringSpec::default()
    };
    let model = one_string(board(&[(f_board, 0.0, mass)], 1), &spec);
    let string = &model.strings[0];
    let added = string.tension / string.length / (mass * (2.0 * PI * f_board).powi(2));
    let expected = f_board * (1.0 + added).sqrt();
    let run = |lift: f64, tolerance: f64| {
        let mut action = steady_action(lift, 2.0);
        action.impacts.push(KeybedImpact {
            key: 60,
            time: 0.001,
            impulse: 0.01,
        });
        let config = SolverConfig {
            sleeping_stiffness_tolerance: tolerance,
            ..SolverConfig::default()
        };
        let mut sim = Simulation::with_rate(&model, &action, &config, RATE, 0.003).unwrap();
        sim.run((0.01 * RATE) as u64);
        let start = sim.energy().total();
        let mut drift = 0.0f64;
        let mut samples = Vec::new();
        for _ in 0..(1.5 * RATE) as usize {
            sim.step();
            samples.push(sim.board_mode(0));
            drift = drift.max((sim.energy().total() / start - 1.0).abs());
        }
        (
            ringing_frequency(&samples, RATE),
            drift,
            sim.awake_string_count(),
        )
    };
    let tolerance = SolverConfig::default().sleeping_stiffness_tolerance;
    let (asleep, asleep_drift, asleep_count) = run(0.0, tolerance);
    let (awake, awake_drift, awake_count) = run(1.0, tolerance);
    let (absent, _, _) = run(0.0, 1.0e30);
    println!(
        "board mode at {f_board} Hz with a string adding {:.2} % stiffness: {asleep:.4} Hz with the string \
         asleep, {awake:.4} Hz with it awake ((1 + added)^½ predicts {expected:.4} Hz), {absent:.4} Hz when \
         sleeping strings are left out; energy drift {asleep_drift:.1e} asleep, {awake_drift:.1e} awake",
        100.0 * added
    );
    assert_eq!((asleep_count, awake_count), (0, 1));
    assert!((asleep / expected - 1.0).abs() < 1e-5);
    // Awake, the string also brings the inertia of its tilt (0.02 % of the mode's mass).
    assert!((awake / asleep - 1.0).abs() < 3e-4);
    assert!((absent / f_board - 1.0).abs() < 1e-6);
    assert!(asleep_drift < 1e-10 && awake_drift < 1e-10);
}

#[test]
fn board_resonances_do_not_follow_the_pedal() {
    // The lowest resonance of the board of the default piano, from its
    // response to a keybed pulse, with no key held and with the pedal down.
    let model = crate::instrument::build::build_model(&Config::default()).unwrap();
    let lowest = |lift: f64, tolerance: f64| {
        let mut action = steady_action(lift, 2.0);
        action.impacts.push(KeybedImpact {
            key: 60,
            time: 0.01,
            impulse: 0.05,
        });
        let config = SolverConfig {
            sleeping_stiffness_tolerance: tolerance,
            ..SolverConfig::default()
        };
        let mut sim = Simulation::with_rate(&model, &action, &config, RATE, 0.003).unwrap();
        let mut samples = Vec::new();
        for n in 0..(1.0 * RATE) as usize {
            sim.step();
            if n % 32 == 0 {
                samples.push(sim.board_mode(0));
            }
        }
        let (magnitudes, bin_hz) = spectrum(&samples, RATE / 32.0);
        peak_near(&magnitudes, bin_hz, 60.0, 40.0).0
    };
    let bare = model.board.modes[0].omega / (2.0 * PI);
    let tolerance = SolverConfig::default().sleeping_stiffness_tolerance;
    let (idle, pedal) = (lowest(0.0, tolerance), lowest(1.0, tolerance));
    let (idle_without, pedal_without) = (lowest(0.0, 1.0e30), lowest(1.0, 1.0e30));
    println!(
        "lowest board resonance (bare plate {bare:.1} Hz): {idle:.1} Hz with no key held and {pedal:.1} Hz \
         with the pedal down; when sleeping strings are left out, {idle_without:.1} Hz and {pedal_without:.1} Hz"
    );
    // Awake strings also bring their own dynamics (the bass strings resonate
    // close to this frequency), so the two cases differ by a few percent.
    assert!((idle / pedal - 1.0).abs() < 0.05);
    assert!(
        (pedal / pedal_without - 1.0).abs() < 1e-3,
        "nothing sleeps with the pedal down"
    );
    assert!(
        pedal_without > 1.05 * idle_without,
        "the effect this guards against"
    );
}

#[test]
fn both_forms_of_the_sleeping_stiffness_agree() {
    // The stiffness of sleeping strings is applied either point by point or
    // through one small matrix, whichever is cheaper. Both must give the
    // same board motion.
    let model = large_model(false, 96, 2);
    let mut action = steady_action(0.0, 1.0);
    action.impacts.push(KeybedImpact {
        key: 60,
        time: 0.001,
        impulse: 0.05,
    });
    action.strikes.push(strike(48, 0.005, 2.0));
    action.damper_lift[27] = Envelope::constant(1.0);
    let run = |dense: bool| {
        let mut sim = Simulation::with_rate(&model, &action, &solver(), RATE, 0.003).unwrap();
        assert!(sim.board.low >= 32 && sim.board.dense_springs);
        if !dense {
            sim.board.dense_springs = false;
        }
        sim.run(4800);
        (0..model.board.modes.len())
            .map(|j| sim.board_mode(j))
            .collect::<Vec<f64>>()
    };
    let (dense, pointwise) = (run(true), run(false));
    let scale = dense.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let worst = dense
        .iter()
        .zip(&pointwise)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(scale > 0.0 && worst < 1e-9 * scale, "{worst} of {scale}");
}

/// `energy + losses + what hammers took away`, relative to what came in.
fn audit_balance(sim: &Simulation<'_>) -> f64 {
    let (energy, audit) = (sim.energy(), sim.audit());
    (energy.total() + audit.hysteresis_loss + audit.damping_loss + audit.hammer_removed)
        / (audit.injected + audit.keybed_work)
        - 1.0
}

#[test]
fn repeated_strikes_on_a_ringing_key() {
    // The same key three times: while its strings ring, and again before the
    // previous hammer has left (which replaces that hammer).
    let (model, mut action) = struck_unison(2.0, 0.01, false);
    action.strikes.push(strike(60, 0.15, 3.0));
    action.strikes.push(strike(60, 0.1508, 1.0));
    let mut sim = Simulation::with_rate(&model, &action, &solver(), RATE, 0.003).unwrap();
    sim.track_losses(true);
    sim.run((0.14 * RATE) as u64);
    let after_first = sim.energy().strings;
    sim.run((0.011 * RATE) as u64);
    assert_eq!(sim.strike_log().len(), 3);
    assert_eq!(
        sim.active_hammers(),
        1,
        "the third hammer replaced the second"
    );
    sim.run((0.05 * RATE) as u64);
    let log = sim.strike_log();
    assert_eq!(sim.active_hammers(), 0);
    assert_eq!(sim.contact_solver_failures(), 0);
    // The second hammer was taken away in mid-contact, still moving forward.
    assert!(log[1].contact_start.is_some() && log[1].rebound_velocity.unwrap() > 0.0);
    assert!(log[0].rebound_velocity.unwrap() < 0.0 && log[2].rebound_velocity.unwrap() < 0.0);
    // The second strike met moving strings and still added energy.
    assert!(sim.energy().strings > 1.5 * after_first);
    let balance = audit_balance(&sim);
    println!(
        "three strikes on one key, one replaced in mid-contact: energy balance closes to {balance:.1e}"
    );
    assert!(balance.abs() < 1e-10);
}

#[test]
fn a_hammer_that_lingers_is_dropped() {
    // With an absurd release distance the hammer never counts as gone; the
    // time limit takes it out.
    let (model, action) = struck_unison(2.0, 0.01, false);
    let config = SolverConfig {
        hammer_release_distance_m: 10.0,
        ..SolverConfig::default()
    };
    let mut sim = Simulation::with_rate(&model, &action, &config, RATE, 0.003).unwrap();
    sim.track_losses(true);
    sim.run((0.2 * RATE) as u64);
    assert_eq!(sim.active_hammers(), 1);
    sim.run((0.1 * RATE) as u64);
    assert_eq!(sim.active_hammers(), 0);
    assert!(sim.strike_log()[0].rebound_velocity.unwrap() < 0.0);
    assert!(audit_balance(&sim).abs() < 1e-10);
}

#[test]
fn damper_may_move_during_the_contact() {
    // The damper comes down while the hammer is on the strings: the string
    // coefficients change under the contact solve.
    let (model, mut action) = struck_unison(2.0, 0.0100, false);
    action.damper_lift[39] = Envelope {
        times: vec![0.0, 0.0095, 0.0125],
        values: vec![1.0, 1.0, 0.0],
    };
    let config = SolverConfig {
        control_interval: 4,
        ..SolverConfig::default()
    };
    let mut sim = Simulation::with_rate(&model, &action, &config, RATE, 0.003).unwrap();
    sim.run((0.03 * RATE) as u64);
    let record = sim.strike_log()[0];
    assert_eq!(sim.contact_solver_failures(), 0);
    assert_eq!(sim.active_hammers(), 0);
    assert!((1.0e-3..3.0e-3).contains(&record.contact_duration().unwrap()));
    assert!(record.rebound_velocity.unwrap() < 0.0);
    let energy = sim.energy().total();
    assert!(energy.is_finite() && energy > 0.0 && energy < record.energy_in);
}

#[test]
fn a_model_without_board_modes_has_rigid_bridges() {
    let spec = StringSpec {
        decay: 0.0,
        decay_quadratic: 0.0,
        ..StringSpec::default()
    };
    let mut model = one_string(board(&[], 1), &spec);
    add_source(&mut model, 1.0, 0.0);
    let mut action = steady_action(1.0, 0.05);
    action.strikes.push(strike(60, 0.01, 2.0));
    let mut sim = Simulation::with_rate(&model, &action, &solver(), RATE, 0.003).unwrap();
    sim.track_losses(true);
    sim.run((0.05 * RATE) as u64);
    assert!(sim.string_energy(0) > 1e-3);
    assert!(audit_balance(&sim).abs() < 1e-10);
    let mut config = Config::default();
    config.render.tail_s = 0.0;
    let output = simulate(&model, &action, &config).unwrap();
    assert!(!output.signals[0].is_empty() && output.signals[0].iter().all(|&x| x == 0.0));
}

#[test]
fn every_instruction_set_keeps_the_energy_balance() {
    // The plain Rust loops are what runs on CPUs without AVX2; they must be
    // as exact as the vector ones.
    let model = large_model(true, 96, 2);
    let mut rng = Rng(8);
    let mut action = steady_action(1.0, 0.1);
    action.strikes = random_strikes(&mut rng, 12, 0.0, 0.03);
    let mut energies = Vec::new();
    for simd in Simd::available() {
        let mut sim = Simulation::new(&model, &action, &Config::default()).unwrap();
        sim.set_simd(simd);
        sim.track_losses(true);
        sim.run((0.05 * RATE) as u64);
        let balance = audit_balance(&sim);
        println!("{simd:?} kernels: energy balance closes to {balance:.1e}");
        assert!(balance.abs() < 1e-10, "{simd:?}");
        assert_eq!(sim.contact_solver_failures(), 0);
        energies.push(sim.energy().total());
    }
    // The instruction sets agree with each other up to rounding.
    for e in &energies {
        assert!((e / energies[0] - 1.0).abs() < 1e-8);
    }
    // `use_scalar_kernels` selects the first of them.
    let mut sim = Simulation::new(&model, &action, &Config::default()).unwrap();
    sim.use_scalar_kernels();
    sim.run((0.05 * RATE) as u64);
    assert_eq!(sim.energy().total(), energies[0]);
}
