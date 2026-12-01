//! Checks made before any time step: that the model and the action output
//! are well formed, and that the time step is small enough for the scheme to
//! be stable.

use std::f64::consts::PI;

use crate::error::{Error, Result};
use crate::stage::{ActionOutput, PianoModel};

use super::kernels::BOARD_PAD;
use super::resonator;

/// Highest mode frequency the solver accepts, as a fraction of the internal
/// sample rate.
pub(crate) const MAX_MODE_FREQUENCY: f64 = 0.45;

/// Number of keys of the instrument and MIDI number of the lowest one.
pub(crate) const KEY_COUNT: usize = 88;
pub(crate) const LOWEST_KEY: u8 = 21;

fn bad_model(message: impl Into<String>) -> Error {
    Error::Simulation(format!("invalid piano model: {}", message.into()))
}

fn bad_action(message: impl Into<String>) -> Error {
    Error::Simulation(format!("invalid action output: {}", message.into()))
}

fn positive(x: f64) -> bool {
    x > 0.0 && x.is_finite()
}

fn non_negative(x: f64) -> bool {
    x >= 0.0 && x.is_finite()
}

/// Check the shape and the values of a model.
pub(crate) fn check_model(model: &PianoModel) -> Result<()> {
    let board = &model.board;
    let n_modes = board.modes.len();
    let shapes = &board.bridge_shapes;
    if shapes.data.len() != shapes.rows * shapes.cols {
        return Err(bad_model("bridge_shapes has inconsistent dimensions"));
    }
    if shapes.rows > 0 && shapes.cols != n_modes {
        return Err(bad_model(format!(
            "bridge_shapes has {} columns for {} board modes",
            shapes.cols, n_modes
        )));
    }
    if board.keybed_shape.len() != n_modes {
        return Err(bad_model(format!(
            "keybed_shape has {} entries for {} board modes",
            board.keybed_shape.len(),
            n_modes
        )));
    }
    if shapes
        .data
        .iter()
        .chain(&board.keybed_shape)
        .any(|v| !v.is_finite())
    {
        return Err(bad_model("a board mode shape value is not finite"));
    }
    for (j, mode) in board.modes.iter().enumerate() {
        if !positive(mode.omega) || !non_negative(mode.decay) || !positive(mode.mass) {
            return Err(bad_model(format!(
                "board mode {j} needs positive omega and mass and non-negative decay"
            )));
        }
    }

    let radiation = &model.radiation;
    let n_sources = radiation.sources.len();
    for (name, weights) in [
        ("accel_weights", &radiation.accel_weights),
        ("velocity_weights", &radiation.velocity_weights),
    ] {
        if weights.data.len() != weights.rows * weights.cols
            || weights.rows != n_sources
            || (n_sources > 0 && weights.cols != n_modes)
        {
            return Err(bad_model(format!(
                "radiation.{name} must be {n_sources} × {n_modes}, found {} × {}",
                weights.rows, weights.cols
            )));
        }
        if weights.data.iter().any(|v| !v.is_finite()) {
            return Err(bad_model(format!(
                "radiation.{name} has a non-finite value"
            )));
        }
    }

    for (s, string) in model.strings.iter().enumerate() {
        if !positive(string.length) || !positive(string.tension) || !positive(string.linear_density)
        {
            return Err(bad_model(format!(
                "string {s} needs positive length, tension and linear density"
            )));
        }
        if !(string.strike_position >= 0.0 && string.strike_position <= string.length) {
            return Err(bad_model(format!(
                "string {s}: strike position lies outside the string"
            )));
        }
        if !string.bridge_coupling.is_finite() {
            return Err(bad_model(format!(
                "string {s}: bridge coupling is not finite"
            )));
        }
        if string.bridge_point >= shapes.rows {
            return Err(bad_model(format!(
                "string {s} is attached to bridge point {} of {}",
                string.bridge_point, shapes.rows
            )));
        }
        for (n, mode) in string.modes.iter().enumerate() {
            if !positive(mode.omega)
                || !non_negative(mode.decay)
                || !non_negative(mode.damper_decay)
            {
                return Err(bad_model(format!(
                    "string {s}, mode {}: needs positive omega and non-negative decays",
                    n + 1
                )));
            }
        }
    }

    if model.keys.len() != KEY_COUNT {
        return Err(bad_model(format!(
            "expected {KEY_COUNT} keys, found {}",
            model.keys.len()
        )));
    }
    let mut owner = vec![usize::MAX; model.strings.len()];
    for (k, key) in model.keys.iter().enumerate() {
        for &s in &key.strings {
            if s >= model.strings.len() {
                return Err(bad_model(format!(
                    "key {} lists string {s}, which does not exist",
                    key.key
                )));
            }
            if owner[s] != usize::MAX {
                return Err(bad_model(format!(
                    "string {s} is listed by more than one key"
                )));
            }
            owner[s] = k;
        }
        let hammer = &key.hammer;
        if hammer.contacts.is_empty() {
            continue;
        }
        if !positive(hammer.mass)
            || !non_negative(hammer.exponent - 1.0)
            || !non_negative(hammer.hysteresis)
        {
            return Err(bad_model(format!(
                "hammer of key {}: needs positive mass, exponent of at least 1 and non-negative hysteresis",
                key.key
            )));
        }
        for contact in &hammer.contacts {
            if !non_negative(contact.stiffness) || !non_negative(contact.una_corda_stiffness_scale)
            {
                return Err(bad_model(format!(
                    "hammer of key {}: contact stiffness and una corda scale must not be negative",
                    key.key
                )));
            }
            for &(s, weight) in &contact.strings {
                if s >= model.strings.len() || owner.get(s) != Some(&k) {
                    return Err(bad_model(format!(
                        "hammer of key {} strikes string {s}, which is not one of its strings",
                        key.key
                    )));
                }
                if !weight.is_finite() {
                    return Err(bad_model(format!(
                        "hammer of key {}: direction weight is not finite",
                        key.key
                    )));
                }
            }
        }
    }
    if let Some(s) = owner.iter().position(|&k| k == usize::MAX) {
        return Err(bad_model(format!("string {s} is not listed by any key")));
    }
    Ok(())
}

/// Check the action output.
pub(crate) fn check_action(action: &ActionOutput) -> Result<()> {
    if action.damper_lift.len() != KEY_COUNT {
        return Err(bad_action(format!(
            "damper_lift has {} entries, expected {KEY_COUNT}",
            action.damper_lift.len()
        )));
    }
    if !non_negative(action.end_time) {
        return Err(bad_action("end_time must be finite and not negative"));
    }
    let key_range = LOWEST_KEY..=LOWEST_KEY + KEY_COUNT as u8 - 1;
    for strike in &action.strikes {
        if !key_range.contains(&strike.key) {
            return Err(bad_action(format!("strike on key {}", strike.key)));
        }
        if !strike.time.is_finite() || !strike.velocity.is_finite() {
            return Err(bad_action("a strike has a non-finite time or velocity"));
        }
    }
    for impact in &action.impacts {
        if !impact.time.is_finite() || !impact.impulse.is_finite() {
            return Err(bad_action(
                "a keybed impact has a non-finite time or impulse",
            ));
        }
    }
    for envelope in action.damper_lift.iter().chain([&action.una_corda]) {
        if envelope.times.len() != envelope.values.len()
            || envelope
                .times
                .iter()
                .chain(&envelope.values)
                .any(|v| !v.is_finite())
        {
            return Err(bad_action("an envelope is malformed"));
        }
    }
    Ok(())
}

/// Stiffness `Σ (T/L)·γ²` that the strings of each bridge point add to the
/// board there by resisting the tilt the bridge gives them. Strings without
/// modes are not simulated and do not count.
fn tilt_stiffness(model: &PianoModel) -> Vec<f64> {
    let mut kappa = vec![0.0f64; model.board.bridge_shapes.rows];
    for string in model.strings.iter().filter(|s| !s.modes.is_empty()) {
        kappa[string.bridge_point] +=
            string.tension / string.length * string.bridge_coupling * string.bridge_coupling;
    }
    kappa
}

/// Number of leading board modes on which the tilt stiffness of sleeping
/// strings is kept: up to the last mode whose own stiffness `M·ω²` all
/// strings together raise by more than the fraction `tolerance`.
pub(crate) fn sleeping_stiffness_modes(model: &PianoModel, tolerance: f64) -> usize {
    let kappa = tilt_stiffness(model);
    let shapes = &model.board.bridge_shapes;
    let mut count = 0;
    for (j, mode) in model.board.modes.iter().enumerate() {
        let added: f64 = (0..shapes.rows)
            .map(|p| kappa[p] * shapes.get(p, j) * shapes.get(p, j))
            .sum();
        if added > tolerance * mode.mass * mode.omega * mode.omega {
            count = j + 1;
        }
    }
    count
}

/// Refuse a model the scheme cannot step stably at the internal sample rate
/// `rate`.
///
/// Two conditions are checked. First, every mode must lie below
/// [`MAX_MODE_FREQUENCY`] of the rate. Second, the coupled system must keep a
/// positive discrete energy. With mass matrix `M` and stiffness matrix `K`
/// of the scheme, that is `M − dt²·K/4 ≻ 0`; eliminating the string modes
/// leaves the condition on the board
///
/// ```text
/// diag(Mⱼ·θⱼ) − Σ_p κ_p·Φ_pᵀ·Φ_p ≻ 0,          θ = 1 − ω̃²·dt²/4
/// κ_p = Σ_{s at p} γ²·[ μ·Σₙ (2cₙ²/L)·(1/θₙ − bₙ/dt²) + dt²·T/(4L) ]
/// ```
///
/// which is tested exactly, with every string awake, through a Cholesky
/// factorization of `I − κ^½·Φ·diag(Mθ)⁻¹·Φᵀ·κ^½`. Each `κ` is taken at the
/// damper position (up or down) that makes it larger. Strings without modes
/// are never simulated and do not enter.
///
/// With some strings asleep the sum runs over the awake ones only, which
/// makes the matrix more positive, but the sleeping ones add their tilt
/// stiffness on the first `low_modes` board modes to `K`. That term is at
/// most `b = (dt²/4)·Σ_p (T/L)γ²·Σ_{j < low_modes} Φ_pⱼ²` in norm, so the
/// test is made with `Mⱼ·θⱼ − b` in place of `Mⱼ·θⱼ` and then covers every
/// combination of sleeping and awake strings.
pub(crate) fn check_stability(model: &PianoModel, rate: f64, low_modes: usize) -> Result<()> {
    let dt = 1.0 / rate;
    let limit = MAX_MODE_FREQUENCY * rate;
    let mut highest = 0.0f64;
    for mode in &model.board.modes {
        highest = highest.max(mode.omega);
    }
    for string in &model.strings {
        for mode in &string.modes {
            highest = highest.max(mode.omega);
        }
    }
    let highest_hz = highest / (2.0 * PI);
    if highest_hz > limit {
        return Err(Error::Simulation(format!(
            "the highest mode of the model lies at {highest_hz:.0} Hz, above the solver's limit \
             of {limit:.0} Hz ({MAX_MODE_FREQUENCY} of the internal sample rate {rate:.0} Hz); \
             raise solver.oversampling or lower the max_frequency_hz of strings and soundboard"
        )));
    }

    let n_points = model.board.bridge_shapes.rows;
    let n_modes = model.board.modes.len();
    if n_points == 0 || n_modes == 0 || model.strings.is_empty() {
        return Ok(());
    }

    // θ of a mode: 1 − ω̃²dt²/4 = (1 + a₂ + a₁)/(2·(1 + a₂)).
    let theta = |a1: f64, a2: f64| 1.0 - 0.25 * resonator::stiffness_dt2(a1, a2);
    let mut kappa = vec![0.0f64; n_points];
    for string in model.strings.iter().filter(|s| !s.modes.is_empty()) {
        let l = string.length;
        let mut worst = 0.0f64;
        for lift in [0.0, 1.0] {
            let mut sum = 0.0;
            for (i, mode) in string.modes.iter().enumerate() {
                let c = l / ((i + 1) as f64 * PI);
                let sigma = mode.decay + (1.0 - lift) * mode.damper_decay;
                let (a1, a2) = resonator::coefficients(mode.omega, sigma, dt);
                sum += 2.0 * c * c / l * (1.0 / theta(a1, a2) - 0.5 * (1.0 + a2));
            }
            worst = worst.max(sum);
        }
        let gamma2 = string.bridge_coupling * string.bridge_coupling;
        kappa[string.bridge_point] +=
            gamma2 * (string.linear_density * worst + dt * dt * string.tension / (4.0 * l));
    }
    let unstable = || {
        Error::Simulation(format!(
            "the coupled string and soundboard system is not stable at the internal sample rate \
             {rate:.0} Hz: the strings load the soundboard too heavily for this time step; raise \
             solver.oversampling, or check the soundboard's modal masses"
        ))
    };
    let shapes = &model.board.bridge_shapes;
    // The simulation rounds the number of low modes up to its padding.
    let low = low_modes.next_multiple_of(BOARD_PAD).min(n_modes);
    let sleeping_bound: f64 = tilt_stiffness(model)
        .iter()
        .enumerate()
        .map(|(p, k)| {
            let reach: f64 = shapes.row(p)[..low].iter().map(|x| x * x).sum();
            0.25 * dt * dt * k * reach
        })
        .sum();
    let mut inv_mass = Vec::with_capacity(n_modes);
    for mode in &model.board.modes {
        let (a1, a2) = resonator::coefficients(mode.omega, mode.decay, dt);
        let effective = mode.mass * theta(a1, a2) - sleeping_bound;
        if !positive(effective) {
            return Err(unstable());
        }
        inv_mass.push(1.0 / effective);
    }

    // m = I − κ^½·Φ·diag(Mθ)⁻¹·Φᵀ·κ^½ over the bridge points that carry strings.
    let used: Vec<usize> = (0..n_points).filter(|&p| kappa[p] > 0.0).collect();
    let n = used.len();
    let mut m = vec![0.0f64; n * n];
    for (i, &p) in used.iter().enumerate() {
        let row_p = model.board.bridge_shapes.row(p);
        for (j, &r) in used.iter().enumerate().take(i + 1) {
            let row_r = model.board.bridge_shapes.row(r);
            let mut sum = 0.0;
            for ((a, b), w) in row_p.iter().zip(row_r).zip(&inv_mass) {
                sum += a * b * w;
            }
            let v = -(kappa[p] * kappa[r]).sqrt() * sum + if i == j { 1.0 } else { 0.0 };
            m[i * n + j] = v;
            m[j * n + i] = v;
        }
    }
    if !is_positive_definite(&mut m, n) {
        return Err(unstable());
    }
    Ok(())
}

/// Cholesky test of a symmetric matrix (row-major `n × n`, destroyed).
fn is_positive_definite(m: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let mut d = m[j * n + j];
        for k in 0..j {
            d -= m[j * n + k] * m[j * n + k];
        }
        if d.is_nan() || d <= 1e-12 {
            return false;
        }
        let d = d.sqrt();
        m[j * n + j] = d;
        for i in j + 1..n {
            let mut v = m[i * n + j];
            for k in 0..j {
                v -= m[i * n + k] * m[j * n + k];
            }
            m[i * n + j] = v / d;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_test_separates_definite_from_indefinite() {
        let mut spd = vec![4.0, 1.0, 1.0, 3.0];
        assert!(is_positive_definite(&mut spd, 2));
        let mut indefinite = vec![1.0, 2.0, 2.0, 1.0];
        assert!(!is_positive_definite(&mut indefinite, 2));
    }
}
