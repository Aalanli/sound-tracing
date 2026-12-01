//! The time-stepping engine: state, one step, and the slow controls
//! (dampers, sleeping, strikes, keybed pulses).
//!
//! # The step
//!
//! With `q` the string modes, `a` the board modes and `w_p = Φ_p·a` the board
//! displacement at bridge point `p`, one step from `n` to `n + 1` is
//! (DESIGN.md, 6.2):
//!
//! ```text
//! G_p  = Σ_{s at p} γ·[ −(μ/dt²)·Σₙ cₙ·((a₁ₙ − 2)·qₙ + (1 − a₂ₙ)·qₙ⁻) − (T/L)·γ·w_p + g·F_s ]
//! a⁺   = A₁·a − A₂·a⁻ + (B/M)·(Σ_p Φ_p·G_p + keybed)
//! W_p  = (w_p⁺ − 2·w_p + w_p⁻)/dt²
//! qₙ⁺  = a₁ₙ·qₙ − a₂ₙ·qₙ⁻ + bₙ·( (2/(μL))·hₙ·F_s − (2γcₙ/L)·W_p )
//! ```
//!
//! with `g = x_H/L − Σₙ (2cₙ/L)·(bₙ/dt²)·hₙ`. Two things are arranged for
//! speed without changing the result:
//!
//! - The sum over modes in `G_p` at step `n + 1` only needs `q⁺` and `q`,
//!   which the string loop of step `n` has in hand, so it is accumulated
//!   there and every string is swept once per step.
//! - `w_p⁺ = Φ_p·a⁺ = Φ_p·base + Σ_r Y_pr·G_r` with `base = A₁·a − A₂·a⁻ +
//!   keybed` and the constant matrix `Y_pr = Σⱼ Φ_pⱼ·Φ_rⱼ·Bⱼ/Mⱼ`. One pass
//!   over row `Φ_p` gives both `Φ_p·base` and the projection `Σ_p Φ_p·G_p`,
//!   and `Y` supplies the rest, so the bridge shape matrix is swept once.
//!
//! `Y` is also what makes the hammer solve exact: the response of every
//! bridge point to a contact force is known in closed form, so the contact
//! forces are found after the board's provisional step and include the
//! board's reaction within the same step instead of lagging it.
//!
//! # Sleeping
//!
//! Only awake strings are stepped, and only the bridge points with an awake
//! string are visited. A key's strings are awake while its hammer is in
//! play, while its damper is off the strings (if sympathetic strings are
//! simulated at all), or while their energy is above the sleep threshold;
//! this is decided every `control_interval` steps, when the dampers are
//! re-read. A string put to sleep is set to rest. What remains of it is the
//! stiffness its tension gives the bridge, `(T/L)·γ²`, applied to the lowest
//! board modes: as a force `−κ·(φ·a)·φ` per bridge point (with `φ` the
//! point's shape on those modes), or through the matrix `Σ κ·φ·φᵀ` when that
//! is cheaper.
//!
//! # Energy
//!
//! The scheme is the centred-difference (Störmer-Verlet) scheme
//! `M·δₜₜz + C·δₜz + K·z = f` of a system with symmetric `M`, `K` and
//! diagonal non-negative `C` (see [`super::energy`]), so
//! `E = ½·vᵀMv + ½·z⁺ᵀKz` (with `v = (z⁺ − z)/dt`) can only fall, by exactly
//! the modal damping and the felt hysteresis.

use std::f64::consts::PI;
use std::ops::Range;

use crate::config::{Config, SolverConfig};
use crate::error::Result;
use crate::stage::{ActionOutput, PianoModel};

use super::hammer::{ContactSolver, Felt};
use super::kernels::{self, BOARD_PAD, LANES, Simd, StringLoop};
use super::resonator;
use super::validate::{self, KEY_COUNT, LOWEST_KEY};

/// A hammer still in play this long after its strike is dropped, seconds.
/// Real contacts last a few milliseconds; this only guards against a hammer
/// that lingers next to a string forever.
const HAMMER_TIMEOUT_S: f64 = 0.25;

fn round_up(n: usize, to: usize) -> usize {
    n.div_ceil(to) * to
}

/// Every string mode of the model in contiguous per-string blocks, plus the
/// per-string constants of the scheme.
pub(crate) struct StringBank {
    /// Start of each string's mode block; one more entry than strings.
    pub offset: Vec<usize>,
    /// Number of real modes per string (the block is padded with inert ones).
    pub mode_count: Vec<usize>,

    // Per mode, fixed.
    pub omega: Vec<f64>,
    pub decay: Vec<f64>,
    pub damper_decay: Vec<f64>,
    /// `cₙ = ∫ (x/L)·sin(kₙx) dx = (−1)ⁿ⁺¹·L/(nπ)`.
    pub c: Vec<f64>,
    /// `hₙ = sin(kₙ·x_H)`.
    pub h: Vec<f64>,

    // Per mode, depending on the damper.
    pub a1: Vec<f64>,
    pub a2: Vec<f64>,

    // Per mode, state.
    pub q: Vec<f64>,
    pub q_prev: Vec<f64>,

    // Per string, fixed.
    pub point: Vec<usize>,
    pub gamma: Vec<f64>,
    pub mu: Vec<f64>,
    pub length: Vec<f64>,
    /// `(T/L)·γ²`: stiffness the tilted string adds at the bridge.
    pub k_static: Vec<f64>,
    /// `−γ·μ/dt²`: bridge force per unit of the string loop's tilt sum.
    pub g_coef: Vec<f64>,
    /// `−dt²·γ/L`: string drive per unit bridge acceleration (before `c·(1 + a₂)`).
    pub w_coef: Vec<f64>,
    /// `dt²/(μL)`: string drive per unit hammer force (before `h·(1 + a₂)`).
    pub f_coef: Vec<f64>,
    /// `γ·x_H/L`: displacement under the hammer per unit bridge displacement.
    pub gamma_xh: Vec<f64>,

    // Per string, depending on the damper.
    /// `Σ bₙ·(2/(μL))·hₙ²`: displacement under the hammer at the next step
    /// per unit hammer force.
    pub compliance: Vec<f64>,
    /// `Σ hₙ·βₙ` with `βₙ = −bₙ·2γcₙ/L`: displacement under the hammer at the
    /// next step per unit bridge acceleration, through the modes.
    pub h_beta: Vec<f64>,
    /// `γ·g`: bridge force per unit hammer force, and equally displacement
    /// under the hammer per unit bridge displacement at the next step.
    pub gg: Vec<f64>,
    /// `Σ (2cₙ²/L)·(bₙ/dt²)`: the rigid-tilt mass per unit `μ·γ²`.
    pub m_tilde: Vec<f64>,

    // Per string, state.
    /// `Σ cₙ·((a₁ₙ − 2)·qₙ + (1 − a₂ₙ)·qₙ⁻)` at the current step.
    pub tilt_sum: Vec<f64>,
    /// Hammer force on the string during the current step, N.
    pub force: Vec<f64>,
    pub awake: Vec<bool>,
}

impl StringBank {
    fn new(model: &PianoModel, dt: f64) -> Self {
        let n = model.strings.len();
        let mut offset = Vec::with_capacity(n + 1);
        let mut total = 0;
        for string in &model.strings {
            offset.push(total);
            total += round_up(string.modes.len(), LANES);
        }
        offset.push(total);
        let mut bank = StringBank {
            offset,
            mode_count: model.strings.iter().map(|s| s.modes.len()).collect(),
            omega: vec![0.0; total],
            decay: vec![0.0; total],
            damper_decay: vec![0.0; total],
            c: vec![0.0; total],
            h: vec![0.0; total],
            a1: vec![0.0; total],
            a2: vec![0.0; total],
            q: vec![0.0; total],
            q_prev: vec![0.0; total],
            point: Vec::with_capacity(n),
            gamma: Vec::with_capacity(n),
            mu: Vec::with_capacity(n),
            length: Vec::with_capacity(n),
            k_static: Vec::with_capacity(n),
            g_coef: Vec::with_capacity(n),
            w_coef: Vec::with_capacity(n),
            f_coef: Vec::with_capacity(n),
            gamma_xh: Vec::with_capacity(n),
            compliance: vec![0.0; n],
            h_beta: vec![0.0; n],
            gg: vec![0.0; n],
            m_tilde: vec![0.0; n],
            tilt_sum: vec![0.0; n],
            force: vec![0.0; n],
            awake: vec![false; n],
        };
        for (s, string) in model.strings.iter().enumerate() {
            let (l, mu, gamma) = (string.length, string.linear_density, string.bridge_coupling);
            let start = bank.offset[s];
            for (i, mode) in string.modes.iter().enumerate() {
                let number = (i + 1) as f64;
                bank.omega[start + i] = mode.omega;
                bank.decay[start + i] = mode.decay;
                bank.damper_decay[start + i] = mode.damper_decay;
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                bank.c[start + i] = sign * l / (number * PI);
                bank.h[start + i] = (number * PI * string.strike_position / l).sin();
            }
            bank.point.push(string.bridge_point);
            bank.gamma.push(gamma);
            bank.mu.push(mu);
            bank.length.push(l);
            bank.k_static.push(string.tension / l * gamma * gamma);
            bank.g_coef.push(-gamma * mu / (dt * dt));
            bank.w_coef.push(-dt * dt * gamma / l);
            bank.f_coef.push(dt * dt / (mu * l));
            bank.gamma_xh.push(gamma * string.strike_position / l);
        }
        bank
    }

    /// Number of strings.
    pub(crate) fn len(&self) -> usize {
        self.point.len()
    }

    /// The (padded) mode block of string `s`.
    #[inline(always)]
    pub(crate) fn range(&self, s: usize) -> Range<usize> {
        self.offset[s]..self.offset[s + 1]
    }

    /// Recompute the coefficients of string `s` for damper lift `lift`, and
    /// everything derived from them.
    fn refresh(&mut self, s: usize, lift: f64, dt: f64) {
        let start = self.offset[s];
        let (mut sum_hh, mut sum_hc, mut sum_cc) = (0.0, 0.0, 0.0);
        for i in start..start + self.mode_count[s] {
            let sigma = self.decay[i] + (1.0 - lift) * self.damper_decay[i];
            let (a1, a2) = resonator::coefficients(self.omega[i], sigma, dt);
            self.a1[i] = a1;
            self.a2[i] = a2;
            let (c, h, weight) = (self.c[i], self.h[i], 1.0 + a2);
            sum_hh += weight * h * h;
            sum_hc += weight * h * c;
            sum_cc += weight * c * c;
        }
        self.compliance[s] = self.f_coef[s] * sum_hh;
        self.h_beta[s] = self.w_coef[s] * sum_hc;
        self.gg[s] = self.gamma_xh[s] + self.h_beta[s] / (dt * dt);
        self.m_tilde[s] = sum_cc / self.length[s];
        self.update_tilt_sum(s);
    }

    /// Recompute `tilt_sum[s]` from the state.
    fn update_tilt_sum(&mut self, s: usize) {
        let r = self.range(s);
        self.tilt_sum[s] = kernels::tilt_projection(
            &self.q[r.clone()],
            &self.q_prev[r.clone()],
            &self.a1[r.clone()],
            &self.a2[r.clone()],
            &self.c[r],
        );
    }

    /// Displacement under the hammer through the modes alone, `Σ hₙ·qₙ`, at
    /// the current and the previous step.
    fn modal_displacement_at_hammer(&self, s: usize) -> (f64, f64) {
        let r = self.range(s);
        let (mut now, mut before) = (0.0, 0.0);
        for i in r {
            now += self.h[i] * self.q[i];
            before += self.h[i] * self.q_prev[i];
        }
        (now, before)
    }

    /// Discrete energy of the modes of string `s` without the terms that
    /// involve the bridge, J.
    pub(crate) fn modal_energy(&self, s: usize, dt: f64, simd: Simd) -> f64 {
        let r = self.range(s);
        let sum = kernels::modal_energy_sum(
            simd,
            &self.q[r.clone()],
            &self.q_prev[r.clone()],
            &self.a1[r.clone()],
            &self.a2[r],
        );
        0.25 * self.mu[s] * self.length[s] * sum / (dt * dt)
    }
}

/// The soundboard modes and their shapes at the bridge.
pub(crate) struct BoardState {
    /// Number of modes, and the padded length of the mode arrays.
    pub n: usize,
    pub n_pad: usize,
    pub n_points: usize,
    pub a1: Vec<f64>,
    pub a2: Vec<f64>,
    pub mass: Vec<f64>,
    /// `B/M`: displacement at the next step per unit modal force.
    pub gain: Vec<f64>,
    /// `B/M` times the keybed shape.
    pub gain_keybed: Vec<f64>,
    pub keybed: Vec<f64>,
    pub a: Vec<f64>,
    pub a_prev: Vec<f64>,
    /// `A₁·a − A₂·a⁻` plus the keybed term: the next state without bridge forces.
    pub base: Vec<f64>,
    /// `Σ_p Φ_p·G_p`: modal forces from the bridge.
    pub proj: Vec<f64>,
    /// Modal acceleration and velocity at the step just completed.
    pub acc: Vec<f64>,
    pub vel: Vec<f64>,
    /// Bridge shapes, `n_points × n_pad`, row-major by bridge point.
    pub shapes: Vec<f64>,
    /// `Y_pr = Σⱼ Φ_pⱼ·Φ_rⱼ·Bⱼ/Mⱼ`, `n_points × n_points`.
    pub y: Vec<f64>,
    /// Number of leading modes that feel the tilt stiffness of sleeping
    /// strings (a multiple of the padding, zero when the term is off).
    pub low: usize,
    /// The first `low` columns of `shapes`, `n_points × low`.
    pub shapes_low: Vec<f64>,
    /// Modal forces from sleeping strings on the first `low` modes.
    pub spring: Vec<f64>,
    /// `Σ κ_p·φ_p·φ_pᵀ` over the points with sleeping strings (`φ_p` a row
    /// of `shapes_low`), `low × low`: their combined stiffness on the low
    /// modes. Only kept when applying it is cheaper than going through the
    /// points one by one (`dense_springs`).
    pub spring_matrix: Vec<f64>,
    pub dense_springs: bool,
}

impl BoardState {
    fn new(model: &PianoModel, dt: f64, low_modes: usize) -> Self {
        let board = &model.board;
        let n = board.modes.len();
        let n_pad = round_up(n, BOARD_PAD);
        let n_points = board.bridge_shapes.rows;
        let low = round_up(low_modes.min(n), BOARD_PAD);
        let mut state = BoardState {
            n,
            n_pad,
            n_points,
            a1: vec![0.0; n_pad],
            a2: vec![0.0; n_pad],
            mass: vec![0.0; n_pad],
            gain: vec![0.0; n_pad],
            gain_keybed: vec![0.0; n_pad],
            keybed: vec![0.0; n_pad],
            a: vec![0.0; n_pad],
            a_prev: vec![0.0; n_pad],
            base: vec![0.0; n_pad],
            proj: vec![0.0; n_pad],
            acc: vec![0.0; n_pad],
            vel: vec![0.0; n_pad],
            shapes: vec![0.0; n_points * n_pad],
            y: vec![0.0; n_points * n_points],
            low,
            shapes_low: vec![0.0; n_points * low],
            spring: vec![0.0; low],
            spring_matrix: Vec::new(),
            // `low²` products per step against `2·low` per point.
            dense_springs: low <= 2 * n_points,
        };
        if state.dense_springs {
            state.spring_matrix = vec![0.0; low * low];
        }
        for (j, mode) in board.modes.iter().enumerate() {
            let (a1, a2) = resonator::coefficients(mode.omega, mode.decay, dt);
            state.a1[j] = a1;
            state.a2[j] = a2;
            state.mass[j] = mode.mass;
            state.gain[j] = dt * dt * (1.0 + a2) / (2.0 * mode.mass);
            state.keybed[j] = board.keybed_shape[j];
            state.gain_keybed[j] = state.gain[j] * board.keybed_shape[j];
        }
        if n > 0 {
            for p in 0..n_points {
                state.shapes[p * n_pad..p * n_pad + n].copy_from_slice(board.bridge_shapes.row(p));
            }
        }
        for p in 0..n_points {
            let row = state.shapes[p * n_pad..p * n_pad + low].to_vec();
            state.shapes_low[p * low..(p + 1) * low].copy_from_slice(&row);
        }
        for p in 0..n_points {
            for r in 0..=p {
                let (row_p, row_r) = (state.row(p), state.row(r));
                let mut sum = 0.0;
                for ((x, y), g) in row_p.iter().zip(row_r).zip(&state.gain) {
                    sum += x * y * g;
                }
                state.y[p * n_points + r] = sum;
                state.y[r * n_points + p] = sum;
            }
        }
        state
    }

    /// Mode shapes at bridge point `p` (padded).
    #[inline(always)]
    pub(crate) fn row(&self, p: usize) -> &[f64] {
        &self.shapes[p * self.n_pad..(p + 1) * self.n_pad]
    }
}

/// Per-bridge-point quantities and the list of points in use.
pub(crate) struct BridgePoints {
    /// Board displacement at the current and the previous step (valid for
    /// active points).
    pub w: Vec<f64>,
    pub w_prev: Vec<f64>,
    /// Board acceleration `W_p` of the step being taken.
    pub accel: Vec<f64>,
    /// Bridge force `G_p` of the step being taken.
    pub g: Vec<f64>,
    /// `Σ (T/L)·γ²` over the awake strings at the point.
    pub kappa: Vec<f64>,
    /// Whether any awake string is attached.
    pub active: Vec<bool>,
    /// Position of the point in `list`.
    pub slot: Vec<usize>,
    /// The active points.
    pub list: Vec<usize>,
    /// Points with sleeping strings, and the tilt stiffness `Σ (T/L)·γ²` of
    /// the sleeping strings at each.
    pub sleep_list: Vec<usize>,
    pub sleep_kappa: Vec<f64>,
    /// `Y` restricted to the active points, row-major.
    y_active: Vec<f64>,
    /// Displacement at the next step and force, in `list` order.
    w_next: Vec<f64>,
    g_active: Vec<f64>,
    /// Extra bridge force from the hammers, and which points carry one.
    hammer_g: Vec<f64>,
    hammer_marked: Vec<bool>,
    hammer_points: Vec<usize>,
}

impl BridgePoints {
    fn new(n: usize) -> Self {
        BridgePoints {
            w: vec![0.0; n],
            w_prev: vec![0.0; n],
            accel: vec![0.0; n],
            g: vec![0.0; n],
            kappa: vec![0.0; n],
            active: vec![false; n],
            slot: vec![usize::MAX; n],
            list: Vec::with_capacity(n),
            sleep_list: Vec::with_capacity(n),
            sleep_kappa: Vec::with_capacity(n),
            y_active: Vec::with_capacity(n * n),
            w_next: Vec::with_capacity(n),
            g_active: Vec::with_capacity(n),
            hammer_g: vec![0.0; n],
            hammer_marked: vec![false; n],
            hammer_points: Vec::new(),
        }
    }
}

/// Slow state of one key.
struct KeyState {
    strings: Vec<usize>,
    has_damper: bool,
    /// Damper lift read at the last control tick.
    lift: f64,
    /// Damper lift the string coefficients were computed for.
    lift_applied: f64,
    awake: bool,
    /// Whether a hammer of this key is in play.
    hammer: bool,
    /// Modal energy of the key's strings at the last control tick, J.
    energy: f64,
}

/// One contact of a hammer in play.
pub(super) struct Contact {
    pub(super) felt: Felt,
    /// `(string, direction weight)` per polarization.
    strings: Vec<(usize, f64)>,
    /// Compression at the current and the previous step, m.
    pub(super) xi: f64,
    pub(super) xi_prev: f64,
    /// Force during the last step, N.
    force: f64,
}

/// A hammer in play.
pub(super) struct Hammer {
    key: usize,
    pub(super) mass: f64,
    /// Position at the current and the previous step, m.
    pub(super) eta: f64,
    pub(super) eta_prev: f64,
    pub(super) contacts: Vec<Contact>,
    /// Index into the strike log.
    record: usize,
    start_step: u64,
    /// Set once the hammer is clear of the strings and carries no felt energy.
    released: bool,
}

/// What happened in one hammer strike.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrikeRecord {
    /// MIDI key number.
    pub key: u8,
    /// Time of first touch asked for, seconds.
    pub time: f64,
    /// Hammer speed before the contact, m/s.
    pub velocity: f64,
    /// Kinetic energy of the hammer before the contact, J.
    pub energy_in: f64,
    /// Time of the first and the last step with a contact force, seconds.
    pub contact_start: Option<f64>,
    pub contact_end: Option<f64>,
    /// Largest total force on the hammer, N.
    pub peak_force: f64,
    /// Time integral of the total force, N·s.
    pub impulse: f64,
    /// Energy lost in the felt, J.
    pub hysteresis_loss: f64,
    /// Hammer velocity when it was taken out of the simulation, m/s
    /// (negative: moving away from the strings). `None` while it is in play.
    pub rebound_velocity: Option<f64>,
}

impl StrikeRecord {
    /// Time between the first and the last step with a contact force, seconds.
    pub fn contact_duration(&self) -> Option<f64> {
        Some(self.contact_end? - self.contact_start?)
    }
}

/// Running totals of the energy that entered and left the system, J.
///
/// With loss tracking on (see [`Simulation::track_losses`]) and dampers that
/// do not move,
/// `energy().total() + hysteresis_loss + damping_loss + hammer_removed
///  = injected + keybed_work` up to rounding.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct EnergyAudit {
    /// Energy of the hammers at the moment they were started.
    pub injected: f64,
    /// Work done by keybed pulses on the board (tracked only with loss tracking).
    pub keybed_work: f64,
    /// Energy lost in hammer felt.
    pub hysteresis_loss: f64,
    /// Energy lost to modal damping of strings and board (tracked only with
    /// loss tracking).
    pub damping_loss: f64,
    /// Energy carried away by hammers taken out of the simulation.
    pub hammer_removed: f64,
}

/// A keybed force pulse in progress.
struct Pulse {
    start: f64,
    impulse: f64,
}

/// The coupled hammers, strings and soundboard, stepped through time.
///
/// [`super::simulate`] wraps this type; it is public so that tests and
/// diagnostics can step the instrument themselves and look inside.
pub struct Simulation<'a> {
    model: &'a PianoModel,
    action: &'a ActionOutput,
    pub(crate) dt: f64,
    step: u64,
    control_interval: u64,
    /// Sleep threshold as an energy ratio.
    sleep_ratio: f64,
    sympathetic: bool,
    release_distance: f64,
    pub(crate) simd: Simd,

    pub(crate) strings: StringBank,
    pub(crate) board: BoardState,
    pub(crate) points: BridgePoints,
    keys: Vec<KeyState>,
    pub(crate) awake_strings: Vec<usize>,
    /// Largest key energy seen so far, J.
    energy_reference: f64,

    pub(super) hammers: Vec<Hammer>,
    solver: ContactSolver,
    /// `(hammer, contact)` of each entry of the contact solver.
    solver_owner: Vec<(usize, usize)>,
    solver_dirty: bool,
    solver_failures: u64,

    strike_order: Vec<usize>,
    next_strike: usize,
    impact_order: Vec<usize>,
    next_impact: usize,
    pulses: Vec<Pulse>,
    pulse_length: f64,

    strike_log: Vec<StrikeRecord>,
    audit: EnergyAudit,
    track_losses: bool,
    /// Copy of `q⁻` taken before the string loop, for loss tracking.
    loss_scratch: Vec<f64>,
}

impl<'a> Simulation<'a> {
    /// Set up the simulation of `model` under `action` at the internal rate
    /// `config.render.sample_rate × config.solver.oversampling`.
    pub fn new(model: &'a PianoModel, action: &'a ActionOutput, config: &Config) -> Result<Self> {
        let rate = config.render.sample_rate as f64 * config.solver.oversampling as f64;
        Self::with_rate(
            model,
            action,
            &config.solver,
            rate,
            config.piano.action.thump.pulse_s,
        )
    }

    /// Set up the simulation at an explicit internal sample rate, Hz.
    /// `pulse_s` is the length of a keybed force pulse.
    pub fn with_rate(
        model: &'a PianoModel,
        action: &'a ActionOutput,
        solver: &SolverConfig,
        rate: f64,
        pulse_s: f64,
    ) -> Result<Self> {
        solver.validate()?;
        if !(rate > 0.0 && rate.is_finite()) {
            return Err(crate::error::Error::Config(
                "the internal sample rate must be positive".into(),
            ));
        }
        validate::check_model(model)?;
        validate::check_action(action)?;
        let low_modes =
            validate::sleeping_stiffness_modes(model, solver.sleeping_stiffness_tolerance);
        validate::check_stability(model, rate, low_modes)?;
        let dt = 1.0 / rate;

        let mut strings = StringBank::new(model, dt);
        let board = BoardState::new(model, dt, low_modes);
        let points = BridgePoints::new(board.n_points);

        let mut keys = Vec::with_capacity(KEY_COUNT);
        for (k, key) in model.keys.iter().enumerate() {
            let lift = if key.has_damper {
                action.damper_lift[k].value_at(0.0).clamp(0.0, 1.0)
            } else {
                1.0
            };
            // A string without modes (its first partial lies above the
            // model's frequency limit) is inert: never simulated, never struck.
            let live: Vec<usize> = key
                .strings
                .iter()
                .copied()
                .filter(|&s| strings.mode_count[s] > 0)
                .collect();
            for &s in &live {
                strings.refresh(s, lift, dt);
            }
            keys.push(KeyState {
                strings: live,
                has_damper: key.has_damper,
                lift,
                lift_applied: lift,
                awake: false,
                hammer: false,
                energy: 0.0,
            });
        }

        let mut strike_order: Vec<usize> = (0..action.strikes.len()).collect();
        strike_order.sort_by(|&a, &b| action.strikes[a].time.total_cmp(&action.strikes[b].time));
        let mut impact_order: Vec<usize> = (0..action.impacts.len()).collect();
        impact_order.sort_by(|&a, &b| action.impacts[a].time.total_cmp(&action.impacts[b].time));

        let mut simulation = Simulation {
            model,
            action,
            dt,
            step: 0,
            control_interval: solver.control_interval as u64,
            sleep_ratio: 10f64.powf(solver.sleep_threshold_db / 10.0),
            sympathetic: solver.sympathetic_strings,
            release_distance: solver.hammer_release_distance_m,
            simd: Simd::detect(),
            strings,
            board,
            points,
            keys,
            awake_strings: Vec::new(),
            energy_reference: 0.0,
            hammers: Vec::new(),
            solver: ContactSolver::default(),
            solver_owner: Vec::new(),
            solver_dirty: false,
            solver_failures: 0,
            strike_order,
            next_strike: 0,
            impact_order,
            next_impact: 0,
            pulses: Vec::new(),
            pulse_length: pulse_s.max(0.0),
            strike_log: Vec::new(),
            audit: EnergyAudit::default(),
            track_losses: false,
            loss_scratch: Vec::new(),
        };
        simulation.rebuild_awake();
        Ok(simulation)
    }

    // ------------------------------------------------------------------
    // Inspection
    // ------------------------------------------------------------------

    /// Time step, seconds.
    pub fn dt(&self) -> f64 {
        self.dt
    }

    /// Number of steps taken.
    pub fn steps(&self) -> u64 {
        self.step
    }

    /// Time of the current state, seconds.
    pub fn time(&self) -> f64 {
        self.step as f64 * self.dt
    }

    /// Time after which no strike or keybed pulse is pending, seconds.
    pub fn last_event_time(&self) -> f64 {
        let strikes = self.action.strikes.iter().map(|s| s.time);
        let impacts = self
            .action
            .impacts
            .iter()
            .map(|i| i.time + self.pulse_length);
        strikes.chain(impacts).fold(0.0, f64::max)
    }

    /// Modal accelerations `äⱼ` of the board at the step completed last
    /// (time `time() − dt`), by centred differences.
    pub fn modal_acceleration(&self) -> &[f64] {
        &self.board.acc[..self.board.n]
    }

    /// Modal velocities `ȧⱼ` of the board at the step completed last.
    pub fn modal_velocity(&self) -> &[f64] {
        &self.board.vel[..self.board.n]
    }

    /// Amplitude of board mode `j` at the current step.
    pub fn board_mode(&self, j: usize) -> f64 {
        self.board.a[j]
    }

    /// Amplitude `qₙ` of mode `mode` (0-based) of string `string` at the
    /// current step.
    pub fn string_mode(&self, string: usize, mode: usize) -> f64 {
        assert!(mode < self.strings.mode_count[string]);
        self.strings.q[self.strings.offset[string] + mode]
    }

    /// Discrete energy of the modes of one string, J. This leaves out the
    /// small terms that couple the string to the bridge; it is the measure
    /// the sleep threshold uses.
    pub fn string_energy(&self, string: usize) -> f64 {
        self.strings.modal_energy(string, self.dt, self.simd)
    }

    /// Number of string polarizations currently simulated.
    pub fn awake_string_count(&self) -> usize {
        self.awake_strings.len()
    }

    /// Whether string `string` is currently simulated.
    pub fn is_awake(&self, string: usize) -> bool {
        self.strings.awake[string]
    }

    /// Number of hammers currently in play.
    pub fn active_hammers(&self) -> usize {
        self.hammers.len()
    }

    /// Total contact force of the hammer of `key` during the last step, N
    /// (zero when the hammer is not in play).
    pub fn hammer_force(&self, key: u8) -> f64 {
        let Some(k) = key.checked_sub(LOWEST_KEY) else {
            return 0.0;
        };
        self.hammers
            .iter()
            .filter(|h| h.key == k as usize)
            .flat_map(|h| h.contacts.iter())
            .map(|c| c.force)
            .sum()
    }

    /// One record per strike started so far, in order of time.
    pub fn strike_log(&self) -> &[StrikeRecord] {
        &self.strike_log
    }

    /// Energy that entered and left the system so far.
    pub fn audit(&self) -> EnergyAudit {
        self.audit
    }

    /// Turn the tracking of modal damping losses and keybed work on or off.
    /// It costs an extra pass over the awake strings per step and is meant
    /// for tests.
    pub fn track_losses(&mut self, on: bool) {
        self.track_losses = on;
        if on {
            self.loss_scratch.resize(self.strings.q.len(), 0.0);
        }
    }

    /// Number of steps in which the contact solve did not converge.
    pub fn contact_solver_failures(&self) -> u64 {
        self.solver_failures
    }

    /// Use the plain Rust loops instead of the vector instructions the CPU
    /// offers. Results differ in the last bits between the two.
    pub fn use_scalar_kernels(&mut self) {
        self.simd = Simd::Scalar;
    }

    /// Choose the instruction set of the inner loops (tests and timing).
    #[cfg(test)]
    pub(crate) fn set_simd(&mut self, simd: Simd) {
        self.simd = simd;
    }

    // ------------------------------------------------------------------
    // Setting state directly (tests and diagnostics)
    // ------------------------------------------------------------------

    /// Set mode `mode` (0-based) of string `string` at the current and the
    /// previous step, and wake the string's key.
    pub fn set_string_mode(&mut self, string: usize, mode: usize, q: f64, q_prev: f64) {
        assert!(mode < self.strings.mode_count[string]);
        let k = self.key_of(string);
        if !self.keys[k].awake {
            self.wake_key(k);
            self.rebuild_awake();
        }
        let i = self.strings.offset[string] + mode;
        self.strings.q[i] = q;
        self.strings.q_prev[i] = q_prev;
        self.strings.update_tilt_sum(string);
    }

    /// Set board mode `j` at the current and the previous step.
    pub fn set_board_mode(&mut self, j: usize, a: f64, a_prev: f64) {
        assert!(j < self.board.n);
        self.board.a[j] = a;
        self.board.a_prev[j] = a_prev;
        for &p in &self.points.list {
            let row = self.board.row(p);
            self.points.w[p] = kernels::dot(row, &self.board.a);
            self.points.w_prev[p] = kernels::dot(row, &self.board.a_prev);
        }
    }

    fn key_of(&self, string: usize) -> usize {
        (self.model.strings[string].key - LOWEST_KEY) as usize
    }

    // ------------------------------------------------------------------
    // Slow controls
    // ------------------------------------------------------------------

    /// Damper lift of key `k` at time `t`.
    fn lift_at(&self, k: usize, t: f64) -> f64 {
        if self.keys[k].has_damper {
            self.action.damper_lift[k].value_at(t).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    /// Re-read the dampers, refresh string coefficients where the lift moved,
    /// and decide which keys are simulated.
    fn control_tick(&mut self, t: f64) {
        for k in 0..self.keys.len() {
            if self.keys[k].awake {
                let energy: f64 = self.keys[k]
                    .strings
                    .iter()
                    .map(|&s| self.strings.modal_energy(s, self.dt, self.simd))
                    .sum();
                self.keys[k].energy = energy;
                if energy > self.energy_reference {
                    self.energy_reference = energy;
                }
            }
        }
        let floor = self.sleep_ratio * self.energy_reference;
        let mut changed = false;
        for k in 0..self.keys.len() {
            if self.keys[k].strings.is_empty() {
                continue;
            }
            let lift = self.lift_at(k, t);
            let key = &mut self.keys[k];
            key.lift = lift;
            let want =
                key.hammer || (self.sympathetic && lift > 0.0) || (key.awake && key.energy > floor);
            let (awake, stale) = (key.awake, key.lift_applied != lift);
            match (awake, want) {
                (false, true) => {
                    self.wake_key(k);
                    changed = true;
                }
                (true, false) => {
                    self.sleep_key(k);
                    changed = true;
                }
                (true, true) => {
                    if stale {
                        self.refresh_key(k);
                    }
                }
                (false, false) => {}
            }
        }
        if changed {
            self.rebuild_awake();
        }
    }

    /// Recompute the coefficients of the strings of key `k` for its lift.
    fn refresh_key(&mut self, k: usize) {
        let lift = self.keys[k].lift;
        for &s in &self.keys[k].strings {
            self.strings.refresh(s, lift, self.dt);
        }
        self.keys[k].lift_applied = lift;
        if self.keys[k].hammer {
            self.solver_dirty = true;
        }
    }

    /// Start simulating the strings of key `k`. The caller rebuilds the
    /// awake lists.
    fn wake_key(&mut self, k: usize) {
        if self.keys[k].lift_applied != self.keys[k].lift {
            self.refresh_key(k);
        }
        self.keys[k].awake = true;
        self.keys[k].energy = 0.0;
        for &s in &self.keys[k].strings {
            self.strings.awake[s] = true;
        }
    }

    /// Stop simulating the strings of key `k` and put them at rest. The
    /// caller rebuilds the awake lists.
    fn sleep_key(&mut self, k: usize) {
        self.keys[k].awake = false;
        self.keys[k].energy = 0.0;
        for &s in &self.keys[k].strings {
            let r = self.strings.range(s);
            self.strings.q[r.clone()].fill(0.0);
            self.strings.q_prev[r].fill(0.0);
            self.strings.tilt_sum[s] = 0.0;
            self.strings.force[s] = 0.0;
            self.strings.awake[s] = false;
        }
    }

    /// Rebuild the lists of awake strings and active bridge points.
    fn rebuild_awake(&mut self) {
        let strings = &self.strings;
        let points = &mut self.points;
        self.awake_strings.clear();
        points.kappa.fill(0.0);
        let was_active = std::mem::take(&mut points.active);
        points.active = vec![false; was_active.len()];
        for s in 0..strings.len() {
            if strings.awake[s] {
                self.awake_strings.push(s);
                let p = strings.point[s];
                points.kappa[p] += strings.k_static[s];
                points.active[p] = true;
            }
        }
        points.list.clear();
        for (p, &was) in was_active.iter().enumerate() {
            if points.active[p] {
                if !was {
                    // A point coming into use: its displacement was not tracked.
                    let row = self.board.row(p);
                    points.w[p] = kernels::dot(row, &self.board.a);
                    points.w_prev[p] = kernels::dot(row, &self.board.a_prev);
                }
                points.slot[p] = points.list.len();
                points.list.push(p);
            } else {
                points.slot[p] = usize::MAX;
            }
        }
        let n = points.list.len();
        let n_points = self.board.n_points;
        points.y_active.clear();
        for &p in &points.list {
            for &r in &points.list {
                points.y_active.push(self.board.y[p * n_points + r]);
            }
        }
        points.w_next.resize(n, 0.0);
        points.g_active.resize(n, 0.0);

        // Sleeping strings keep stiffening the board at their bridge points.
        points.sleep_list.clear();
        points.sleep_kappa.clear();
        if self.board.low > 0 {
            let mut asleep = vec![0.0f64; n_points];
            for s in 0..strings.len() {
                if !strings.awake[s] && strings.mode_count[s] > 0 {
                    asleep[strings.point[s]] += strings.k_static[s];
                }
            }
            for (p, &kappa) in asleep.iter().enumerate() {
                if kappa > 0.0 {
                    points.sleep_list.push(p);
                    points.sleep_kappa.push(kappa);
                }
            }
            if self.board.dense_springs {
                let board = &mut self.board;
                let low = board.low;
                board.spring_matrix.fill(0.0);
                for (&p, &kappa) in points.sleep_list.iter().zip(&points.sleep_kappa) {
                    let row = &board.shapes_low[p * low..(p + 1) * low];
                    for (i, target) in board.spring_matrix.chunks_exact_mut(low).enumerate() {
                        kernels::axpy(self.simd, target, kappa * row[i], row);
                    }
                }
            }
        }
        self.solver_dirty = true;
    }

    // ------------------------------------------------------------------
    // Strikes
    // ------------------------------------------------------------------

    /// Displacement of the strings under contact `strings` along the strike
    /// direction, `Σ w·u(x_H)`, at the current and the previous step.
    fn displacement_under_contact(&self, strings: &[(usize, f64)]) -> (f64, f64) {
        let (mut now, mut before) = (0.0, 0.0);
        for &(s, weight) in strings {
            let p = self.strings.point[s];
            let (modal_now, modal_before) = self.strings.modal_displacement_at_hammer(s);
            now += weight * (self.strings.gamma_xh[s] * self.points.w[p] + modal_now);
            before += weight * (self.strings.gamma_xh[s] * self.points.w_prev[p] + modal_before);
        }
        (now, before)
    }

    /// Start the hammers whose strike falls into the step beginning now.
    fn start_strikes(&mut self) {
        let dt = self.dt;
        while self.next_strike < self.strike_order.len() {
            let strike = self.action.strikes[self.strike_order[self.next_strike]];
            let time = strike.time.max(0.0);
            // The hammer is started at the last step at or before the moment
            // of first touch, still clear of the strings.
            let start_step = (time / dt).floor() as u64;
            if start_step > self.step {
                break;
            }
            self.next_strike += 1;
            let early = (time - self.step as f64 * dt).clamp(0.0, dt);

            let k = (strike.key - LOWEST_KEY) as usize;
            let hammer_model = &self.model.keys[k].hammer;
            if strike.velocity <= 0.0 {
                continue;
            }
            let shift = self.action.una_corda.value_at(strike.time).clamp(0.0, 1.0);
            // Contacts that still meet a string: the una corda shift can take
            // a contact away (stiffness zero), and strings without modes are
            // left out.
            let mut contacts: Vec<Contact> = hammer_model
                .contacts
                .iter()
                .map(|c| Contact {
                    felt: Felt {
                        stiffness: c.stiffness
                            * (1.0 + shift * (c.una_corda_stiffness_scale - 1.0)),
                        exponent: hammer_model.exponent,
                        hysteresis: hammer_model.hysteresis,
                    },
                    strings: c
                        .strings
                        .iter()
                        .copied()
                        .filter(|&(s, _)| self.strings.mode_count[s] > 0)
                        .collect(),
                    xi: 0.0,
                    xi_prev: 0.0,
                    force: 0.0,
                })
                .filter(|c| c.felt.stiffness > 0.0 && !c.strings.is_empty())
                .collect();
            if contacts.is_empty() {
                continue;
            }

            // A hammer of the same key still in play is replaced.
            if let Some(old) = self.hammers.iter().position(|h| h.key == k) {
                self.remove_hammer(old);
            }
            if !self.keys[k].awake {
                self.wake_key(k);
                self.rebuild_awake();
            }

            // The hammer touches the string that stands highest at the
            // moment of the strike and comes from below it at constant speed.
            let mut top = f64::NEG_INFINITY;
            let mut under = Vec::with_capacity(contacts.len());
            for contact in &contacts {
                let u = self.displacement_under_contact(&contact.strings);
                top = top.max(u.0);
                under.push(u);
            }
            let eta = top - strike.velocity * early;
            let eta_prev = eta - strike.velocity * dt;
            let mut felt_energy = 0.0;
            for (contact, u) in contacts.iter_mut().zip(&under) {
                contact.xi = eta - u.0;
                contact.xi_prev = eta_prev - u.1;
                felt_energy += 0.5
                    * (contact.felt.potential(contact.xi)
                        + contact.felt.potential(contact.xi_prev));
            }
            let kinetic = 0.5 * hammer_model.mass * strike.velocity * strike.velocity;
            self.audit.injected += kinetic + felt_energy;
            self.strike_log.push(StrikeRecord {
                key: strike.key,
                time: strike.time,
                velocity: strike.velocity,
                energy_in: kinetic + felt_energy,
                contact_start: None,
                contact_end: None,
                peak_force: 0.0,
                impulse: 0.0,
                hysteresis_loss: 0.0,
                rebound_velocity: None,
            });
            self.hammers.push(Hammer {
                key: k,
                mass: hammer_model.mass,
                eta,
                eta_prev,
                contacts,
                record: self.strike_log.len() - 1,
                start_step: self.step,
                released: false,
            });
            self.keys[k].hammer = true;
            self.solver_dirty = true;
        }
    }

    /// Take hammer `index` out of the simulation, with whatever energy it holds.
    fn remove_hammer(&mut self, index: usize) {
        let hammer = self.hammers.swap_remove(index);
        let velocity = (hammer.eta - hammer.eta_prev) / self.dt;
        let mut energy = 0.5 * hammer.mass * velocity * velocity;
        for contact in &hammer.contacts {
            energy += 0.5
                * (contact.felt.potential(contact.xi) + contact.felt.potential(contact.xi_prev));
            for &(s, _) in &contact.strings {
                self.strings.force[s] = 0.0;
            }
        }
        self.audit.hammer_removed += energy;
        self.strike_log[hammer.record].rebound_velocity = Some(velocity);
        self.keys[hammer.key].hammer = false;
        self.solver_dirty = true;
    }

    /// Rebuild the compliance matrix of the contact solve for the hammers in
    /// play.
    ///
    /// A unit force on contact `j` during a step lowers compression `i` at
    /// the next step through three paths: the hammer they share recoils
    /// (`dt²/m`), the string under the contact rises (`Σ bₙ·(2/(μL))·hₙ²`),
    /// and the board moves under every string (`γg·Y·γg`).
    fn rebuild_solver(&mut self) {
        self.solver_owner.clear();
        for (h, hammer) in self.hammers.iter().enumerate() {
            for c in 0..hammer.contacts.len() {
                self.solver_owner.push((h, c));
            }
        }
        let n = self.solver_owner.len();
        self.solver.resize(n);
        let strings = &self.strings;
        let n_points = self.board.n_points;
        for i in 0..n {
            let (hi, ci) = self.solver_owner[i];
            let contact_i = &self.hammers[hi].contacts[ci];
            self.solver.felt[i] = contact_i.felt;
            self.solver.force[i] = contact_i.force;
            for j in 0..n {
                let (hj, cj) = self.solver_owner[j];
                let contact_j = &self.hammers[hj].contacts[cj];
                let mut a = if hi == hj {
                    self.dt * self.dt / self.hammers[hi].mass
                } else {
                    0.0
                };
                for &(s, ws) in &contact_i.strings {
                    for &(r, wr) in &contact_j.strings {
                        if s == r {
                            a += ws * wr * strings.compliance[s];
                        }
                        a += ws
                            * wr
                            * strings.gg[s]
                            * strings.gg[r]
                            * self.board.y[strings.point[s] * n_points + strings.point[r]];
                    }
                }
                self.solver.compliance[i * n + j] = a;
            }
        }
        self.solver_dirty = false;
    }

    // ------------------------------------------------------------------
    // Keybed pulses
    // ------------------------------------------------------------------

    /// Fraction of a pulse's impulse delivered `tau` seconds after its start:
    /// the integral of a half sine of length `pulse_length`.
    fn pulse_fraction(&self, tau: f64) -> f64 {
        if tau <= 0.0 {
            0.0
        } else if tau >= self.pulse_length {
            1.0
        } else {
            0.5 * (1.0 - (PI * tau / self.pulse_length).cos())
        }
    }

    /// Keybed force during the current step, N: every pulse averaged over
    /// the interval `[t − dt/2, t + dt/2]`, so that the forces of all steps
    /// times `dt` add up to the impulse exactly wherever the pulse starts.
    fn keybed_force(&mut self) -> f64 {
        let dt = self.dt;
        let t = self.step as f64 * dt;
        let (lo, hi) = (t - 0.5 * dt, t + 0.5 * dt);
        while self.next_impact < self.impact_order.len() {
            let impact = self.action.impacts[self.impact_order[self.next_impact]];
            if impact.time >= hi {
                break;
            }
            self.next_impact += 1;
            self.pulses.push(Pulse {
                start: impact.time,
                impulse: impact.impulse,
            });
        }
        if self.pulses.is_empty() {
            return 0.0;
        }
        let mut force = 0.0;
        let mut i = 0;
        while i < self.pulses.len() {
            let (start, impulse) = (self.pulses[i].start, self.pulses[i].impulse);
            force +=
                impulse * (self.pulse_fraction(hi - start) - self.pulse_fraction(lo - start)) / dt;
            if lo - start >= self.pulse_length {
                self.pulses.swap_remove(i);
            } else {
                i += 1;
            }
        }
        force
    }

    // ------------------------------------------------------------------
    // The step
    // ------------------------------------------------------------------

    /// Advance the instrument by one time step.
    pub fn step(&mut self) {
        if self.step.is_multiple_of(self.control_interval) {
            self.control_tick(self.step as f64 * self.dt);
        }
        self.start_strikes();
        if !self.hammers.is_empty() && self.solver_dirty {
            self.rebuild_solver();
        }
        let keybed_force = self.keybed_force();
        self.advance(keybed_force);
        self.finish_hammers();
        self.step += 1;
    }

    /// Advance by `n` steps.
    pub fn run(&mut self, n: u64) {
        for _ in 0..n {
            self.step();
        }
    }

    /// Drop the hammers that have left their strings.
    fn finish_hammers(&mut self) {
        if self.hammers.is_empty() {
            return;
        }
        let timeout = (HAMMER_TIMEOUT_S / self.dt) as u64;
        let mut i = 0;
        while i < self.hammers.len() {
            let hammer = &self.hammers[i];
            if hammer.released || self.step - hammer.start_step > timeout {
                self.remove_hammer(i);
            } else {
                i += 1;
            }
        }
    }

    /// The contact forces of this step and their effect on the board.
    ///
    /// On entry `points.w_next` holds the board displacement at the next
    /// step without contact forces. The compressions the same step would
    /// produce follow from it; the solver then finds the forces, and their
    /// reaction is added to the board's modal forces and to `w_next`.
    fn hammer_phase(&mut self) {
        let dt = self.dt;
        let inv_dt2 = 1.0 / (dt * dt);
        let strings = &mut self.strings;
        let points = &mut self.points;
        let board = &mut self.board;
        let n_active = points.list.len();

        // Compressions at the next step if no contact force acted.
        for (i, &(h, c)) in self.solver_owner.iter().enumerate() {
            let hammer = &self.hammers[h];
            let contact = &hammer.contacts[c];
            let mut under = 0.0;
            for &(s, weight) in &contact.strings {
                let p = strings.point[s];
                let w_next = points.w_next[points.slot[p]];
                let accel = ((w_next - points.w[p]) - (points.w[p] - points.w_prev[p])) * inv_dt2;
                let r = strings.range(s);
                let modal = kernels::free_response(
                    &strings.h[r.clone()],
                    &strings.a1[r.clone()],
                    &strings.a2[r.clone()],
                    &strings.q[r.clone()],
                    &strings.q_prev[r],
                );
                under +=
                    weight * (modal + strings.gamma_xh[s] * w_next + strings.h_beta[s] * accel);
                strings.force[s] = 0.0;
            }
            self.solver.xi_star[i] = 2.0 * hammer.eta - hammer.eta_prev - under;
            self.solver.xi_prev[i] = contact.xi_prev;
        }

        if !self.solver.solve(dt) {
            self.solver_failures += 1;
        }

        // Apply the forces: to the strings (used by the string loop), to the
        // bridge, and to the hammers.
        for (i, &(h, c)) in self.solver_owner.iter().enumerate() {
            let force = self.solver.force[i];
            let next = self.solver.x[i];
            let contact = &mut self.hammers[h].contacts[c];
            let loss = 0.5 * force * (next - contact.xi_prev)
                - 0.5 * (contact.felt.potential(next) - contact.felt.potential(contact.xi_prev));
            self.audit.hysteresis_loss += loss;
            self.strike_log[self.hammers[h].record].hysteresis_loss += loss;
            let contact = &mut self.hammers[h].contacts[c];
            contact.force = force;
            contact.xi_prev = contact.xi;
            contact.xi = next;
            if force != 0.0 {
                for &(s, weight) in &contact.strings {
                    let on_string = weight * force;
                    strings.force[s] += on_string;
                    let p = strings.point[s];
                    points.hammer_g[p] += strings.gg[s] * on_string;
                    if !points.hammer_marked[p] {
                        points.hammer_marked[p] = true;
                        points.hammer_points.push(p);
                    }
                }
            }
        }
        for k in 0..points.hammer_points.len() {
            let p = points.hammer_points[k];
            let g = points.hammer_g[p];
            points.hammer_g[p] = 0.0;
            points.hammer_marked[p] = false;
            kernels::axpy(
                self.simd,
                &mut board.proj,
                g,
                &board.shapes[p * board.n_pad..(p + 1) * board.n_pad],
            );
            let column = points.slot[p];
            for i in 0..n_active {
                points.w_next[i] += points.y_active[i * n_active + column] * g;
            }
        }
        points.hammer_points.clear();

        let time = self.step as f64 * dt;
        let release_distance = self.release_distance;
        for hammer in &mut self.hammers {
            let total: f64 = hammer.contacts.iter().map(|c| c.force).sum();
            let next = 2.0 * hammer.eta - hammer.eta_prev - dt * dt / hammer.mass * total;
            hammer.eta_prev = hammer.eta;
            hammer.eta = next;
            let record = &mut self.strike_log[hammer.record];
            if total > 0.0 {
                record.contact_start.get_or_insert(time);
                record.contact_end = Some(time);
                record.peak_force = record.peak_force.max(total);
                record.impulse += total * dt;
            }
            hammer.released = total == 0.0
                && hammer
                    .contacts
                    .iter()
                    .all(|c| c.xi < -release_distance && c.xi_prev <= 0.0);
        }
    }
}

impl Simulation<'_> {
    /// One step of strings and board; see the module documentation.
    fn advance(&mut self, keybed_force: f64) {
        let dt = self.dt;
        let inv_dt2 = 1.0 / (dt * dt);
        let simd = self.simd;

        // Bridge forces from the awake strings.
        {
            let (points, strings) = (&mut self.points, &self.strings);
            for &p in &points.list {
                points.g[p] = -points.kappa[p] * points.w[p];
            }
            for &s in &self.awake_strings {
                points.g[strings.point[s]] += strings.g_coef[s] * strings.tilt_sum[s];
            }
            for (slot, &p) in points.list.iter().enumerate() {
                points.g_active[slot] = points.g[p];
            }
        }

        // Board without bridge forces, then one pass over the shapes of the
        // active bridge points: displacement of `base` there, and the
        // projection of the bridge forces on the modes.
        {
            let (board, points) = (&mut self.board, &mut self.points);
            kernels::board_base(
                simd,
                &board.a,
                &board.a_prev,
                &board.a1,
                &board.a2,
                &board.gain_keybed,
                keybed_force,
                &mut board.base,
            );
            if !points.sleep_list.is_empty() {
                // Tilt stiffness of the sleeping strings, on the low modes.
                let low = board.low;
                board.spring.fill(0.0);
                if board.dense_springs {
                    kernels::add_matvec(
                        simd,
                        &board.spring_matrix,
                        low,
                        &board.a[..low],
                        &mut board.spring,
                    );
                    for j in 0..low {
                        board.base[j] -= board.gain[j] * board.spring[j];
                    }
                } else {
                    kernels::spring_pass(
                        simd,
                        &board.shapes_low,
                        low,
                        &points.sleep_list,
                        &points.sleep_kappa,
                        &board.a[..low],
                        &mut board.spring,
                    );
                    for j in 0..low {
                        board.base[j] += board.gain[j] * board.spring[j];
                    }
                }
            }
            board.proj.fill(0.0);
            kernels::bridge_pass(
                simd,
                &board.shapes,
                board.n_pad,
                &points.list,
                &points.g_active,
                &board.base,
                &mut board.proj,
                &mut points.w_next,
            );
            kernels::add_matvec(
                simd,
                &points.y_active,
                points.list.len(),
                &points.g_active,
                &mut points.w_next,
            );
        }

        if !self.hammers.is_empty() {
            self.hammer_phase();
        }

        // Board.
        {
            let board = &mut self.board;
            kernels::board_advance(
                simd,
                &board.base,
                &board.gain,
                &board.proj,
                &board.a,
                &mut board.a_prev,
                &mut board.acc,
                &mut board.vel,
                inv_dt2,
                0.5 / dt,
            );
            std::mem::swap(&mut board.a, &mut board.a_prev);
            if self.track_losses {
                // Work of the keybed force and loss to modal damping over
                // this step, both with the centred velocity.
                let mut work = 0.0;
                let mut loss = 0.0;
                for j in 0..board.n {
                    let v = board.vel[j];
                    work += board.keybed[j] * v;
                    loss += 2.0 * board.mass[j] * resonator::damping_dt(board.a2[j]) * v * v;
                }
                self.audit.keybed_work += keybed_force * dt * work;
                self.audit.damping_loss += loss;
            }
        }

        // Bridge accelerations.
        {
            let points = &mut self.points;
            for i in 0..points.list.len() {
                let p = points.list[i];
                let next = points.w_next[i];
                points.accel[p] =
                    ((next - points.w[p]) - (points.w[p] - points.w_prev[p])) * inv_dt2;
                points.w_prev[p] = points.w[p];
                points.w[p] = next;
            }
        }

        // Strings.
        {
            let strings = &mut self.strings;
            if self.track_losses {
                self.loss_scratch.copy_from_slice(&strings.q_prev);
            }
            kernels::step_strings(
                simd,
                StringLoop {
                    offset: &strings.offset,
                    awake: &self.awake_strings,
                    point: &strings.point,
                    accel: &self.points.accel,
                    w_coef: &strings.w_coef,
                    f_coef: &strings.f_coef,
                    force: &strings.force,
                    q: &strings.q,
                    q_prev: &mut strings.q_prev,
                    a1: &strings.a1,
                    a2: &strings.a2,
                    c: &strings.c,
                    h: &strings.h,
                    tilt_sum: &mut strings.tilt_sum,
                },
            );
            if self.track_losses {
                let mut loss = 0.0;
                for &s in &self.awake_strings {
                    let mut sum = 0.0;
                    for i in strings.offset[s]..strings.offset[s] + strings.mode_count[s] {
                        let v = (strings.q_prev[i] - self.loss_scratch[i]) * (0.5 / dt);
                        sum += resonator::damping_dt(strings.a2[i]) * v * v;
                    }
                    loss += strings.mu[s] * strings.length[s] * sum;
                }
                self.audit.damping_loss += loss;
            }
            std::mem::swap(&mut strings.q, &mut strings.q_prev);
        }
    }
}
