//! Coupled tuning: the tension that makes a key sound on its target with the
//! strings on the soundboard.
//!
//! The tuning rules of [`super::tuning`] place the partials of strings with
//! rigid ends. On the instrument the bridge yields. In the formulation the
//! solver uses (DESIGN.md 6.1), a string attached at a bridge point with
//! displacement `w` moves as a rigid tilt plus fixed-end modes,
//!
//! ```text
//! u(x,t) = γ·(x/L)·w(t) + Σₙ qₙ(t)·sin(kₙ·x)
//! q̈ₙ + 2σₙ·q̇ₙ + ωₙ²·qₙ = −(2γcₙ/L)·ẅ,          cₙ = (−1)ⁿ⁺¹·L/(nπ)
//! G = γ·[ −μγ·m̃·ẅ − μ·Σₙ cₙ·q̈ₙ − (T/L)·γ·w ],   m̃ = Σₙ 2cₙ²/L
//! ```
//!
//! with `G` the force on the bridge and `m̃` the tilt mass the retained modes
//! represent. For motion `e^{st}` the modes follow the bridge,
//! `qₙ = −(2γcₙ/L)·s²·w/(s² + 2σₙs + ωₙ²)`, and the string acts on the bridge
//! as a dynamic stiffness, `G = −S(s)·w`:
//!
//! ```text
//! S(s) = γ²·[ T/L + μ·s²·Σₙ (2cₙ²/L)·(ωₙ² + 2σₙ·s)/(s² + 2σₙ·s + ωₙ²) ]
//! ```
//!
//! Without damping and at `s = iω` this is
//! `γ²·[T/L − μω²·Σₙ (2cₙ²/L)·ωₙ²/(ωₙ² − ω²)]`, which for an ideal string
//! with all its modes is `γ²·T·k·cot(kL)`, the textbook stiffness of a string
//! driven at one end.
//!
//! The board answers a force at bridge point `p` with the receptance
//! `R_pp(s)` (displacement per force). With modal coordinates `a`, modal
//! stiffness `D(s) = diag(Mⱼ·(s² + 2σⱼ·s + ωⱼ²))` and bridge shapes `Φ`, the
//! board carrying the strings of all the other keys obeys
//!
//! ```text
//! [ D(s) + P·Φᵀ·κ·Φ·P + Φ_Oᵀ·S_O(s)·Φ_O ]·a = Φ_pᵀ·G,      R_pp = Φ_p·[…]⁻¹·Φ_pᵀ
//! ```
//!
//! The second term is the tension stiffness `κ = Σ γ²·T/L` of the strings
//! the solver does not simulate (damped strings of keys that are not held),
//! which it keeps on the lowest board modes only (`P` projects on them, see
//! `SolverConfig::sleeping_stiffness_tolerance`). The third term is the full
//! dynamic stiffness of the strings that always ring along: those of the keys
//! without dampers. The modes of the coupled system are the roots of
//!
//! ```text
//! 1/R_pp(s) + Σ_{strings of the key} S(s) = 0
//! ```
//!
//! at complex `s = iω − σ`: frequency `ω`, decay rate `σ`. The roots in
//! which the bridge stands still (strings of a unison moving against each
//! other) are not among them; they keep the rigid-end frequencies and make
//! up the aftersound.
//!
//! Tuning a key is the inverse problem: find the common rigid-end tuning of
//! its strings for which a root has the target frequency. Damping cannot be
//! left out of it. Near a soundboard resonance the real and the imaginary
//! part of `1/R` are of the same size, and the frequency of a mode that
//! loses a few percent of its energy per cycle to the board differs from the
//! undamped estimate by up to two cents.
//!
//! # What is tuned and what is not
//!
//! One partial per key (`coupled_partial` of the configuration) is put on
//! the frequency the tuning rule gave it. The tension is the only handle, so
//! every other partial of the key moves by the same interval, and so do the
//! modes in which the bridge stands still: the aftersound of a corrected key
//! lies off the target by the correction. The random mistuning of the
//! unison is applied afterwards, around the corrected tuning.
//!
//! The load on the board is that of one held key and no pedal, as the solver
//! simulates it. With the sustain pedal down every string rings along with
//! its full dynamics and the board is a different one.
//!
//! # Keys on a soundboard resonance
//!
//! Where a resonance of the loaded board lies within the coupling strength
//! of a partial, string and board share two modes, one on either side of
//! the resonance. No tension brings a string-like mode into the gap between
//! them: a root placed there is mostly board motion, and the strings sound
//! elsewhere. The search therefore also returns how far the placed mode
//! follows the tuning of the strings, `∂ ln ω/∂ ln f₁`: one for a string
//! mode, a half at an even split, towards zero for a board mode. Without
//! damping this is the share of the mode's energy that is string motion.
//! Below `coupled_min_string_share` the key keeps its rigid-end tuning, at
//! which the two modes straddle the target.

use std::f64::consts::PI;

use rayon::prelude::*;
use rustfft::num_complex::Complex64;

use crate::config::{PianoConfig, SolverConfig, StretchRule, StringsConfig, TuningConfig};
use crate::stage::BoardModel;

use super::scale::{KEY_COUNT, KeyScale};
use super::strings::partial_count;
use super::tuning::{cents, cents_to_ratio, octave_match};

/// The solver pads its board mode arrays to this many entries and keeps the
/// tension stiffness of sleeping strings on a whole number of such blocks
/// (`BOARD_PAD` of the solver's kernels). A test compares the count used
/// here with the solver's.
const SOLVER_BOARD_PAD: usize = 32;

/// How the tuning of one key ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The coupled mode of the reference partial sounds on its target.
    Tuned,
    /// The mode that would sound on the target is more soundboard than
    /// string: a board resonance lies almost on the target. The key keeps
    /// its rigid-end tuning.
    Hybrid,
    /// The correction would exceed `coupled_max_correction_cents`. The key
    /// keeps its rigid-end tuning.
    TooFar,
    /// No coupled mode of the reference partial was found near the target.
    /// The key keeps its rigid-end tuning.
    NoSolution,
    /// The key has no string with a partial below the frequency limit.
    Silent,
    /// Coupled tuning is switched off.
    Off,
}

/// The coupled tuning of one key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyTuning {
    /// MIDI key number.
    pub key: u8,
    /// The partial that is put on its target (1-based).
    pub partial: u32,
    /// Where the tuning rule places that partial, Hz.
    pub target_hz: f64,
    /// Interval by which the rigid-end tuning of the key's strings is moved,
    /// cents. Zero unless the outcome is [`Outcome::Tuned`].
    pub correction_cents: f64,
    /// Decay rate of the coupled mode that was found, 1/s.
    pub decay: Option<f64>,
    /// How far that mode follows the tuning of the strings,
    /// `∂ ln ω/∂ ln f₁`: about the share of its energy that is string
    /// motion (one for a string mode, towards zero for a board mode).
    pub string_share: Option<f64>,
    /// What was done.
    pub outcome: Outcome,
}

impl KeyTuning {
    /// The factor on the rigid-end first partial of the key's strings.
    pub fn ratio(&self) -> f64 {
        cents_to_ratio(self.correction_cents)
    }
}

/// The partial of `key` that the coupled tuning puts on its target
/// (`coupled_partial` of the configuration, as a whole number).
pub fn reference_partial(tuning: &TuningConfig, key: u8) -> u32 {
    tuning.coupled_partial.eval_key(key).round().max(1.0) as u32
}

/// The partial of `key` the tuning rule itself listens to when it sets the
/// key: the first partial in the temperament octave and for keys tuned
/// upwards from it (and for every key in equal temperament), the lower-note
/// partial of the octave match for keys tuned downwards.
pub fn listened_partial(tuning: &TuningConfig, key: u8) -> u32 {
    if tuning.stretch == StretchRule::EqualTemperament {
        return 1;
    }
    match octave_match(tuning, key) {
        Some(m) if key < m.reference => m.lower_partial,
        Some(m) => m.upper_partial,
        None => 1,
    }
}

// ---------------------------------------------------------------------------
// Small dense complex linear algebra
// ---------------------------------------------------------------------------

/// LU factorization with partial pivoting of the row-major `n × n` matrix
/// `a`, in place. Returns the row permutation.
pub(super) fn lu_factor(a: &mut [Complex64], n: usize) -> Vec<usize> {
    let mut pivots = Vec::with_capacity(n);
    for col in 0..n {
        let mut best = col;
        for row in col + 1..n {
            if a[row * n + col].norm_sqr() > a[best * n + col].norm_sqr() {
                best = row;
            }
        }
        pivots.push(best);
        if best != col {
            for j in 0..n {
                a.swap(col * n + j, best * n + j);
            }
        }
        let pivot = a[col * n + col];
        for row in col + 1..n {
            let factor = a[row * n + col] / pivot;
            a[row * n + col] = factor;
            if factor != Complex64::ZERO {
                for j in col + 1..n {
                    let above = a[col * n + j];
                    a[row * n + j] -= factor * above;
                }
            }
        }
    }
    pivots
}

/// Solve `A·x = b` with the factorization of [`lu_factor`]; `b` becomes `x`.
pub(super) fn lu_solve(lu: &[Complex64], pivots: &[usize], b: &mut [Complex64]) {
    let n = pivots.len();
    for (i, &p) in pivots.iter().enumerate() {
        b.swap(i, p);
    }
    for i in 1..n {
        let mut sum = b[i];
        for j in 0..i {
            sum -= lu[i * n + j] * b[j];
        }
        b[i] = sum;
    }
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in i + 1..n {
            sum -= lu[i * n + j] * b[j];
        }
        b[i] = sum / lu[i * n + i];
    }
}

// ---------------------------------------------------------------------------
// The strings of one key
// ---------------------------------------------------------------------------

/// The strings of one key as the bridge feels them, as a function of their
/// common rigid-end tuning. `x` is the natural logarithm of the factor on
/// the planned first partial; complex values continue the functions
/// analytically, which the root search uses.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Unison {
    length: f64,
    linear_density: f64,
    /// `C = π²·EI/(4·L⁴·μ)` of the scale, Hz².
    stiffness_term: f64,
    /// Planned rigid-end first partial of the vertical polarization, Hz.
    plan_hz: f64,
    loss_constant: f64,
    loss_quadratic: f64,
    /// Number of strings, and of their partials below the frequency limit
    /// at the planned tuning, per polarization.
    vertical: usize,
    vertical_modes: usize,
    horizontal: usize,
    horizontal_modes: usize,
    /// `γ²` of the horizontal polarization.
    horizontal_coupling: f64,
    /// Square of the frequency ratio of the horizontal polarization.
    horizontal_ratio2: f64,
}

impl Unison {
    pub(crate) fn new(strings: &StringsConfig, scale: &KeyScale, plan_hz: f64) -> Unison {
        let tension = scale.tension_for_first_partial(plan_hz);
        let horizontal_ratio = cents_to_ratio(strings.horizontal_detune_cents);
        let live = tension > 0.0 && tension.is_finite();
        let count = |ratio: f64| {
            if live {
                partial_count(strings, scale, tension, ratio)
            } else {
                0
            }
        };
        let (vertical_modes, horizontal_modes) = (count(1.0), count(horizontal_ratio));
        let horizontal = if strings.horizontal_polarization && horizontal_modes > 0 {
            scale.string_count
        } else {
            0
        };
        Unison {
            length: scale.length,
            linear_density: scale.linear_density,
            stiffness_term: scale.stiffness_term(),
            plan_hz,
            loss_constant: strings.loss_constant.eval_key(scale.key),
            loss_quadratic: strings.loss_quadratic.eval_key(scale.key),
            vertical: if vertical_modes > 0 {
                scale.string_count
            } else {
                0
            },
            vertical_modes,
            horizontal,
            horizontal_modes: if horizontal > 0 { horizontal_modes } else { 0 },
            horizontal_coupling: strings.horizontal_bridge_coupling.powi(2),
            horizontal_ratio2: horizontal_ratio * horizontal_ratio,
        }
    }

    /// Whether the solver simulates any string of the key.
    fn is_live(&self) -> bool {
        self.vertical > 0 || self.horizontal > 0
    }

    /// `f₀² = f₁² − C` at tuning `x`, Hz²: the square of the fundamental of
    /// the string without stiffness.
    fn ideal_square(&self, x: Complex64) -> Complex64 {
        (2.0 * x).exp() * (self.plan_hz * self.plan_hz) - self.stiffness_term
    }

    /// `ωₙ²` of vertical partial `n` at tuning `x`.
    fn omega2(&self, x: Complex64, n: usize) -> Complex64 {
        let n2 = (n * n) as f64;
        (self.ideal_square(x) * n2 + n2 * n2 * self.stiffness_term) * (4.0 * PI * PI)
    }

    /// Decay rate of a partial with squared angular frequency `omega2`.
    fn decay(&self, omega2: Complex64) -> Complex64 {
        omega2 * self.loss_quadratic + self.loss_constant
    }

    /// Tension stiffness `Σ γ²·T/L` of the key's strings at tuning `x`, N/m.
    fn static_stiffness(&self, x: f64) -> f64 {
        let tension = 4.0
            * self.length
            * self.length
            * self.linear_density
            * self.ideal_square(Complex64::new(x, 0.0)).re;
        (self.vertical as f64 + self.horizontal as f64 * self.horizontal_coupling) * tension
            / self.length
    }

    /// `Σₙ (1/n²)·(ωₙ² + 2σₙ·s)/(s² + 2σₙ·s + ωₙ²)` over the first `count`
    /// partials of one polarization, whose frequencies are those of the
    /// vertical one times `√ratio2`. Partial `skip` is left out (0: none).
    fn mode_sum(
        &self,
        s: Complex64,
        ideal_square: Complex64,
        ratio2: f64,
        count: usize,
        skip: usize,
    ) -> Complex64 {
        let scale = 4.0 * PI * PI * ratio2;
        let mut sum = Complex64::ZERO;
        for n in (1..=count).filter(|&n| n != skip) {
            let n2 = (n * n) as f64;
            let omega2 = (ideal_square * n2 + n2 * n2 * self.stiffness_term) * scale;
            let damping = self.decay(omega2) * s * 2.0;
            sum += (omega2 + damping) / (s * s + damping + omega2) / n2;
        }
        sum
    }

    /// Dynamic stiffness `Σ S(s)` of all strings of the key at tuning `x`, N/m.
    pub(crate) fn stiffness(&self, s: Complex64, x: Complex64) -> Complex64 {
        self.stiffness_without(s, x, 0)
    }

    /// [`Self::stiffness`] without the terms of partial `skip` (0: none).
    fn stiffness_without(&self, s: Complex64, x: Complex64, skip: usize) -> Complex64 {
        let ideal_square = self.ideal_square(x);
        let tension = ideal_square * (4.0 * self.length * self.length * self.linear_density);
        // 2cₙ²/L = 2L/(n²π²).
        let inertia = s * s * (self.linear_density * 2.0 * self.length / (PI * PI));
        let mut total = Complex64::ZERO;
        if self.vertical > 0 {
            let sum = self.mode_sum(s, ideal_square, 1.0, self.vertical_modes, skip);
            total += (tension / self.length + inertia * sum) * self.vertical as f64;
        }
        if self.horizontal > 0 {
            let ratio2 = self.horizontal_ratio2;
            let sum = self.mode_sum(s, ideal_square, ratio2, self.horizontal_modes, skip);
            total += (tension / self.length + inertia * sum)
                * (self.horizontal as f64 * self.horizontal_coupling);
        }
        total
    }

    /// The tuning `x` for which `board + stiffness(s, x) = 0`, on the branch
    /// where vertical partial `n` carries the motion.
    ///
    /// Near that partial the stiffness is dominated by two terms that vary
    /// quickly with the tuning, those of partial `n` in the two
    /// polarizations, `a·(W + 2σs)/(s² + 2σs + W)` with `W = ωₙ²`. Keeping
    /// everything else at its planned value leaves a quadratic equation for
    /// `W`. One of its roots is the mode in which the two polarizations move
    /// against each other; it lies next to the pole of the horizontal one,
    /// which touches the bridge lightly. The other root is the starting
    /// value, and Newton's method on the full expression finishes.
    pub(crate) fn tuning_for(&self, s: Complex64, board: Complex64, n: usize) -> Option<Complex64> {
        let zero = Complex64::ZERO;
        let n2 = (n * n) as f64;
        let per_string = s * s * (self.linear_density * 2.0 * self.length / (PI * PI * n2));
        let a_v = per_string * self.vertical as f64;
        let a_h = if n <= self.horizontal_modes {
            per_string * (self.horizontal as f64 * self.horizontal_coupling)
        } else {
            zero
        };
        let ratio = self.horizontal_ratio2;
        let omega2 = self.omega2(zero, n);
        let d_v = self.decay(omega2) * s * 2.0;
        let d_h = self.decay(omega2 * ratio) * s * 2.0;
        let (p_v, p_h) = (s * s + d_v, s * s + d_h);
        // Everything but those terms, at the planned tuning.
        let rest = board + self.stiffness_without(s, zero, n);
        // rest·(P_v + W)·(P_h + rW) + a_v·(W + D_v)·(P_h + rW) + a_h·(rW + D_h)·(P_v + W) = 0.
        let c2 = (rest + a_v + a_h) * ratio;
        let c1 = rest * (p_h + p_v * ratio) + a_v * (p_h + d_v * ratio) + a_h * (p_v * ratio + d_h);
        let c0 = rest * p_v * p_h + a_v * d_v * p_h + a_h * d_h * p_v;
        let w = if a_h == zero {
            -(rest * p_v + a_v * d_v) / (rest + a_v)
        } else {
            let root = (c1 * c1 - c2 * c0 * 4.0).sqrt();
            let (w1, w2) = ((-c1 + root) / (c2 * 2.0), (-c1 - root) / (c2 * 2.0));
            // The root farther from the horizontal pole.
            if (w1 * ratio + p_h).norm_sqr() >= (w2 * ratio + p_h).norm_sqr() {
                w1
            } else {
                w2
            }
        };
        let ideal_square = (w / (4.0 * PI * PI) - n2 * n2 * self.stiffness_term) / n2;
        let mut x =
            ((ideal_square + self.stiffness_term) / (self.plan_hz * self.plan_hz)).ln() * 0.5;

        let f = |x: Complex64| board + self.stiffness(s, x);
        let h = 1.0e-7;
        for _ in 0..50 {
            if !(x.re.is_finite() && x.im.is_finite()) {
                return None;
            }
            let slope = (f(x + h) - f(x - h)) / (2.0 * h);
            let mut step = f(x) / slope;
            // No step beyond half a semitone.
            let size = step.norm();
            if size > 0.03 {
                step *= 0.03 / size;
            }
            x -= step;
            if size < 1.0e-14 {
                return Some(x);
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// The loaded soundboard
// ---------------------------------------------------------------------------

/// The soundboard carrying the strings of all keys, as the solver treats
/// them while they are not played.
pub(crate) struct LoadedBoard<'a> {
    board: &'a BoardModel,
    unisons: &'a [Unison],
    /// Tuning `x` of every key.
    tuning: &'a [f64],
    /// Number of leading board modes on which sleeping strings keep their
    /// tension stiffness.
    pub(crate) low: usize,
    /// Tension stiffness of the sleeping strings of each key, N/m (zero for
    /// keys that ring along and for silent keys).
    sleeping: Vec<f64>,
    /// `Σ κ·φ·φᵀ` over all sleeping keys on the low modes, `low × low`.
    spring: Vec<f64>,
    /// Keys whose strings always ring along.
    ringing: Vec<usize>,
    /// Whether the sleeping strings are attached point by point instead of
    /// through `spring`.
    by_points: bool,
}

impl<'a> LoadedBoard<'a> {
    /// `damped[k]` tells whether key `k` has a damper. Keys without one ring
    /// along whenever the solver simulates sympathetic strings.
    pub(crate) fn new(
        board: &'a BoardModel,
        unisons: &'a [Unison],
        tuning: &'a [f64],
        damped: &[bool],
        solver: &SolverConfig,
    ) -> Self {
        let shapes = &board.bridge_shapes;
        let n = board.modes.len();
        let stiffness: Vec<f64> = unisons
            .iter()
            .zip(tuning)
            .map(|(u, &x)| {
                if u.is_live() {
                    u.static_stiffness(x)
                } else {
                    0.0
                }
            })
            .collect();

        // The solver's rule (`sleeping_stiffness_modes`): up to the last
        // mode whose stiffness all strings together raise by more than the
        // tolerance, rounded up to its padding.
        let mut count = 0;
        for (j, mode) in board.modes.iter().enumerate() {
            let added: f64 = stiffness
                .iter()
                .enumerate()
                .map(|(k, kappa)| kappa * shapes.get(k, j) * shapes.get(k, j))
                .sum();
            if added > solver.sleeping_stiffness_tolerance * mode.mass * mode.omega * mode.omega {
                count = j + 1;
            }
        }
        let low = count.next_multiple_of(SOLVER_BOARD_PAD).min(n);

        let mut sleeping = vec![0.0; unisons.len()];
        let mut ringing = Vec::new();
        for (k, unison) in unisons.iter().enumerate() {
            if !unison.is_live() {
                continue;
            }
            if solver.sympathetic_strings && !damped[k] {
                ringing.push(k);
            } else {
                sleeping[k] = stiffness[k];
            }
        }
        // With the springs on few modes, their matrix on those modes is
        // small; on many modes it is cheaper to go through the bridge points
        // (the solver makes the same choice for the same reason).
        let by_points = low > 2 * KEY_COUNT;
        let mut spring = vec![0.0; if by_points { 0 } else { low * low }];
        for (k, &kappa) in sleeping.iter().enumerate() {
            if kappa == 0.0 || spring.is_empty() {
                continue;
            }
            let row = &shapes.row(k)[..low];
            for (i, target) in spring.chunks_exact_mut(low).enumerate() {
                let scaled = kappa * row[i];
                for (t, phi) in target.iter_mut().zip(row) {
                    *t += scaled * phi;
                }
            }
        }
        LoadedBoard {
            board,
            unisons,
            tuning,
            low,
            sleeping,
            spring,
            ringing,
            by_points,
        }
    }

    /// Dynamic stiffness `1/R_pp(s)` of the board at the bridge point of key
    /// `key` (index), loaded by the strings of all other keys, N/m.
    pub(crate) fn stiffness(&self, key: usize, s: Complex64) -> Complex64 {
        if self.by_points {
            self.stiffness_by_points(key, s)
        } else {
            self.stiffness_by_modes(key, s)
        }
    }

    /// [`Self::stiffness`] with every other key attached at its bridge point
    /// by the Woodbury identity: with the bare board's receptance `G`
    /// between the points and the stiffness `c` at each,
    /// `R = G₀₀ − G₀ᵢ·cᵢ·[(I + G·c)⁻¹·G·₀]ᵢ`. A sleeping string acts on the
    /// low modes only, so every `G` that involves one is summed over those.
    fn stiffness_by_points(&self, key: usize, s: Complex64) -> Complex64 {
        let modes = &self.board.modes;
        let shapes = &self.board.bridge_shapes;
        let (n, low) = (modes.len(), self.low);
        let inverse: Vec<Complex64> = modes
            .iter()
            .map(|m| ((s * s + s * (2.0 * m.decay) + m.omega * m.omega) * m.mass).inv())
            .collect();
        // (key, number of modes it acts on, stiffness); the key itself first.
        let mut points = vec![(key, n, Complex64::ZERO)];
        for k in (0..self.unisons.len()).filter(|&k| k != key) {
            if self.ringing.contains(&k) {
                let x = Complex64::new(self.tuning[k], 0.0);
                points.push((k, n, self.unisons[k].stiffness(s, x)));
            } else if self.sleeping[k] != 0.0 && low > 0 {
                points.push((k, low, Complex64::new(self.sleeping[k], 0.0)));
            }
        }
        let m = points.len();
        let mut g = vec![Complex64::ZERO; m * m];
        for a in 0..m {
            let row_a = shapes.row(points[a].0);
            for b in 0..=a {
                let row_b = shapes.row(points[b].0);
                let reach = points[a].1.min(points[b].1);
                let mut sum = Complex64::ZERO;
                for j in 0..reach {
                    sum += inverse[j] * (row_a[j] * row_b[j]);
                }
                g[a * m + b] = sum;
                g[b * m + a] = sum;
            }
        }
        let others = m - 1;
        let mut system = vec![Complex64::ZERO; others * others];
        let mut rhs = vec![Complex64::ZERO; others];
        for a in 0..others {
            for b in 0..others {
                system[a * others + b] = g[(a + 1) * m + b + 1] * points[b + 1].2;
            }
            system[a * others + a] += 1.0;
            rhs[a] = g[(a + 1) * m];
        }
        let pivots = lu_factor(&mut system, others);
        lu_solve(&system, &pivots, &mut rhs);
        let mut total = g[0];
        for a in 0..others {
            total -= g[a + 1] * points[a + 1].2 * rhs[a];
        }
        total.inv()
    }

    /// [`Self::stiffness`] with the sleeping strings as one matrix on the
    /// low modes and the ringing strings attached by the Woodbury identity.
    fn stiffness_by_modes(&self, key: usize, s: Complex64) -> Complex64 {
        let modes = &self.board.modes;
        let shapes = &self.board.bridge_shapes;
        let (n, low) = (modes.len(), self.low);
        let inverse: Vec<Complex64> = modes
            .iter()
            .map(|m| ((s * s + s * (2.0 * m.decay) + m.omega * m.omega) * m.mass).inv())
            .collect();

        // Low modes: D + spring of the other keys' sleeping strings.
        let own = &shapes.row(key)[..low];
        let own_kappa = self.sleeping[key];
        let mut block = vec![Complex64::ZERO; low * low];
        for i in 0..low {
            for j in 0..low {
                block[i * low + j] =
                    Complex64::new(self.spring[i * low + j] - own_kappa * own[i] * own[j], 0.0);
            }
            block[i * low + i] += inverse[i].inv();
        }
        let pivots = lu_factor(&mut block, low);

        // Receptance between the key's point and the points of the strings
        // that ring along, without those strings.
        let points: Vec<usize> = std::iter::once(key)
            .chain(self.ringing.iter().copied().filter(|&k| k != key))
            .collect();
        let m = points.len();
        let solved: Vec<Vec<Complex64>> = points
            .iter()
            .map(|&p| {
                let mut y: Vec<Complex64> = shapes.row(p)[..low]
                    .iter()
                    .map(|&v| Complex64::new(v, 0.0))
                    .collect();
                lu_solve(&block, &pivots, &mut y);
                y
            })
            .collect();
        let mut receptance = vec![Complex64::ZERO; m * m];
        for a in 0..m {
            let row_a = shapes.row(points[a]);
            for b in 0..=a {
                let row_b = shapes.row(points[b]);
                let mut sum = Complex64::ZERO;
                for (phi, y) in row_a[..low].iter().zip(&solved[b]) {
                    sum += y * *phi;
                }
                for j in low..n {
                    sum += inverse[j] * (row_a[j] * row_b[j]);
                }
                receptance[a * m + b] = sum;
                receptance[b * m + a] = sum;
            }
        }
        if m == 1 {
            return receptance[0].inv();
        }

        // Attach the ringing strings: R = R₀₀ − R₀ₒ·S·(I + Rₒₒ·S)⁻¹·Rₒ₀.
        let others = m - 1;
        let stiffness: Vec<Complex64> = points[1..]
            .iter()
            .map(|&k| self.unisons[k].stiffness(s, Complex64::new(self.tuning[k], 0.0)))
            .collect();
        let mut system = vec![Complex64::ZERO; others * others];
        let mut rhs = vec![Complex64::ZERO; others];
        for a in 0..others {
            for b in 0..others {
                system[a * others + b] = receptance[(a + 1) * m + b + 1] * stiffness[b];
            }
            system[a * others + a] += 1.0;
            rhs[a] = receptance[(a + 1) * m];
        }
        let pivots = lu_factor(&mut system, others);
        lu_solve(&system, &pivots, &mut rhs);
        let mut total = receptance[0];
        for a in 0..others {
            total -= receptance[a + 1] * stiffness[a] * rhs[a];
        }
        total.inv()
    }
}

// ---------------------------------------------------------------------------
// The inverse problem for one key
// ---------------------------------------------------------------------------

/// A coupled mode placed on a target frequency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Placement {
    /// Natural logarithm of the factor on the planned rigid-end tuning.
    pub x: f64,
    /// Decay rate of the mode, 1/s.
    pub decay: f64,
    /// `∂ ln ω/∂x` of the mode: its share of string motion.
    pub string_share: f64,
}

/// Find the tuning of key `key` for which the coupled mode of vertical
/// partial `n` has the angular frequency `omega`.
///
/// The unknowns are the tuning `x` and the decay rate `σ` of the mode. For a
/// trial `σ` the board is evaluated once at `s = iω − σ`, and the equation
/// is solved for a complex tuning `x(σ)` on the string side alone. Near the
/// root `x(σ) ≈ x* + i·(σ − σ*)/(ω·p)` with `p` the string share of the
/// mode, so its imaginary part crosses zero at the decay rate looked for; a
/// bracketing search finds the crossing.
pub(crate) fn place(load: &LoadedBoard<'_>, key: usize, n: usize, omega: f64) -> Option<Placement> {
    let unison = &load.unisons[key];
    if unison.vertical == 0 || n == 0 || n > unison.vertical_modes {
        return None;
    }
    let eval = |sigma: f64| -> Option<Complex64> {
        let s = Complex64::new(-sigma, omega);
        let x = unison.tuning_for(s, load.stiffness(key, s), n)?;
        // A tuning an octave away is not this partial any more.
        (x.re.abs() < 0.5 && x.im.is_finite()).then_some(x)
    };

    // The coupled mode decays at least as fast as the string alone.
    let bare = unison.decay(unison.omega2(Complex64::ZERO, n)).re;
    let ceiling = 0.05 * omega;
    let (mut lo, mut x_lo) = (bare, eval(bare)?);
    let (mut hi, mut x_hi);
    if x_lo.im < 0.0 {
        // Step by the linear estimate with p = 1, then widen.
        let mut step = (-x_lo.im * omega * 1.5).max(1.0e-3 * (1.0 + bare));
        loop {
            hi = lo + step;
            if hi > ceiling {
                return None;
            }
            x_hi = eval(hi)?;
            if x_hi.im >= 0.0 {
                break;
            }
            (lo, x_lo) = (hi, x_hi);
            step *= 2.0;
        }
    } else {
        (hi, x_hi) = (lo, x_lo);
        let mut step = (x_hi.im * omega * 1.5).max(1.0e-3 * (1.0 + bare));
        loop {
            lo = (hi - step).max(0.0);
            x_lo = eval(lo)?;
            if x_lo.im <= 0.0 {
                break;
            }
            if lo == 0.0 {
                return None;
            }
            (hi, x_hi) = (lo, x_lo);
            step *= 2.0;
        }
    }

    // Regula falsi with the Illinois modification on Im x(σ).
    let (mut f_lo, mut f_hi) = (x_lo.im, x_hi.im);
    let mut side = 0;
    for _ in 0..60 {
        if f_hi - f_lo <= 0.0 || (hi - lo) <= 1.0e-12 * (1.0 + hi) {
            break;
        }
        let mid = (lo * f_hi - hi * f_lo) / (f_hi - f_lo);
        let x_mid = eval(mid)?;
        if x_mid.im.abs() < 1.0e-13 {
            (lo, x_lo, hi, x_hi) = (mid, x_mid, mid, x_mid);
            break;
        }
        if x_mid.im < 0.0 {
            (lo, x_lo, f_lo) = (mid, x_mid, x_mid.im);
            if side == -1 {
                f_hi *= 0.5;
            }
            side = -1;
        } else {
            (hi, x_hi, f_hi) = (mid, x_mid, x_mid.im);
            if side == 1 {
                f_lo *= 0.5;
            }
            side = 1;
        }
    }
    // The end of the bracket with the smaller residual is the root, unless
    // the bracket closed on a jump between two branches of x(σ).
    let (sigma, x) = if x_lo.im.abs() <= x_hi.im.abs() {
        (lo, x_lo)
    } else {
        (hi, x_hi)
    };
    if x.im.abs() > 1.0e-9 {
        return None;
    }

    // String share from dx/dσ = −dx/ds, by a centred difference.
    let h = (1.0e-4 * sigma).max(1.0e-6 * omega);
    let slope = (eval(sigma + h)? - eval((sigma - h).max(0.0))?) / (h + h.min(sigma));
    let s = Complex64::new(-sigma, omega);
    let string_share = (-(s * slope).inv()).re;
    Some(Placement {
        x: x.re,
        decay: sigma,
        string_share,
    })
}

/// Where a partial of a key sounds on the board.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sounding {
    /// Frequency of the coupled mode, Hz.
    pub frequency_hz: f64,
    /// Its decay rate, 1/s.
    pub decay: f64,
    /// How far it follows the tuning of the strings, `∂ ln ω/∂ ln f₁`: about
    /// its share of string motion.
    pub string_share: f64,
}

/// The coupled mode of vertical partial `n` of key `key` with the tunings
/// held by `load`, or `None` when none is found within a semitone of the
/// partial. Next to a soundboard resonance the mode found is one of two that
/// string and board share; its `string_share` tells.
///
/// This inverts the tuning problem: it looks for the frequency whose
/// placement asks for the tuning the key has, by secant iteration from the
/// rigid-end frequency.
pub(crate) fn sounding(load: &LoadedBoard<'_>, key: usize, n: usize) -> Option<Sounding> {
    let unison = &load.unisons[key];
    if unison.vertical == 0 || n == 0 || n > unison.vertical_modes {
        return None;
    }
    let x = load.tuning[key];
    let rigid = unison.omega2(Complex64::new(x, 0.0), n).re.sqrt();
    // The tuning a mode at `omega` asks for grows by about 1/(ω·p) per unit
    // of frequency.
    let residual = |omega: f64| place(load, key, n, omega).map(|p| (x - p.x, p));
    let (mut w0, mut w1) = (rigid, rigid * 1.000_5);
    let (mut r0, _) = residual(w0)?;
    let mut last = None;
    for _ in 0..40 {
        let (r1, placement) = residual(w1)?;
        last = Some((w1, placement));
        if r1.abs() < 1.0e-12 || (w1 - w0).abs() < 1.0e-13 * w1 || r1 == r0 {
            break;
        }
        let next = w1 - r1 * (w1 - w0) / (r1 - r0);
        // Stay within a semitone of the rigid-end partial.
        if !(next.is_finite() && (next / rigid).ln().abs() < 0.06) {
            return None;
        }
        (w0, r0, w1) = (w1, r1, next);
    }
    last.map(|(omega, placement)| Sounding {
        frequency_hz: omega / (2.0 * PI),
        decay: placement.decay,
        string_share: placement.string_share,
    })
}

// ---------------------------------------------------------------------------
// All keys
// ---------------------------------------------------------------------------

/// The keys of a piano on its soundboard: their strings, their dampers and
/// their tuning.
pub struct CoupledKeys<'a> {
    board: &'a BoardModel,
    solver: SolverConfig,
    unisons: Vec<Unison>,
    damped: Vec<bool>,
    /// Natural logarithm of the factor on the planned tuning, per key.
    tuning: Vec<f64>,
}

impl<'a> CoupledKeys<'a> {
    /// The keys at the tuning of the rule, without correction.
    ///
    /// `scale` and `plan` hold one entry per key (index `key - 21`): the
    /// string scale and the first-partial frequencies of the tuning rule
    /// ([`super::tuning::first_partials`]).
    pub fn new(
        piano: &PianoConfig,
        solver: &SolverConfig,
        scale: &[KeyScale],
        plan: &[f64],
        board: &'a BoardModel,
    ) -> Self {
        assert_eq!(scale.len(), KEY_COUNT);
        assert_eq!(plan.len(), KEY_COUNT);
        CoupledKeys {
            board,
            solver: solver.clone(),
            unisons: scale
                .iter()
                .zip(plan)
                .map(|(key_scale, &hz)| Unison::new(&piano.strings, key_scale, hz))
                .collect(),
            damped: scale
                .iter()
                .map(|s| s.key <= piano.dampers.last_damped_key)
                .collect(),
            tuning: vec![0.0; KEY_COUNT],
        }
    }

    /// The same keys with the corrections of `tunings` applied.
    pub fn with_tunings(mut self, tunings: &[KeyTuning]) -> Self {
        assert_eq!(tunings.len(), KEY_COUNT);
        self.tuning = tunings.iter().map(|t| t.ratio().ln()).collect();
        self
    }

    pub(crate) fn load(&self) -> LoadedBoard<'_> {
        LoadedBoard::new(
            self.board,
            &self.unisons,
            &self.tuning,
            &self.damped,
            &self.solver,
        )
    }

    /// Whether the board can be loaded at all: it has modes and a bridge
    /// point per key.
    fn has_board(&self) -> bool {
        !self.board.modes.is_empty() && self.board.bridge_shapes.rows >= KEY_COUNT
    }

    /// Where partial `partial` (1-based) of `key` sounds while the key is
    /// held and no other is: the coupled mode in which the strings of the
    /// key move together. `None` when the key has no such partial or no
    /// such mode is found within a semitone of it.
    pub fn sounding(&self, key: u8, partial: u32) -> Option<Sounding> {
        if !self.has_board() {
            return None;
        }
        sounding(&self.load(), super::scale::key_index(key), partial as usize)
    }
}

/// Tune every key on the loaded board.
///
/// `scale` and `plan` hold one entry per key (index `key - 21`): the string
/// scale and the first-partial frequencies of the tuning rule
/// ([`super::tuning::first_partials`]). The strings that ring along (keys
/// without dampers) take part with their own corrected tuning, so the keys
/// are solved together, in a few sweeps.
pub fn coupled_tuning(
    piano: &PianoConfig,
    solver: &SolverConfig,
    scale: &[KeyScale],
    plan: &[f64],
    board: &BoardModel,
) -> Vec<KeyTuning> {
    let tuning = &piano.tuning;
    let mut keys = CoupledKeys::new(piano, solver, scale, plan, board);

    let rigid = |unisons: &[Unison], k: usize, outcome: Outcome| {
        let key = scale[k].key;
        let partial = reference_partial(tuning, key).min(unisons[k].vertical_modes.max(1) as u32);
        KeyTuning {
            key,
            partial,
            target_hz: scale[k].partial_from_first(plan[k], partial),
            correction_cents: 0.0,
            decay: None,
            string_share: None,
            outcome,
        }
    };
    if !tuning.coupled || !keys.has_board() {
        return (0..KEY_COUNT)
            .map(|k| rigid(&keys.unisons, k, Outcome::Off))
            .collect();
    }

    let limit = tuning.coupled_max_correction_cents;
    let mut result = Vec::new();
    for _ in 0..4 {
        let load = keys.load();
        let unisons = &keys.unisons;
        result = (0..KEY_COUNT)
            .into_par_iter()
            .map(|k| {
                if unisons[k].vertical == 0 {
                    return rigid(unisons, k, Outcome::Silent);
                }
                let mut tuned = rigid(unisons, k, Outcome::NoSolution);
                let omega = 2.0 * PI * tuned.target_hz;
                let Some(placement) = place(&load, k, tuned.partial as usize, omega) else {
                    return tuned;
                };
                tuned.decay = Some(placement.decay);
                tuned.string_share = Some(placement.string_share);
                let correction = cents(placement.x.exp());
                tuned.outcome = if placement.string_share.is_nan()
                    || placement.string_share < tuning.coupled_min_string_share
                {
                    Outcome::Hybrid
                } else if correction.abs() > limit {
                    Outcome::TooFar
                } else {
                    tuned.correction_cents = correction;
                    Outcome::Tuned
                };
                tuned
            })
            .collect();
        let next: Vec<f64> = result.iter().map(|t| t.ratio().ln()).collect();
        let change = next
            .iter()
            .zip(&keys.tuning)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        keys.tuning = next;
        // 10⁻⁷ in the logarithm is 0.0002 cents.
        if change < 1.0e-7 {
            break;
        }
    }
    result
}

/// The configuration the figures quoted in the coupled-tuning tests were
/// measured with: strings attached straight to a lightly damped plate, where
/// the pull of the board on the strings is at its strongest.
#[cfg(test)]
pub(crate) fn bare_plate_config() -> crate::config::Config {
    let mut config = crate::config::Config::default();
    config.piano.soundboard.bridge_impedance_factor = 1.0;
    config.piano.soundboard.loss_factor =
        crate::curve::Curve::log(&[(50.0, 0.02), (1_000.0, 0.015), (10_000.0, 0.03)]);
    config
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::curve::Curve;
    use crate::instrument::build::scale::{build_scale, key_index};
    use crate::instrument::build::soundboard::build_soundboard;
    use crate::instrument::build::tuning::first_partials;
    use crate::stage::{BoardMode, Matrix};

    fn i(omega: f64) -> Complex64 {
        Complex64::new(0.0, omega)
    }

    /// Scale, tuning plan and board of a configuration.
    fn parts(config: &Config) -> (Vec<KeyScale>, Vec<f64>, BoardModel) {
        let scale = build_scale(&config.piano.strings);
        let plan = first_partials(&config.piano.tuning, &scale).unwrap();
        let board = build_soundboard(&config.piano.soundboard).unwrap().model;
        (scale, plan, board)
    }

    #[test]
    fn lu_solves_complex_systems() {
        let n = 5;
        let a: Vec<Complex64> = (0..n * n)
            .map(|k| {
                let (r, c) = ((k / n) as f64, (k % n) as f64);
                Complex64::new((1.3 * r - 0.7 * c).sin(), (0.4 * r * c + 0.2).cos())
                    + if k / n == k % n { 2.0 } else { 0.0 }
            })
            .collect();
        let x: Vec<Complex64> = (0..n)
            .map(|k| Complex64::new(k as f64 - 1.5, 0.3 * k as f64))
            .collect();
        let mut b: Vec<Complex64> = (0..n)
            .map(|r| (0..n).map(|c| a[r * n + c] * x[c]).sum())
            .collect();
        let mut lu = a.clone();
        let pivots = lu_factor(&mut lu, n);
        lu_solve(&lu, &pivots, &mut b);
        for (got, want) in b.iter().zip(&x) {
            assert!((got - want).norm() < 1e-13);
        }
    }

    /// A string without stiffness or losses, with thousands of modes: its
    /// dynamic stiffness at the bridge is the textbook `T·k·cot(kL)`.
    #[test]
    fn ideal_string_has_the_stiffness_of_a_driven_string() {
        let strings = StringsConfig {
            youngs_modulus_pa: 1.0,
            loss_constant: Curve::constant(0.0),
            loss_quadratic: Curve::constant(0.0),
            max_partials: 20_000,
            max_frequency_hz: 1.0e9,
            horizontal_polarization: false,
            strings_per_key: Curve::constant(1.0),
            ..StringsConfig::default()
        };
        let scale = KeyScale::from_config(&strings, 60);
        let f1 = 261.626;
        let unison = Unison::new(&strings, &scale, f1);
        assert_eq!((unison.vertical, unison.vertical_modes), (1, 20_000));
        let tension = scale.tension_for_first_partial(f1);
        let length = scale.length;
        // Static: the tension resists the tilt.
        let at_rest = unison.stiffness(i(0.0), Complex64::ZERO);
        assert!((at_rest.re / (tension / length) - 1.0).abs() < 1e-12 && at_rest.im == 0.0);
        let mut worst = 0.0f64;
        for ratio in [0.2, 0.45, 0.8, 0.97, 1.03, 1.6, 2.4, 3.3, 7.25] {
            let omega = 2.0 * PI * f1 * ratio;
            // k = ω/c with c = 2·L·f₁.
            let k = omega / (2.0 * length * f1);
            let expected = tension * k / (k * length).tan();
            let got = unison.stiffness(i(omega), Complex64::ZERO);
            assert_eq!(got.im, 0.0);
            let error = (got.re - expected).abs() / (tension * k);
            // The modes left out have the stiffness −μω²·Σ 2L/(n²π²) beyond
            // n = 20000, a fraction 2kL/(π²·20000) of T·k.
            let truncation = 2.0 * k * length / (PI * PI * 20_000.0);
            assert!(
                error < 1.05 * truncation,
                "ω/ω₁ = {ratio}: {} vs {expected}",
                got.re
            );
            worst = worst.max(error);
        }
        println!("stiffness of a 20000-mode string against T·k·cot(kL): within {worst:.1e} of T·k");
        // Tuning the string up by a ratio is the same as driving it lower.
        let x = Complex64::new(0.01, 0.0);
        let omega = 2.0 * PI * f1 * 0.8;
        let retuned = unison.stiffness(i(omega), x).re;
        let k = omega / (2.0 * length * f1 * 0.01f64.exp());
        let expected = tension * 0.02f64.exp() * k / (k * length).tan();
        assert!((retuned - expected).abs() < 3e-4 * tension * k);
    }

    /// The stiffness of a real unison (stiff, lossy, three strings in two
    /// polarizations) written out mode by mode from the solver's equations.
    #[test]
    fn unison_stiffness_is_the_sum_over_strings_and_modes() {
        let strings = StringsConfig::default();
        let scale = KeyScale::from_config(&strings, 60);
        let f1 = 261.0;
        let unison = Unison::new(&strings, &scale, f1);
        assert_eq!((unison.vertical, unison.horizontal), (3, 3));
        let s = Complex64::new(-1.7, 2.0 * PI * 300.0);
        for x in [0.0, 0.004] {
            let rigid = f1 * f64::exp(x);
            let tension = scale.tension_for_first_partial(rigid);
            let (l, mu) = (scale.length, scale.linear_density);
            let mut expected = Complex64::ZERO;
            for (gamma, ratio) in [
                (1.0, 1.0),
                (
                    strings.horizontal_bridge_coupling,
                    cents_to_ratio(strings.horizontal_detune_cents),
                ),
            ] {
                let mut sum = Complex64::ZERO;
                for n in
                    1..=partial_count(&strings, &scale, scale.tension_for_first_partial(f1), ratio)
                {
                    let c = l / (n as f64 * PI);
                    let omega = 2.0 * PI * ratio * scale.partial_frequency(tension, n as u32);
                    let sigma = strings.loss_constant.eval_key(60)
                        + strings.loss_quadratic.eval_key(60) * omega * omega;
                    sum += (omega * omega + s * (2.0 * sigma))
                        / (s * s + s * (2.0 * sigma) + omega * omega)
                        * (2.0 * c * c / l);
                }
                expected += (s * s * sum * mu + tension / l) * (3.0 * gamma * gamma);
            }
            let got = unison.stiffness(s, Complex64::new(x, 0.0));
            assert!(
                (got - expected).norm() < 1e-9 * expected.norm(),
                "{got} vs {expected}"
            );
        }
        let kappa = unison.static_stiffness(0.0);
        let tension = scale.tension_for_first_partial(f1);
        assert!((kappa / (3.0 * 1.09 * tension / scale.length) - 1.0).abs() < 1e-12);
    }

    /// The receptance computed block by block against one dense solve of
    /// `[D + P·Φᵀκ·Φ·P + Φ_OᵀS_O·Φ_O]·a = Φ_pᵀ`.
    #[test]
    fn loaded_board_matches_a_direct_solve() {
        let mut config = Config::default();
        config.piano.soundboard.max_modes = 48;
        let (scale, plan, board) = parts(&config);
        let n = board.modes.len();
        assert_eq!(n, 48);
        let keys = CoupledKeys::new(&config.piano, &config.solver, &scale, &plan, &board);
        let load = keys.load();
        assert_eq!(
            load.low, 32,
            "some modes feel the sleeping strings, some do not"
        );
        assert_eq!(load.ringing.len(), 18);
        let shapes = &board.bridge_shapes;
        let mut worst = 0.0f64;
        for (key, s) in [
            (60u8, Complex64::new(-1.5, 2.0 * PI * 262.0)),
            (33, Complex64::new(-0.4, 2.0 * PI * 55.0)),
            (100, Complex64::new(-12.0, 2.0 * PI * 2663.0)),
            (95, i(2.0 * PI * 3976.3)),
        ] {
            let k = key_index(key);
            let mut a = vec![Complex64::ZERO; n * n];
            for (j, mode) in board.modes.iter().enumerate() {
                a[j * n + j] =
                    (s * s + s * (2.0 * mode.decay) + mode.omega * mode.omega) * mode.mass;
            }
            for other in (0..KEY_COUNT).filter(|&o| o != k) {
                let row = shapes.row(other);
                if load.ringing.contains(&other) {
                    let stiffness = keys.unisons[other].stiffness(s, Complex64::ZERO);
                    for p in 0..n {
                        for q in 0..n {
                            a[p * n + q] += stiffness * (row[p] * row[q]);
                        }
                    }
                } else {
                    let kappa = keys.unisons[other].static_stiffness(0.0);
                    for p in 0..load.low {
                        for q in 0..load.low {
                            a[p * n + q] += kappa * row[p] * row[q];
                        }
                    }
                }
            }
            let mut b: Vec<Complex64> = shapes
                .row(k)
                .iter()
                .map(|&v| Complex64::new(v, 0.0))
                .collect();
            let pivots = lu_factor(&mut a, n);
            lu_solve(&a, &pivots, &mut b);
            let receptance: Complex64 = shapes.row(k).iter().zip(&b).map(|(phi, y)| y * *phi).sum();
            for got in [
                load.stiffness_by_modes(k, s),
                load.stiffness_by_points(k, s),
            ] {
                let error = (got * receptance - 1.0).norm();
                assert!(error < 1e-9, "key {key}: {got} vs {}", receptance.inv());
                worst = worst.max(error);
            }
            assert!(!load.by_points);
            assert_eq!(load.stiffness(k, s), load.stiffness_by_modes(k, s));
        }
        println!("loaded board stiffness against a dense solve: within {worst:.1e}");
    }

    /// One string mode on one board mode, nothing lossy: the coupled
    /// frequencies are the roots of a quadratic in ω².
    #[test]
    fn one_string_mode_on_one_board_mode() {
        let mut config = Config::default();
        config.piano.strings = StringsConfig {
            youngs_modulus_pa: 1.0,
            loss_constant: Curve::constant(0.0),
            loss_quadratic: Curve::constant(0.0),
            max_partials: 1,
            horizontal_polarization: false,
            strings_per_key: Curve::constant(1.0),
            ..StringsConfig::default()
        };
        config.piano.tuning.coupled_partial = Curve::constant(1.0);
        let (scale, plan, _) = parts(&config);
        let key = 60u8;
        let k = key_index(key);
        let (phi, board_mass) = (0.8, 3.0);
        for board_hz in [150.0, 240.0, 290.0, 500.0] {
            let board_omega = 2.0 * PI * board_hz;
            let mut shapes = Matrix::zeros(KEY_COUNT, 1);
            shapes.set(k, 0, phi);
            let board = BoardModel {
                modes: vec![BoardMode {
                    omega: board_omega,
                    decay: 0.0,
                    mass: board_mass,
                }],
                bridge_shapes: shapes,
                keybed_shape: vec![1.0],
            };
            let keys = CoupledKeys::new(&config.piano, &config.solver, &scale, &plan, &board);
            // K·(ω_b² − y)·(ω₁² − y) + (T/L)·(ω₁² − y) − c·y·ω₁² = 0 for y = ω².
            let s = &scale[k];
            let omega1 = 2.0 * PI * plan[k];
            let tension = s.tension_for_first_partial(plan[k]);
            let big_k = board_mass / (phi * phi);
            let c = s.linear_density * 2.0 * s.length / (PI * PI);
            let (w1, wb, kappa) = (
                omega1 * omega1,
                board_omega * board_omega,
                tension / s.length,
            );
            let (a, b, c0) = (
                big_k,
                -(big_k * (wb + w1) + kappa + c * w1),
                big_k * wb * w1 + kappa * w1,
            );
            let root = (b * b - 4.0 * a * c0).sqrt();
            let roots =
                [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)].map(|y| y.sqrt() / (2.0 * PI));
            // The string-like root is the one that follows the string.
            let expected = if (roots[0] / plan[k]).ln().abs() < (roots[1] / plan[k]).ln().abs() {
                roots[0]
            } else {
                roots[1]
            };
            let found = keys.sounding(key, 1).unwrap();
            assert!(
                (found.frequency_hz / expected - 1.0).abs() < 1e-10,
                "board at {board_hz} Hz: {} vs {expected}",
                found.frequency_hz
            );
            assert!(found.decay.abs() < 1e-9);
            assert!(found.string_share > 0.5 && found.string_share < 1.0 + 1e-9);
            println!(
                "string at {:.2} Hz on a board mode at {board_hz} Hz: sounds at {:.4} Hz ({:+.2} cents), string share {:.3}",
                plan[k],
                found.frequency_hz,
                cents(found.frequency_hz / plan[k]),
                found.string_share
            );
            // A compliant board (resonance above) lowers the pitch, a massive
            // one (resonance below) raises it.
            assert_eq!(found.frequency_hz < plan[k], board_hz > plan[k]);

            // Tuning undoes it: the corrected string sounds on the target.
            let tunings = coupled_tuning(&config.piano, &config.solver, &scale, &plan, &board);
            assert_eq!(tunings[k].outcome, Outcome::Tuned);
            let tuned = CoupledKeys::new(&config.piano, &config.solver, &scale, &plan, &board)
                .with_tunings(&tunings);
            let after = tuned.sounding(key, 1).unwrap();
            assert!((after.frequency_hz / plan[k] - 1.0).abs() < 1e-10);
            assert_eq!(
                tunings[k].correction_cents > 0.0,
                found.frequency_hz < plan[k]
            );
            // Keys whose bridge point does not move are left alone.
            assert_eq!(tunings[key_index(61)].correction_cents, 0.0);
        }
    }

    #[test]
    fn tuning_puts_the_sounding_partial_on_its_target() {
        let config = bare_plate_config();
        let (scale, plan, board) = parts(&config);
        let before = CoupledKeys::new(&config.piano, &config.solver, &scale, &plan, &board);
        let tunings = coupled_tuning(&config.piano, &config.solver, &scale, &plan, &board);
        let after = CoupledKeys::new(&config.piano, &config.solver, &scale, &plan, &board)
            .with_tunings(&tunings);
        let (mut tuned, mut worst, mut largest) = (0, 0.0f64, 0.0f64);
        // Without optimization the forward solves are slow: every fourth key.
        let stride = if cfg!(debug_assertions) { 4 } else { 1 };
        for t in tunings.iter().step_by(stride) {
            assert_eq!(t.partial, reference_partial(&config.piano.tuning, t.key));
            let k = key_index(t.key);
            assert!(
                (t.target_hz / scale[k].partial_from_first(plan[k], t.partial) - 1.0).abs() < 1e-15
            );
            if t.outcome != Outcome::Tuned {
                assert_eq!(t.correction_cents, 0.0);
                continue;
            }
            tuned += 1;
            let sounding = after.sounding(t.key, t.partial).unwrap();
            let error = cents(sounding.frequency_hz / t.target_hz);
            assert!(error.abs() < 1e-5, "key {}: {error} cents", t.key);
            worst = worst.max(error.abs());
            largest = largest.max(t.correction_cents.abs());
            assert!((sounding.decay / t.decay.unwrap() - 1.0).abs() < 1e-6);
            assert!(t.string_share.unwrap() >= config.piano.tuning.coupled_min_string_share);
            assert!(t.correction_cents.abs() <= config.piano.tuning.coupled_max_correction_cents);
            // The correction undoes the shift the rigid-end tuning had, up
            // to the change of the string's share with its tuning.
            let shift =
                cents(before.sounding(t.key, t.partial).unwrap().frequency_hz / t.target_hz);
            assert!(shift * t.correction_cents <= 0.0, "key {}", t.key);
            assert!(
                (shift + t.correction_cents).abs() < 0.35 * shift.abs() + 0.01,
                "key {}",
                t.key
            );
        }
        println!(
            "{tuned} keys tuned; their reference partials sound within {worst:.1e} cents of the target; largest correction {largest:.2} cents"
        );
        assert!(tuned * stride > 60);
        // Middle C, by its first partial: 6.4 cents sharp on rigid-end
        // tuning, corrected by 6.8 cents down.
        let c4 = &tunings[key_index(60)];
        assert_eq!((c4.partial, c4.outcome), (1, Outcome::Tuned));
        assert!(
            (c4.correction_cents + 6.83).abs() < 0.05,
            "{}",
            c4.correction_cents
        );
        let shift = cents(before.sounding(60, 1).unwrap().frequency_hz / plan[key_index(60)]);
        assert!((shift - 6.36).abs() < 0.05, "{shift}");
    }

    #[test]
    fn keys_on_a_board_resonance_keep_their_rigid_tuning() {
        let config = bare_plate_config();
        let (scale, plan, board) = parts(&config);
        let tunings = coupled_tuning(&config.piano, &config.solver, &scale, &plan, &board);
        // A3: a board resonance lies half a hertz below 220 Hz.
        let a3 = &tunings[key_index(57)];
        assert_eq!(a3.outcome, Outcome::Hybrid);
        assert_eq!(a3.correction_cents, 0.0);
        assert!(a3.string_share.unwrap() < 0.5);
        let hybrids = tunings
            .iter()
            .filter(|t| t.outcome == Outcome::Hybrid)
            .count();
        assert!((5..25).contains(&hybrids), "{hybrids} hybrid keys");

        // With the first partial as the reference everywhere, A1 sits on the
        // lowest resonance of the loaded board: two modes, each half string,
        // 90 cents below and 68 cents above the target.
        let mut first = config.clone();
        first.piano.tuning.coupled_partial = Curve::constant(1.0);
        let tunings = coupled_tuning(&first.piano, &first.solver, &scale, &plan, &board);
        let a1 = &tunings[key_index(33)];
        assert!(
            matches!(a1.outcome, Outcome::Hybrid | Outcome::NoSolution),
            "{a1:?}"
        );
        assert_eq!(a1.correction_cents, 0.0);
        let keys = CoupledKeys::new(&first.piano, &first.solver, &scale, &plan, &board);
        assert!(keys.sounding(33, 1).is_none());
        // Its neighbours need large corrections, which the limit can refuse.
        let g1 = &tunings[key_index(31)];
        assert_eq!(g1.outcome, Outcome::Tuned);
        assert!(
            (g1.correction_cents - 43.4).abs() < 0.5,
            "{}",
            g1.correction_cents
        );
        first.piano.tuning.coupled_max_correction_cents = 30.0;
        let tunings = coupled_tuning(&first.piano, &first.solver, &scale, &plan, &board);
        assert_eq!(tunings[key_index(31)].outcome, Outcome::TooFar);
        assert_eq!(tunings[key_index(31)].correction_cents, 0.0);
        // A stricter share leaves more keys alone.
        let mut strict = config.clone();
        strict.piano.tuning.coupled_min_string_share = 0.95;
        let strict = coupled_tuning(&strict.piano, &strict.solver, &scale, &plan, &board);
        let count =
            |list: &[KeyTuning]| list.iter().filter(|t| t.outcome == Outcome::Hybrid).count();
        assert!(count(&strict) > hybrids + 10);
    }

    #[test]
    fn reference_partials_follow_the_configuration() {
        let tuning = TuningConfig::default();
        for key in 21..=108u8 {
            let expected = match key {
                21..=40 => 6,
                41..=56 => 4,
                _ => 1,
            };
            assert_eq!(reference_partial(&tuning, key), expected, "key {key}");
            // The default is what the tuning rule listens to.
            assert_eq!(listened_partial(&tuning, key), expected, "key {key}");
        }
        let first = TuningConfig {
            coupled_partial: Curve::constant(1.0),
            ..TuningConfig::default()
        };
        assert!((21..=108).all(|key| reference_partial(&first, key) == 1));
        let equal = TuningConfig {
            stretch: StretchRule::EqualTemperament,
            ..TuningConfig::default()
        };
        assert!((21..=108).all(|key| listened_partial(&equal, key) == 1));
    }

    #[test]
    fn switched_off_nothing_moves() {
        let mut config = Config::default();
        config.piano.tuning.coupled = false;
        let (scale, plan, board) = parts(&config);
        let tunings = coupled_tuning(&config.piano, &config.solver, &scale, &plan, &board);
        assert_eq!(tunings.len(), KEY_COUNT);
        for t in &tunings {
            assert_eq!(
                (t.outcome, t.correction_cents, t.ratio()),
                (Outcome::Off, 0.0, 1.0)
            );
        }
        // A board without modes cannot be tuned on.
        config.piano.tuning.coupled = true;
        let empty = BoardModel::default();
        let tunings = coupled_tuning(&config.piano, &config.solver, &scale, &plan, &empty);
        assert!(tunings.iter().all(|t| t.outcome == Outcome::Off));
        // Strings above the frequency limit are silent and left alone.
        config.piano.strings.max_frequency_hz = 3_000.0;
        let (scale, plan, board) = parts(&config);
        let tunings = coupled_tuning(&config.piano, &config.solver, &scale, &plan, &board);
        assert_eq!(tunings[key_index(108)].outcome, Outcome::Silent);
        assert_eq!(tunings[key_index(60)].outcome, Outcome::Tuned);
    }

    /// The number of board modes that feel the sleeping strings, and which
    /// strings ring along, must be what the solver does.
    #[test]
    fn idle_strings_are_treated_as_the_solver_treats_them() {
        use crate::instrument::build::build_model;
        use crate::instrument::solver::Simulation;
        use crate::stage::ActionOutput;
        for (tolerance, sympathetic) in
            [(5.0e-3, true), (0.0, true), (1.0e30, true), (2.0e-2, false)]
        {
            // Springs on every mode take the slow path: too slow unoptimized.
            if tolerance == 0.0 && cfg!(debug_assertions) {
                continue;
            }
            let mut config = Config::default();
            config.solver.sleeping_stiffness_tolerance = tolerance;
            config.solver.sympathetic_strings = sympathetic;
            let model = build_model(&config).unwrap();
            let action = ActionOutput {
                damper_lift: vec![Default::default(); KEY_COUNT],
                ..ActionOutput::default()
            };
            let mut sim = Simulation::new(&model, &action, &config).unwrap();
            let (scale, plan, board) = parts(&config);
            let keys = CoupledKeys::new(&config.piano, &config.solver, &scale, &plan, &board)
                .with_tunings(&coupled_tuning(
                    &config.piano,
                    &config.solver,
                    &scale,
                    &plan,
                    &board,
                ));
            let load = keys.load();
            assert_eq!(
                load.low,
                sim.board.low.min(board.modes.len()),
                "tolerance {tolerance}"
            );
            // The strings the solver keeps awake with every damper down.
            sim.step();
            let awake: Vec<usize> = (0..KEY_COUNT)
                .filter(|&k| model.keys[k].strings.iter().any(|&s| sim.is_awake(s)))
                .collect();
            assert_eq!(load.ringing, awake, "tolerance {tolerance}");
            assert_eq!(awake.len(), if sympathetic { 18 } else { 0 });
        }
    }

    #[test]
    fn tuning_is_quick_and_deterministic() {
        let config = Config::default();
        let (scale, plan, board) = parts(&config);
        let start = std::time::Instant::now();
        let first = coupled_tuning(&config.piano, &config.solver, &scale, &plan, &board);
        let elapsed = start.elapsed().as_secs_f64();
        println!("coupled tuning of 88 keys: {:.1} ms", 1e3 * elapsed);
        let again = coupled_tuning(&config.piano, &config.solver, &scale, &plan, &board);
        assert_eq!(first, again);
        // One thread gives the same numbers as many.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let start = std::time::Instant::now();
        let single =
            pool.install(|| coupled_tuning(&config.piano, &config.solver, &scale, &plan, &board));
        println!(
            "on one thread: {:.1} ms",
            1e3 * start.elapsed().as_secs_f64()
        );
        assert_eq!(first, single);
        // About 20 ms on an idle machine. The bound is loose because the
        // other tests share the thread pool.
        if !cfg!(debug_assertions) {
            assert!(elapsed < 10.0, "{elapsed} s");
        }
    }
}
