//! The conserved discrete energy of the time stepping.
//!
//! Collect the board modes and the modes of the awake strings in one vector
//! `z`. The scheme of [`super::simulation`] is
//!
//! ```text
//! M·δₜₜz + C·δₜz + K·z = (hammer and keybed forces)
//! ```
//!
//! with `δₜₜ`, `δₜ` the centred second and first differences and
//!
//! ```text
//! board mode j:      M = Mⱼ,     K = Mⱼ·ω̃ⱼ²,     C = 2·Mⱼ·σ̃ⱼ
//! string mode n:     M = μL/2,   K = (μL/2)·ω̃ₙ², C = μL·σ̃ₙ
//! string, bridge p:  M += μγ²·m̃·Φ_pᵀΦ_p,   K += (T/L)·γ²·Φ_pᵀΦ_p
//! string n ↔ board:  M  = μγ·cₙ·Φ_p        (symmetric)
//! ```
//!
//! where `ω̃`, `σ̃` are the warped stiffness and damping of
//! [`super::resonator`] and `m̃ = Σₙ (2cₙ²/L)·(bₙ/dt²)` is the rigid-tilt
//! mass the retained modes can represent. Substituting the string equations
//! into the board equations gives the explicit update the solver runs; the
//! tilt mass cancels in that substitution but belongs to `M`.
//!
//! A sleeping string is not in `z`, but its tension still resists the tilt
//! the bridge gives it. That stiffness is kept on the lowest board modes,
//! where it matters: with `P` the projection on those modes,
//! `K += (T/L)·γ²·P·Φ_pᵀΦ_p·P` for every sleeping string.
//!
//! Multiplying by `δₜz` shows that
//!
//! ```text
//! E^(n+½) = ½·vᵀ·M·v + ½·(zⁿ⁺¹)ᵀ·K·zⁿ,      v = (zⁿ⁺¹ − zⁿ)/dt
//! ```
//!
//! changes per step by `−dt·(δₜz)ᵀ·C·(δₜz)` plus the work of the forces. A
//! hammer adds its kinetic energy `½·m·((ηⁿ⁺¹ − ηⁿ)/dt)²` and, per contact,
//! the felt energy `½·(V(ξⁿ⁺¹) + V(ξⁿ))`; with the contact force defined as
//! in [`super::hammer`] the work it does on strings and board equals the
//! loss of hammer energy minus the hysteresis loss, exactly.

use super::kernels;
use super::resonator;
use super::simulation::Simulation;

/// The discrete energy of the instrument at the half step between the
/// previous and the current state, in joules.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Energy {
    /// Modes of the awake strings, the kinetic energy of their rigid tilt
    /// with the bridge, and the tension energy of that tilt (for sleeping
    /// strings only the last, see below).
    pub strings: f64,
    /// Modes of the soundboard.
    pub board: f64,
    /// Kinetic energy of the hammers in play and the energy stored in their felt.
    pub hammers: f64,
}

impl Energy {
    /// Sum of all parts.
    pub fn total(&self) -> f64 {
        self.strings + self.board + self.hammers
    }
}

impl Simulation<'_> {
    /// The discrete energy of the current state.
    ///
    /// Without losses and forces it is constant up to rounding; with losses
    /// it never grows. It is exact only while damper positions stay fixed:
    /// a change of damping changes the scheme's coefficients, and with them
    /// the energy this function assigns to a given state.
    pub fn energy(&self) -> Energy {
        let dt = self.dt;
        let inv_dt2 = 1.0 / (dt * dt);
        let board = &self.board;

        let mut board_energy = 0.0;
        for j in 0..board.n {
            let (a, a_prev) = (board.a[j], board.a_prev[j]);
            let d = a - a_prev;
            let stiffness = resonator::stiffness_dt2(board.a1[j], board.a2[j]);
            board_energy += board.mass[j] * (d * d + stiffness * a * a_prev);
        }
        board_energy *= 0.5 * inv_dt2;

        // Board displacement at the bridge points in use, from the modes.
        let mut w = vec![0.0; board.n_points];
        let mut w_prev = vec![0.0; board.n_points];
        for &p in &self.points.list {
            w[p] = kernels::dot(board.row(p), &board.a);
            w_prev[p] = kernels::dot(board.row(p), &board.a_prev);
        }

        let strings = &self.strings;
        let mut string_energy = 0.0;
        for &s in &self.awake_strings {
            let p = strings.point[s];
            let w_rate = (w[p] - w_prev[p]) / dt;
            let (mut sum_vv, mut sum_cv, mut sum_k) = (0.0, 0.0, 0.0);
            for i in strings.range(s) {
                let (q, q_prev) = (strings.q[i], strings.q_prev[i]);
                let v = (q - q_prev) / dt;
                sum_vv += v * v;
                sum_cv += strings.c[i] * v;
                sum_k += resonator::stiffness_dt2(strings.a1[i], strings.a2[i]) * q * q_prev;
            }
            let (mu, l, gamma) = (strings.mu[s], strings.length[s], strings.gamma[s]);
            let kinetic = 0.25 * mu * l * sum_vv
                + mu * gamma * w_rate * sum_cv
                + 0.5 * mu * gamma * gamma * strings.m_tilde[s] * w_rate * w_rate;
            let potential =
                0.25 * mu * l * sum_k * inv_dt2 + 0.5 * strings.k_static[s] * w[p] * w_prev[p];
            string_energy += kinetic + potential;
        }

        // Sleeping strings: the tension energy of their tilt, as far as the
        // low board modes move the bridge.
        let low = board.low;
        for (&p, kappa) in self.points.sleep_list.iter().zip(&self.points.sleep_kappa) {
            let row = &board.shapes_low[p * low..(p + 1) * low];
            let w_low = kernels::dot(row, &board.a[..low]);
            let w_low_prev = kernels::dot(row, &board.a_prev[..low]);
            string_energy += 0.5 * kappa * w_low * w_low_prev;
        }

        let mut hammer_energy = 0.0;
        for hammer in &self.hammers {
            let v = (hammer.eta - hammer.eta_prev) / dt;
            hammer_energy += 0.5 * hammer.mass * v * v;
            for contact in &hammer.contacts {
                hammer_energy += 0.5
                    * (contact.felt.potential(contact.xi)
                        + contact.felt.potential(contact.xi_prev));
            }
        }

        Energy {
            strings: string_energy,
            board: board_energy,
            hammers: hammer_energy,
        }
    }
}
