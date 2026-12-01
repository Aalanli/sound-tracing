//! The hammer felt and the implicit solve for the contact forces.
//!
//! The felt is a one-sided nonlinear spring with hysteresis,
//! `F = K·ξᵖ·(1 + μ·ξ̇)` for compression `ξ > 0`. With the stored energy
//! `V(ξ) = K·ξᵖ⁺¹/(p + 1)` this reads `F = V′(ξ) + μ·dV/dt`.
//!
//! In the time stepping the force that acts during step `n` is defined from
//! the compressions one step before and one step after:
//!
//! ```text
//! Fⁿ = [V(ξⁿ⁺¹) − V(ξⁿ⁻¹)] / (ξⁿ⁺¹ − ξⁿ⁻¹)  +  μ·[V(ξⁿ⁺¹) − V(ξⁿ⁻¹)] / (2·dt)
//! ```
//!
//! (never negative: felt does not pull). The first term is a discrete
//! gradient of `V`: the work it does over the step equals the change of
//! `½·(V(ξⁿ⁺¹) + V(ξⁿ)) − ½·(V(ξⁿ) + V(ξⁿ⁻¹))` exactly, so hammer, strings
//! and board keep an exact energy balance through the contact. The second
//! term always removes energy, because `V` grows with `ξ`.
//!
//! `ξⁿ⁺¹` depends on the force itself: linearly, through the one-step
//! compliance of the hammer, the string under it and the board. That gives a
//! small system `x + A·F(x) = ξ*` for the new compressions `x`, with `A`
//! symmetric positive definite and each `Fᵢ` non-decreasing in `xᵢ`, hence
//! with exactly one solution, found by Newton's method.

/// The felt of one contact.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub(crate) struct Felt {
    /// Stiffness K, N/mᵖ.
    pub stiffness: f64,
    /// Exponent p.
    pub exponent: f64,
    /// Hysteresis μ, s/m.
    pub hysteresis: f64,
}

impl Felt {
    /// Stored energy `V(ξ)`, J.
    #[inline]
    pub(crate) fn potential(&self, xi: f64) -> f64 {
        if xi > 0.0 {
            self.stiffness * xi.powf(self.exponent + 1.0) / (self.exponent + 1.0)
        } else {
            0.0
        }
    }

    /// Static force `V′(ξ) = K·ξᵖ`, N.
    #[inline]
    pub(crate) fn spring(&self, xi: f64) -> f64 {
        if xi > 0.0 {
            self.stiffness * xi.powf(self.exponent)
        } else {
            0.0
        }
    }

    /// The force acting during a step whose neighbouring compressions are
    /// `next` and `prev`, and its derivative with respect to `next`.
    pub(crate) fn step_force(&self, next: f64, prev: f64, dt: f64) -> (f64, f64) {
        if next <= 0.0 && prev <= 0.0 {
            return (0.0, 0.0);
        }
        let p = self.exponent;
        let d = next - prev;
        let (v_next, v_prev) = (self.potential(next), self.potential(prev));
        let slope_next = self.spring(next);
        // Secant slope of V between the two compressions and its derivative.
        let (secant, d_secant) = if d.abs() <= 1e-3 * next.max(prev) {
            // Both are positive and close: the quotient would cancel, so use
            // the expansion around the midpoint.
            let m = 0.5 * (next + prev);
            let r = d / m;
            let s = self.stiffness * m.powf(p);
            let r2 = r * r;
            let series = 1.0
                + p * (p - 1.0) * r2 / 24.0
                + p * (p - 1.0) * (p - 2.0) * (p - 3.0) * r2 * r2 / 1920.0;
            (s * series, s * p / m * (0.5 + (p - 1.0) * r / 12.0))
        } else {
            let secant = (v_next - v_prev) / d;
            (secant, (slope_next - secant) / d)
        };
        let rate = self.hysteresis / (2.0 * dt);
        let force = secant + rate * (v_next - v_prev);
        if force <= 0.0 {
            (0.0, 0.0)
        } else {
            (force, d_secant + rate * slope_next)
        }
    }
}

/// Largest number of Newton iterations per step.
const MAX_ITERATIONS: usize = 60;
/// Residual, relative to the compressions, at which the iteration stops.
const TOLERANCE: f64 = 1e-13;

/// Workspace of the contact solve. One entry per active contact.
#[derive(Default)]
pub(crate) struct ContactSolver {
    n: usize,
    /// Compliance matrix `A`, row-major `n × n`: the reduction of compression
    /// `i` at the next step per unit force on contact `j` during this step.
    pub compliance: Vec<f64>,
    pub felt: Vec<Felt>,
    /// Compressions at the next step if no contact force acted.
    pub xi_star: Vec<f64>,
    /// Compressions at the previous step.
    pub xi_prev: Vec<f64>,
    /// Solution: compressions at the next step.
    pub x: Vec<f64>,
    /// Solution: contact forces. On entry, the forces of the previous step
    /// (used for the initial guess).
    pub force: Vec<f64>,
    d_force: Vec<f64>,
    residual: Vec<f64>,
    delta: Vec<f64>,
    x_trial: Vec<f64>,
    jacobian: Vec<f64>,
}

impl ContactSolver {
    /// Size the workspace for `n` contacts and clear it.
    pub(crate) fn resize(&mut self, n: usize) {
        self.n = n;
        self.compliance.clear();
        self.compliance.resize(n * n, 0.0);
        self.jacobian.clear();
        self.jacobian.resize(n * n, 0.0);
        self.felt.clear();
        self.felt.resize(n, Felt::default());
        for v in [
            &mut self.xi_star,
            &mut self.xi_prev,
            &mut self.x,
            &mut self.force,
            &mut self.d_force,
            &mut self.residual,
            &mut self.delta,
            &mut self.x_trial,
        ] {
            v.clear();
            v.resize(n, 0.0);
        }
    }

    /// Forces and residual `x − ξ* + A·F(x)` at `x`; returns the largest
    /// absolute residual.
    fn evaluate(&mut self, trial: bool, dt: f64) -> f64 {
        let n = self.n;
        let x = if trial { &self.x_trial } else { &self.x };
        for (i, &xi) in x.iter().enumerate() {
            let (f, df) = self.felt[i].step_force(xi, self.xi_prev[i], dt);
            self.force[i] = f;
            self.d_force[i] = df;
        }
        let mut worst = 0.0f64;
        for (i, &xi) in x.iter().enumerate() {
            let row = &self.compliance[i * n..(i + 1) * n];
            let mut r = xi - self.xi_star[i];
            for (a, f) in row.iter().zip(&self.force) {
                r += a * f;
            }
            self.residual[i] = r;
            worst = worst.max(r.abs());
        }
        worst
    }

    /// Solve for the compressions and forces of this step. Returns false if
    /// the iteration did not reach the tolerance (the best iterate is kept).
    pub(crate) fn solve(&mut self, dt: f64) -> bool {
        let n = self.n;
        if n == 0 {
            return true;
        }
        // Initial guess: the forces of the previous step.
        for i in 0..n {
            let row = &self.compliance[i * n..(i + 1) * n];
            let mut x = self.xi_star[i];
            for (a, f) in row.iter().zip(&self.force) {
                x -= a * f;
            }
            self.x[i] = x;
        }
        let mut worst = self.evaluate(false, dt);
        for _ in 0..MAX_ITERATIONS {
            let scale = self
                .x
                .iter()
                .zip(&self.xi_star)
                .fold(0.0f64, |m, (a, b)| m.max(a.abs()).max(b.abs()));
            if worst <= TOLERANCE * scale {
                return true;
            }
            // Newton step: (I + A·diag(F′))·δ = −r.
            for i in 0..n {
                for j in 0..n {
                    self.jacobian[i * n + j] = self.compliance[i * n + j] * self.d_force[j];
                }
                self.jacobian[i * n + i] += 1.0;
                self.delta[i] = -self.residual[i];
            }
            if !solve_linear(&mut self.jacobian, &mut self.delta, n) {
                return false;
            }
            // Backtrack until the residual falls.
            let mut lambda = 1.0;
            loop {
                for i in 0..n {
                    self.x_trial[i] = self.x[i] + lambda * self.delta[i];
                }
                let trial = self.evaluate(true, dt);
                if trial < worst || lambda < 1e-6 {
                    std::mem::swap(&mut self.x, &mut self.x_trial);
                    worst = trial;
                    break;
                }
                lambda *= 0.5;
            }
        }
        let scale = self
            .x
            .iter()
            .zip(&self.xi_star)
            .fold(0.0f64, |m, (a, b)| m.max(a.abs()).max(b.abs()));
        worst <= 1e3 * TOLERANCE * scale
    }
}

/// Solve `m·x = b` in place by Gaussian elimination with partial pivoting.
/// `m` is row-major `n × n` and is destroyed; `b` receives the solution.
/// Returns false for a singular matrix.
pub(crate) fn solve_linear(m: &mut [f64], b: &mut [f64], n: usize) -> bool {
    for col in 0..n {
        let mut pivot = col;
        let mut best = m[col * n + col].abs();
        for row in col + 1..n {
            let v = m[row * n + col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best == 0.0 || !best.is_finite() {
            return false;
        }
        if pivot != col {
            for k in 0..n {
                m.swap(col * n + k, pivot * n + k);
            }
            b.swap(col, pivot);
        }
        let inv = 1.0 / m[col * n + col];
        for row in col + 1..n {
            let factor = m[row * n + col] * inv;
            if factor != 0.0 {
                for k in col + 1..n {
                    m[row * n + k] -= factor * m[col * n + k];
                }
                b[row] -= factor * b[col];
            }
        }
    }
    for col in (0..n).rev() {
        let mut v = b[col];
        for k in col + 1..n {
            v -= m[col * n + k] * b[k];
        }
        b[col] = v / m[col * n + col];
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const FELT: Felt = Felt {
        stiffness: 4.5e9,
        exponent: 2.5,
        hysteresis: 0.1,
    };

    #[test]
    fn step_force_tends_to_the_felt_law() {
        // For a slowly changing compression the step force is K·ξᵖ·(1 + μ·ξ̇).
        let dt = 1e-6;
        let (xi, rate) = (4e-4, 0.8);
        let (f, _) = FELT.step_force(xi + rate * dt, xi - rate * dt, dt);
        let want = FELT.stiffness * xi.powf(FELT.exponent) * (1.0 + FELT.hysteresis * rate);
        assert!((f / want - 1.0).abs() < 1e-5, "{f} vs {want}");
        // No force without compression, none when the felt would pull.
        assert_eq!(FELT.step_force(-1e-5, -2e-5, dt), (0.0, 0.0));
        let fast_release = Felt {
            hysteresis: 10.0,
            ..FELT
        };
        assert_eq!(fast_release.step_force(1e-4, 4e-4, 1e-5).0, 0.0);
    }

    #[test]
    fn series_and_quotient_agree() {
        // Around the switch between the two formulas of the secant slope.
        let dt = 1e-5;
        let m = 5e-4;
        for rel in [0.9e-3, 0.999e-3, 1.001e-3, 1.1e-3] {
            let d = rel * m;
            let (f, _) = FELT.step_force(m + d / 2.0, m - d / 2.0, dt);
            // Reference in higher effective precision: integrate V′ exactly
            // through the antiderivative with a compensated difference.
            let p1 = FELT.exponent + 1.0;
            let a = m + d / 2.0;
            let b = m - d / 2.0;
            // V(a) − V(b) = K/(p+1)·b^(p+1)·((a/b)^(p+1) − 1), via exp_m1.
            let ratio = (p1 * (a / b).ln()).exp_m1();
            let dv = FELT.stiffness / p1 * b.powf(p1) * ratio;
            let want = dv / d + FELT.hysteresis / (2.0 * dt) * dv;
            assert!((f / want - 1.0).abs() < 1e-11, "rel {rel}: {f} vs {want}");
        }
    }

    #[test]
    fn derivative_matches_finite_differences() {
        let dt = 1e-5;
        for (next, prev) in [
            (3e-4, 1e-4),
            (3e-4, -1e-4),
            (2e-4, 2.00001e-4),
            (1e-4, 2e-4),
        ] {
            let (_, df) = FELT.step_force(next, prev, dt);
            let e = 1e-9;
            let (hi, _) = FELT.step_force(next + e, prev, dt);
            let (lo, _) = FELT.step_force(next - e, prev, dt);
            let numeric = (hi - lo) / (2.0 * e);
            assert!(
                (df - numeric).abs() <= 1e-4 * numeric.abs().max(1.0),
                "({next}, {prev}): {df} vs {numeric}"
            );
        }
    }

    #[test]
    fn discrete_gradient_closes_the_work_balance() {
        // Force × displacement over a step = change of stored energy + loss,
        // with a non-negative loss.
        let dt = 1e-5;
        for (next, prev) in [(3e-4, 1e-4), (1e-4, 3e-4), (2e-4, -1e-4), (-1e-5, 2e-4)] {
            let (f, _) = FELT.step_force(next, prev, dt);
            let loss = f * (next - prev) - (FELT.potential(next) - FELT.potential(prev));
            assert!(loss >= -1e-18, "({next}, {prev}): loss {loss}");
            let lossless = Felt {
                hysteresis: 0.0,
                ..FELT
            };
            let (f, _) = lossless.step_force(next, prev, dt);
            let balance = f * (next - prev) - (lossless.potential(next) - lossless.potential(prev));
            assert!(balance.abs() < 1e-15, "({next}, {prev}): balance {balance}");
        }
    }

    #[test]
    fn solver_finds_the_root_of_a_coupled_system() {
        let dt = 1.0 / 96_000.0;
        let mut ws = ContactSolver::default();
        ws.resize(3);
        // Shared hammer compliance plus individual string compliances.
        let shared = dt * dt / 0.0085;
        let own = [2.0e-6 * dt / 1e-5, 2.2e-6 * dt / 1e-5, 1.9e-6 * dt / 1e-5];
        for (i, own) in own.iter().enumerate() {
            for j in 0..3 {
                ws.compliance[i * 3 + j] = shared + if i == j { *own } else { 0.0 };
            }
            ws.felt[i] = Felt {
                stiffness: 1.5e9 * (1.0 + 0.1 * i as f64),
                ..FELT
            };
        }
        ws.xi_star.copy_from_slice(&[4.0e-4, 3.5e-4, -1.0e-5]);
        ws.xi_prev.copy_from_slice(&[3.0e-4, 3.6e-4, 1.0e-5]);
        assert!(ws.solve(dt));
        for i in 0..3 {
            let (f, _) = ws.felt[i].step_force(ws.x[i], ws.xi_prev[i], dt);
            assert_eq!(f, ws.force[i]);
            let mut r = ws.x[i] - ws.xi_star[i];
            for j in 0..3 {
                r += ws.compliance[i * 3 + j] * ws.force[j];
            }
            assert!(r.abs() < 1e-15, "contact {i}: residual {r}");
        }
        assert!(ws.force[0] > 0.0 && ws.force[1] > 0.0);
    }

    #[test]
    fn linear_solver_handles_pivoting() {
        let mut m = vec![0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 3.0, 0.0, 1.0];
        let mut b = vec![5.0, 3.0, 6.0];
        assert!(solve_linear(&mut m, &mut b, 3));
        // 2y + z = 5, x + y = 3, 3x + z = 6  →  x = 1, y = 2, z = 3... check:
        let (x, y, z) = (b[0], b[1], b[2]);
        assert!((2.0 * y + z - 5.0).abs() < 1e-12);
        assert!((x + y - 3.0).abs() < 1e-12);
        assert!((3.0 * x + z - 6.0).abs() < 1e-12);
        let mut singular = vec![1.0, 2.0, 2.0, 4.0];
        let mut b = vec![1.0, 2.0];
        assert!(!solve_linear(&mut singular, &mut b, 2));
    }
}
