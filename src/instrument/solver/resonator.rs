//! The exact two-step recursion of a damped oscillator.
//!
//! A mode with natural angular frequency `ω` and amplitude decay rate `σ`
//! obeys `q̈ + 2σ·q̇ + ω²·q = f`. Its free motion `e^(−σt)·cos(t·√(ω² − σ²))`
//! satisfies, exactly, the recursion
//!
//! ```text
//! q⁺ = a₁·q − a₂·q⁻ + b·f
//! a₁ = 2·e^(−σ·dt)·cos(dt·√(ω² − σ²)),   a₂ = e^(−2σ·dt),   b = dt²·(1 + a₂)/2
//! ```
//!
//! which is the centred-difference scheme
//! `δₜₜq + 2σ̃·δₜq + ω̃²·q = f` with a warped damping `σ̃` and stiffness `ω̃²`:
//!
//! ```text
//! σ̃·dt = (1 − a₂)/(1 + a₂),      ω̃²·dt² = 2 − 2·a₁/(1 + a₂)
//! ```
//!
//! The warped quantities are what the discrete energy is built from.

/// `(a₁, a₂)` for a mode with natural frequency `omega` (rad/s) and decay
/// rate `sigma` (1/s) at time step `dt`. Overdamped modes (`σ > ω`) are
/// handled: the cosine becomes a hyperbolic cosine.
pub(crate) fn coefficients(omega: f64, sigma: f64, dt: f64) -> (f64, f64) {
    let e = (-sigma * dt).exp();
    let d = omega * omega - sigma * sigma;
    let a1 = if d >= 0.0 {
        2.0 * e * (dt * d.sqrt()).cos()
    } else {
        2.0 * e * (dt * (-d).sqrt()).cosh()
    };
    (a1, e * e)
}

/// `ω̃²·dt²`, the warped stiffness times `dt²`. Written in terms of `a₁ − 2`
/// and `1 − a₂` so that it stays accurate for slow modes.
#[inline(always)]
pub(crate) fn stiffness_dt2(a1: f64, a2: f64) -> f64 {
    -2.0 * ((a1 - 2.0) + (1.0 - a2)) / (1.0 + a2)
}

/// `σ̃·dt`, the warped damping times `dt`.
#[inline(always)]
pub(crate) fn damping_dt(a2: f64) -> f64 {
    (1.0 - a2) / (1.0 + a2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recursion_reproduces_the_analytic_solution() {
        let dt = 1.0 / 96_000.0;
        for (omega, sigma) in [
            (2.0 * std::f64::consts::PI * 440.0, 3.0),
            (2.0 * std::f64::consts::PI * 30.0, 0.0),
            (2.0 * std::f64::consts::PI * 12_000.0, 40.0),
            (50.0, 400.0), // overdamped
        ] {
            let (a1, a2) = coefficients(omega, sigma, dt);
            let exact = |t: f64| {
                let d = omega * omega - sigma * sigma;
                if d >= 0.0 {
                    (-sigma * t).exp() * (t * d.sqrt()).cos()
                } else {
                    (-sigma * t).exp() * (t * (-d).sqrt()).cosh()
                }
            };
            let (mut prev, mut cur) = (exact(-dt), exact(0.0));
            for n in 1..=20_000 {
                let next = a1 * cur - a2 * prev;
                prev = cur;
                cur = next;
                let want = exact(n as f64 * dt);
                assert!(
                    (cur - want).abs() < 1e-9,
                    "omega {omega} sigma {sigma} step {n}: {cur} vs {want}"
                );
            }
        }
    }

    #[test]
    fn warped_parameters_are_consistent() {
        let dt = 1.0 / 48_000.0;
        let (omega, sigma) = (2.0 * std::f64::consts::PI * 1000.0, 5.0);
        let (a1, a2) = coefficients(omega, sigma, dt);
        let s = damping_dt(a2);
        let w = stiffness_dt2(a1, a2);
        // The centred scheme (1 + σ̃dt)·q⁺ = (2 − ω̃²dt²)·q − (1 − σ̃dt)·q⁻.
        assert!(((2.0 - w) / (1.0 + s) - a1).abs() < 1e-14);
        assert!(((1.0 - s) / (1.0 + s) - a2).abs() < 1e-14);
        // Close to the continuous values for a well resolved mode.
        assert!((s / dt - sigma).abs() < 1e-6 * sigma);
        assert!((w.sqrt() / dt - omega).abs() < 2e-3 * omega);
        // Stiffness stays non-negative when overdamped.
        let (a1, a2) = coefficients(10.0, 500.0, dt);
        assert!(stiffness_dt2(a1, a2) >= 0.0);
    }
}
