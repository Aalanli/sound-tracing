//! Interpolated parameter curves used throughout the configuration.
//!
//! Most piano parameters vary smoothly across the keyboard. Instead of 88
//! rows per parameter, the configuration gives values at a few anchor keys and
//! interpolates between them.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// How a [`Curve`] interpolates between its points.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Interp {
    /// Straight lines between points.
    #[default]
    Linear,
    /// Straight lines in log(y); every value must be positive.
    Log,
    /// The value of the nearest point at or below x (a staircase).
    Step,
}

/// A function of one variable given by sample points.
///
/// In TOML: `{ interp = "log", points = [[21, 2.01], [60, 0.64], [108, 0.051]] }`.
/// Outside the range of the points the end values are held.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Curve {
    /// Interpolation rule, `linear` when omitted.
    #[serde(default)]
    pub interp: Interp,
    /// `(x, y)` pairs with strictly increasing x.
    pub points: Vec<(f64, f64)>,
}

impl Curve {
    /// A curve with the same value everywhere.
    pub fn constant(value: f64) -> Self {
        Curve {
            interp: Interp::Linear,
            points: vec![(0.0, value)],
        }
    }

    /// A linearly interpolated curve.
    pub fn linear(points: &[(f64, f64)]) -> Self {
        Curve {
            interp: Interp::Linear,
            points: points.to_vec(),
        }
    }

    /// A curve interpolated linearly in log(y).
    pub fn log(points: &[(f64, f64)]) -> Self {
        Curve {
            interp: Interp::Log,
            points: points.to_vec(),
        }
    }

    /// A staircase curve.
    pub fn step(points: &[(f64, f64)]) -> Self {
        Curve {
            interp: Interp::Step,
            points: points.to_vec(),
        }
    }

    /// Evaluate at `x`. An empty curve evaluates to zero.
    pub fn eval(&self, x: f64) -> f64 {
        let pts = &self.points;
        let Some(&(x0, y0)) = pts.first() else {
            return 0.0;
        };
        if x <= x0 {
            return y0;
        }
        let &(xn, yn) = pts.last().expect("non-empty");
        if x >= xn {
            return yn;
        }
        // Index of the first point with px > x; the segment is [i - 1, i].
        let i = pts.partition_point(|&(px, _)| px <= x);
        let (xa, ya) = pts[i - 1];
        let (xb, yb) = pts[i];
        match self.interp {
            Interp::Step => ya,
            Interp::Linear => ya + (yb - ya) * (x - xa) / (xb - xa),
            Interp::Log => {
                let t = (x - xa) / (xb - xa);
                (ya.ln() + (yb.ln() - ya.ln()) * t).exp()
            }
        }
    }

    /// Evaluate at a MIDI key number.
    pub fn eval_key(&self, key: u8) -> f64 {
        self.eval(key as f64)
    }

    /// Check that the curve is usable; `name` is used in the error message.
    pub fn validate(&self, name: &str) -> Result<()> {
        if self.points.is_empty() {
            return Err(Error::Config(format!("{name}: curve has no points")));
        }
        for (i, &(x, y)) in self.points.iter().enumerate() {
            if !x.is_finite() || !y.is_finite() {
                return Err(Error::Config(format!("{name}: point {i} is not finite")));
            }
            if self.interp == Interp::Log && y <= 0.0 {
                return Err(Error::Config(format!(
                    "{name}: log interpolation needs positive values, point {i} is {y}"
                )));
            }
            if i > 0 && x <= self.points[i - 1].0 {
                return Err(Error::Config(format!(
                    "{name}: x values must be strictly increasing (point {i})"
                )));
            }
        }
        Ok(())
    }

    /// Check the curve and that every value lies in `[min, max]`.
    pub fn validate_range(&self, name: &str, min: f64, max: f64) -> Result<()> {
        self.validate(name)?;
        for &(_, y) in &self.points {
            if y < min || y > max {
                return Err(Error::Config(format!(
                    "{name}: value {y} is outside [{min}, {max}]"
                )));
            }
        }
        Ok(())
    }
}

/// A control signal over time: piecewise linear between breakpoints, held
/// constant before the first and after the last one. An empty envelope is zero.
///
/// This is the runtime counterpart of [`Curve`], used for signals passed
/// between simulation stages (damper lift, pedal position).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct Envelope {
    /// Breakpoint times in seconds, non-decreasing.
    pub times: Vec<f64>,
    /// Value at each breakpoint.
    pub values: Vec<f64>,
}

impl Envelope {
    /// An envelope with the same value at all times.
    pub fn constant(value: f64) -> Self {
        Envelope {
            times: vec![0.0],
            values: vec![value],
        }
    }

    /// Number of breakpoints.
    pub fn len(&self) -> usize {
        self.times.len()
    }

    /// True when there are no breakpoints (the envelope is zero everywhere).
    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// Append a breakpoint. Times must not decrease; a breakpoint that repeats
    /// the previous value at a later time is still stored.
    pub fn push(&mut self, time: f64, value: f64) {
        debug_assert!(
            self.times.last().is_none_or(|&last| time >= last),
            "envelope times must not decrease"
        );
        self.times.push(time);
        self.values.push(value);
    }

    /// Value at time `t`.
    pub fn value_at(&self, t: f64) -> f64 {
        let n = self.times.len();
        if n == 0 {
            return 0.0;
        }
        if t <= self.times[0] {
            return self.values[0];
        }
        if t >= self.times[n - 1] {
            return self.values[n - 1];
        }
        let i = self.times.partition_point(|&x| x <= t);
        let (ta, tb) = (self.times[i - 1], self.times[i]);
        let (va, vb) = (self.values[i - 1], self.values[i]);
        if tb <= ta {
            vb
        } else {
            va + (vb - va) * (t - ta) / (tb - ta)
        }
    }

    /// Time of the last breakpoint, or zero for an empty envelope.
    pub fn last_time(&self) -> f64 {
        self.times.last().copied().unwrap_or(0.0)
    }

    /// Largest breakpoint value, or zero for an empty envelope.
    pub fn max_value(&self) -> f64 {
        self.values.iter().copied().fold(0.0, f64::max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_interpolates_and_clamps() {
        let c = Curve::linear(&[(0.0, 1.0), (10.0, 3.0)]);
        assert_eq!(c.eval(-5.0), 1.0);
        assert_eq!(c.eval(5.0), 2.0);
        assert_eq!(c.eval(50.0), 3.0);
    }

    #[test]
    fn log_interpolates_geometrically() {
        let c = Curve::log(&[(0.0, 1.0), (2.0, 100.0)]);
        assert!((c.eval(1.0) - 10.0).abs() < 1e-9);
    }

    #[test]
    fn step_holds_the_lower_point() {
        let c = Curve::step(&[(21.0, 1.0), (29.0, 2.0), (41.0, 3.0)]);
        assert_eq!(c.eval_key(21), 1.0);
        assert_eq!(c.eval_key(28), 1.0);
        assert_eq!(c.eval_key(29), 2.0);
        assert_eq!(c.eval_key(108), 3.0);
    }

    #[test]
    fn validation_rejects_bad_curves() {
        assert!(Curve::linear(&[]).validate("c").is_err());
        assert!(
            Curve::linear(&[(1.0, 0.0), (1.0, 2.0)])
                .validate("c")
                .is_err()
        );
        assert!(Curve::log(&[(0.0, 0.0), (1.0, 2.0)]).validate("c").is_err());
        assert!(Curve::log(&[(0.0, 1.0), (1.0, 2.0)]).validate("c").is_ok());
    }

    #[test]
    fn envelope_holds_ends_and_interpolates() {
        let mut e = Envelope::default();
        assert_eq!(e.value_at(1.0), 0.0);
        e.push(1.0, 0.0);
        e.push(2.0, 1.0);
        assert_eq!(e.value_at(0.0), 0.0);
        assert!((e.value_at(1.5) - 0.5).abs() < 1e-12);
        assert_eq!(e.value_at(9.0), 1.0);
        assert_eq!(e.last_time(), 2.0);
    }
}
