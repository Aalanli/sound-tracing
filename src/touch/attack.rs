//! The attack of a note: its force shape, and the search for the force that
//! throws the hammer at a wanted speed.

use crate::action::{KeyParams, KeyState, LetOff};
use crate::config::{AttackShape, TouchConfig};
use crate::input::ForceSample;

/// Shortest ramp the converter writes, seconds. Force steps asked for by the
/// configuration (a rise or release time of zero) become ramps of this
/// length, because samples of one window need increasing times.
pub const MIN_RAMP: f64 = 1.0e-4;
/// Longest attack tried, seconds. A key that has not landed by then is not
/// going to under this force. (A pianissimo ramp takes about two seconds,
/// most of them spent below the down-weight.)
const MAX_ATTACK: f64 = 10.0;
/// Largest peak force tried when solving for a hammer speed, N.
const MAX_FORCE: f64 = 1000.0;
/// A half-sine attack is drawn with at least this many straight pieces.
const MIN_PULSE_PIECES: f64 = 8.0;

/// The force of an attack as a function of the time since it began.
///
/// The force is a polyline, the same one that is written to the performance,
/// so a trial run here and the action model later see the same force.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attack {
    pub shape: AttackShape,
    /// Peak force in newtons; for [`AttackShape::Ramp`] the slope in N/s.
    pub amplitude: f64,
    /// Time to the peak, seconds (unused by the ramp).
    rise: f64,
    /// Spacing of the samples of a curved shape, seconds.
    spacing: f64,
}

impl Attack {
    /// An attack of the configured shape with the given amplitude.
    pub fn new(touch: &TouchConfig, amplitude: f64) -> Self {
        let rise = touch.attack_rise_s.max(MIN_RAMP);
        Attack {
            shape: touch.attack_shape,
            amplitude,
            rise,
            spacing: touch
                .sample_spacing_s
                .min(2.0 * rise / MIN_PULSE_PIECES)
                .max(1.0e-5),
        }
    }

    /// The same attack with another amplitude.
    pub fn with_amplitude(&self, amplitude: f64) -> Self {
        Attack { amplitude, ..*self }
    }

    /// Time after which the shape has done its part: the key is either on
    /// its way down by then or will not go.
    fn shape_duration(&self) -> f64 {
        match self.shape {
            AttackShape::Constant => self.rise,
            AttackShape::Ramp => 0.0,
            AttackShape::HalfSine => 2.0 * self.rise,
        }
    }

    /// Value of the half sine at time `tau` into the pulse.
    fn pulse(&self, tau: f64) -> f64 {
        let length = 2.0 * self.rise;
        if tau >= length {
            0.0
        } else {
            self.amplitude * (std::f64::consts::PI * tau / length).sin()
        }
    }

    /// Force at time `tau` after the start of the attack.
    pub fn force(&self, tau: f64) -> f64 {
        if tau <= 0.0 {
            return 0.0;
        }
        match self.shape {
            AttackShape::Constant => self.amplitude * (tau / self.rise).min(1.0),
            AttackShape::Ramp => self.amplitude * tau,
            AttackShape::HalfSine => {
                let length = 2.0 * self.rise;
                if tau >= length {
                    return 0.0;
                }
                // Straight between the samples that are written out.
                let index = (tau / self.spacing).floor();
                let t0 = index * self.spacing;
                let t1 = ((index + 1.0) * self.spacing).min(length);
                let (f0, f1) = (self.pulse(t0), self.pulse(t1));
                f0 + (f1 - f0) * (tau - t0) / (t1 - t0)
            }
        }
    }

    /// Append the samples of an attack that starts at `start` and lasts for
    /// `duration`, ending with the force at that moment.
    pub fn write(&self, start: f64, duration: f64, out: &mut Vec<ForceSample>) {
        push_sample(out, start, 0.0);
        match self.shape {
            AttackShape::Constant => {
                if self.rise < duration {
                    push_sample(out, start + self.rise, self.amplitude);
                }
            }
            AttackShape::Ramp => {}
            AttackShape::HalfSine => {
                let length = 2.0 * self.rise;
                let mut index = 1.0;
                loop {
                    let tau = (index * self.spacing).min(length);
                    if tau >= duration {
                        break;
                    }
                    push_sample(out, start + tau, self.pulse(tau));
                    if tau >= length {
                        break;
                    }
                    index += 1.0;
                }
            }
        }
        push_sample(out, start + duration, self.force(duration));
    }
}

/// Append a sample, keeping times strictly increasing: a sample that does
/// not come after the last one replaces its force.
pub fn push_sample(out: &mut Vec<ForceSample>, t: f64, force: f64) {
    let force = force.max(0.0) as f32;
    match out.last_mut() {
        Some(last) if t <= last.t => last.force = force,
        _ => out.push(ForceSample { t, force }),
    }
}

/// The outcome of pressing a key with an attack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trial {
    /// The hammer leaving the key, if it did.
    pub let_off: Option<LetOff>,
    /// Time at which the attack is over: the key has landed on the keybed,
    /// or has stopped short of it, or was never going to move.
    pub end: f64,
    /// The key at the start of step `step`, the first one after the run.
    pub state: KeyState,
    pub step: i64,
}

/// Press a key that is in `state` at step `step` with an attack that begins
/// at time `start` (at or after the start of that step).
///
/// With `only_let_off` the run stops as soon as the hammer has left;
/// otherwise it continues until the attack is over.
pub fn try_attack(
    p: &KeyParams,
    mut state: KeyState,
    step: i64,
    start: f64,
    attack: &Attack,
    only_let_off: bool,
) -> Trial {
    let dt = p.dt;
    let mut let_off = None;
    let hopeless = attack.shape == AttackShape::Constant
        && attack.amplitude <= p.down_weight
        && state.v <= 0.0;
    let mut n = step;
    loop {
        let middle = (n as f64 + 0.5) * dt;
        let tau = middle - start;
        let events = state.step(p, n, attack.force(tau));
        n += 1;
        let now = n as f64 * dt;
        if events.let_off.is_some() {
            let_off = events.let_off;
            if only_let_off {
                return Trial {
                    let_off,
                    end: now,
                    state,
                    step: n,
                };
            }
        }
        if let Some(landing) = events.landing {
            return Trial {
                let_off,
                end: landing.time,
                state,
                step: n,
            };
        }
        let shape_done = now - start >= attack.shape_duration();
        // A pulse that is over leaves the key coasting; once it stops, that
        // was the attack. A constant force below the down-weight never moves
        // a key that is not already going down.
        let spent = match attack.shape {
            AttackShape::HalfSine => state.v <= 0.0,
            AttackShape::Constant => hopeless,
            AttackShape::Ramp => false,
        };
        if (shape_done && spent) || now - start >= MAX_ATTACK {
            return Trial {
                let_off,
                end: now.max(start + attack.shape_duration().max(MIN_RAMP)),
                state,
                step: n,
            };
        }
    }
}

/// Find a root of an increasing function between `lo` (where it is negative)
/// and `hi` (where it is not), by the Illinois variant of the false-position
/// method. Stops when the bracket is narrower than `x_tolerance` or the
/// value is within `f_tolerance` of zero; returns the best point found.
pub fn find_root(
    mut f: impl FnMut(f64) -> f64,
    (mut lo, mut f_lo): (f64, f64),
    (mut hi, mut f_hi): (f64, f64),
    x_tolerance: f64,
    f_tolerance: f64,
) -> f64 {
    let mut best = if f_hi.abs() <= f_lo.abs() { hi } else { lo };
    let mut best_value = f_hi.abs().min(f_lo.abs());
    let mut side = 0;
    for _ in 0..100 {
        if best_value <= f_tolerance || hi - lo <= x_tolerance {
            break;
        }
        let mut x = (lo * f_hi - hi * f_lo) / (f_hi - f_lo);
        if !(x > lo && x < hi) {
            x = 0.5 * (lo + hi);
        }
        let value = f(x);
        if value.abs() < best_value {
            best = x;
            best_value = value.abs();
        }
        if value < 0.0 {
            lo = x;
            f_lo = value;
            if side == -1 {
                f_hi *= 0.5;
            }
            side = -1;
        } else {
            hi = x;
            f_hi = value;
            if side == 1 {
                f_lo *= 0.5;
            }
            side = 1;
        }
    }
    best
}

/// Hammer speed at let-off for an attack, zero when the hammer is not thrown.
fn let_off_speed(p: &KeyParams, state: KeyState, step: i64, start: f64, attack: &Attack) -> f64 {
    try_attack(p, state, step, start, attack, true)
        .let_off
        .map_or(0.0, |let_off| let_off.hammer_speed)
}

/// The amplitude with which `shape` throws the hammer so that it leaves the
/// key at `let_off_speed`, from the given state of the key.
///
/// The hammer speed grows with the amplitude, so the search brackets the
/// answer by doubling and then closes in on it. When even the largest force
/// is not enough, that force is returned.
pub fn solve_amplitude(
    p: &KeyParams,
    state: KeyState,
    step: i64,
    start: f64,
    shape: &Attack,
    let_off_speed_wanted: f64,
) -> f64 {
    let key_speed = let_off_speed_wanted / p.lever_ratio;
    let travel = (p.let_off_x - state.x).max(0.1 * p.let_off_x);
    let (guess, limit) = match shape.shape {
        // Uniform acceleration over the travel.
        AttackShape::Constant => (
            p.down_weight + p.engaged_mass * key_speed * key_speed / (2.0 * travel),
            MAX_FORCE,
        ),
        // Force growing linearly from rest: x = s·t³/6m, v = s·t²/2m.
        AttackShape::Ramp => (
            2.0 / 9.0 * p.engaged_mass * key_speed.powi(3) / (travel * travel),
            MAX_FORCE / MIN_RAMP,
        ),
        // The pulse hands over its impulse, 2/π of peak times length.
        AttackShape::HalfSine => (
            p.engaged_mass * key_speed / (4.0 / std::f64::consts::PI * shape.rise),
            MAX_FORCE,
        ),
    };
    let error = |amplitude: f64| {
        let_off_speed(p, state, step, start, &shape.with_amplitude(amplitude))
            - let_off_speed_wanted
    };
    let mut lo = (0.0, -let_off_speed_wanted);
    let mut amplitude = guess.clamp(1.0e-3, limit);
    let hi = loop {
        let value = error(amplitude);
        if value >= 0.0 {
            break (amplitude, value);
        }
        if amplitude >= limit {
            return limit;
        }
        lo = (amplitude, value);
        amplitude = (2.0 * amplitude).min(limit);
    };
    // Move the lower end up as well when the first guess was far too high.
    let mut probe = 0.5 * hi.0;
    let mut hi = hi;
    while lo.0 == 0.0 && probe > 1.0e-6 {
        let value = error(probe);
        if value < 0.0 {
            lo = (probe, value);
        } else {
            hi = (probe, value);
            probe *= 0.5;
        }
    }
    find_root(error, lo, hi, 1.0e-9 * hi.0, 1.0e-6 * let_off_speed_wanted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::ForceTrack;
    use crate::config::Config;

    fn touch_with(shape: AttackShape) -> TouchConfig {
        TouchConfig {
            attack_shape: shape,
            ..TouchConfig::default()
        }
    }

    #[test]
    fn written_samples_reproduce_the_force() {
        for shape in [
            AttackShape::Constant,
            AttackShape::Ramp,
            AttackShape::HalfSine,
        ] {
            let amplitude = if shape == AttackShape::Ramp {
                300.0
            } else {
                12.0
            };
            let attack = Attack::new(&touch_with(shape), amplitude);
            for duration in [0.0025, 0.0061, 0.03] {
                let mut samples = Vec::new();
                attack.write(1.0, duration, &mut samples);
                assert!(samples.windows(2).all(|pair| pair[1].t > pair[0].t));
                assert_eq!(samples[0].force, 0.0);
                assert!((samples.last().unwrap().t - (1.0 + duration)).abs() < 1e-12);
                let mut track = ForceTrack::single(&samples);
                for i in 0..=200 {
                    let tau = duration * i as f64 / 200.0;
                    let written = track.force_at(1.0 + tau);
                    let direct = attack.force(tau);
                    assert!(
                        (written - direct).abs() <= 1e-5 * amplitude.max(1.0),
                        "{shape:?} at {tau}: {written} vs {direct}"
                    );
                }
            }
        }
    }

    #[test]
    fn half_sine_peaks_at_the_rise_time() {
        let touch = touch_with(AttackShape::HalfSine);
        let attack = Attack::new(&touch, 10.0);
        assert!((attack.force(touch.attack_rise_s) - 10.0).abs() < 1e-9);
        assert_eq!(attack.force(2.0 * touch.attack_rise_s), 0.0);
        assert_eq!(attack.force(1.0), 0.0);
        assert!(attack.force(0.5 * touch.attack_rise_s) > 6.0);
    }

    #[test]
    fn find_root_closes_in_on_the_root() {
        let root = find_root(|x| x * x * x - 2.0, (0.0, -2.0), (4.0, 62.0), 1e-12, 1e-12);
        assert!((root - 2f64.cbrt()).abs() < 1e-9);
    }

    #[test]
    fn solved_amplitude_gives_the_wanted_speed() {
        let config = Config::default();
        for shape in [
            AttackShape::Constant,
            AttackShape::Ramp,
            AttackShape::HalfSine,
        ] {
            let template = Attack::new(&touch_with(shape), 1.0);
            for key in [21u8, 60, 108] {
                let p = KeyParams::new(&config, key);
                for speed in [0.35, 1.0, 2.5, 5.5] {
                    let wanted = p.let_off_speed_for(speed);
                    let amplitude =
                        solve_amplitude(&p, KeyState::rest(), 0, 0.0, &template, wanted);
                    let attack = template.with_amplitude(amplitude);
                    let trial = try_attack(&p, KeyState::rest(), 0, 0.0, &attack, false);
                    let (_, reached) = trial.let_off.unwrap().strike.unwrap();
                    assert!(
                        (reached - speed).abs() < 1e-4 * speed,
                        "{shape:?}, key {key}: wanted {speed}, got {reached}"
                    );
                    // The slowest of these, a pianissimo ramp, spends well
                    // over a second below the down-weight before the key
                    // moves.
                    assert!(
                        trial.end > 0.0 && trial.end < 3.0,
                        "{shape:?}: {}",
                        trial.end
                    );
                }
            }
        }
    }
}
