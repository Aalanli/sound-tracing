//! A pedal: a spring between two stops that follows the foot with a lag.

use crate::config::PedalMechanics;

use super::force::ForceTrack;

/// Distance to its target below which a pedal is taken to have arrived.
const SETTLED: f64 = 1.0e-6;

/// Where the pedal comes to rest under a steady foot force: 0 up, 1 down.
pub fn target_position(mechanics: &PedalMechanics, force: f64) -> f64 {
    ((force - mechanics.rest_force_n) / (mechanics.full_force_n - mechanics.rest_force_n))
        .clamp(0.0, 1.0)
}

/// Follow a pedal over its force track on the time grid `t = n·dt`.
///
/// The position starts at 0 and approaches the target with the pedal's time
/// constant. `observe(time, before, after)` is called for every step with
/// the positions at its two ends, and with equal positions at the start and
/// at the end of every stretch during which the pedal did not move. Returns
/// the time at which the pedal stopped for good.
pub fn drive_pedal(
    mechanics: &PedalMechanics,
    track: &mut ForceTrack,
    dt: f64,
    mut observe: impl FnMut(f64, f64, f64),
) -> f64 {
    let Some(start) = track.start() else {
        return 0.0;
    };
    let follow = if mechanics.time_constant_s > 0.0 {
        1.0 - (-dt / mechanics.time_constant_s).exp()
    } else {
        1.0
    };
    let span = mechanics.full_force_n - mechanics.rest_force_n;
    let mut position = 0.0f64;
    // `Some` while the pedal sits at its target.
    let mut settled = Some(0.0f64);
    let mut n = (start / dt).floor() as i64;
    observe(n as f64 * dt, position, position);
    loop {
        if let Some(at) = settled {
            // Forces that leave the target where it is.
            let (lo, hi) = if at <= 0.0 {
                (f64::NEG_INFINITY, mechanics.rest_force_n)
            } else if at >= 1.0 {
                (mechanics.full_force_n, f64::INFINITY)
            } else {
                let force = mechanics.rest_force_n + at * span;
                let slack = SETTLED * span;
                (force - slack, force + slack)
            };
            match track.next_exit(n as f64 * dt, lo, hi) {
                None => return n as f64 * dt,
                Some(wake) => {
                    let target = (wake / dt).floor() as i64;
                    if target > n {
                        n = target;
                        observe(n as f64 * dt, position, position);
                    }
                }
            }
        }
        let force = track.force_at((n as f64 + 0.5) * dt);
        let target = target_position(mechanics, force);
        let before = position;
        position += (target - position) * follow;
        if (target - position).abs() < SETTLED {
            position = target;
            settled = Some(target);
        } else {
            settled = None;
        }
        n += 1;
        observe(n as f64 * dt, before, position);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{Channel, Pedal, PressWindow};

    #[test]
    fn follows_the_force_with_its_time_constant() {
        let mechanics = PedalMechanics::default();
        let full = mechanics.full_force_n as f32;
        let window = PressWindow::new(
            Channel::Pedal(Pedal::Sustain),
            &[(0.1, full), (1.0, full), (1.0001, 0.0), (3.0, 0.0)],
        );
        let mut track = ForceTrack::single(&window.samples);
        let dt = 1.0e-4;
        let mut trace = Vec::new();
        let end = drive_pedal(&mechanics, &mut track, dt, |t, _, p| trace.push((t, p)));
        let at = |time: f64| {
            trace
                .iter()
                .rev()
                .find(|&&(t, _)| t <= time + 1e-9)
                .map_or(0.0, |&(_, p)| p)
        };
        // One time constant after the step the pedal is 1 − 1/e of the way.
        let tau = mechanics.time_constant_s;
        assert!((at(0.1 + tau) - (1.0 - (-1.0f64).exp())).abs() < 0.01);
        assert_eq!(at(0.9), 1.0);
        assert!((at(1.0001 + tau) - (-1.0f64).exp()).abs() < 0.01);
        assert_eq!(at(2.0), 0.0);
        // It has settled long before the window ends, and the long holds
        // were skipped rather than stepped through.
        assert!(end > 1.0 && end < 1.5, "end = {end}");
        assert!(trace.len() < 5000, "{} steps", trace.len());
    }

    #[test]
    fn target_is_clamped_between_the_stops() {
        let mechanics = PedalMechanics::default();
        assert_eq!(target_position(&mechanics, 0.0), 0.0);
        assert_eq!(target_position(&mechanics, mechanics.rest_force_n), 0.0);
        assert_eq!(target_position(&mechanics, 1000.0), 1.0);
        let mid = 0.5 * (mechanics.rest_force_n + mechanics.full_force_n);
        assert!((target_position(&mechanics, mid) - 0.5).abs() < 1e-12);
    }
}
