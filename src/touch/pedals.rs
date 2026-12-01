//! Pedal controllers as foot forces.

use crate::config::PedalTouchConfig;
use crate::input::{Channel, ForceSample, Pedal, PressWindow};
use crate::midi::PedalEvent;

use super::attack::{MIN_RAMP, push_sample};

/// Force of the polyline `line` at `time`, which must not lie before the
/// start of its last piece.
fn force_at(line: &[(f64, f64)], time: f64) -> f64 {
    match line {
        [] => 0.0,
        [.., (t0, f0), (t1, f1)] if time < *t1 => {
            f0 + (f1 - f0) * ((time - t0) / (t1 - t0)).clamp(0.0, 1.0)
        }
        [.., (_, last)] => *last,
    }
}

/// Extend the polyline by a ramp from the force at `time` to `target`.
fn move_to(line: &mut Vec<(f64, f64)>, ramp: f64, time: f64, target: f64) {
    // An event at or before the start of the last ramp replaces that ramp.
    let time = match line.len() {
        0 => time.max(0.0),
        1 => time.max(line[0].0),
        n => time.max(line[n - 2].0),
    };
    let current = force_at(line, time);
    if line.last().is_some_and(|&(last, _)| time < last) {
        // Cut the ramp that is under way.
        line.pop();
    } else if current == target {
        return;
    }
    if line.last().is_none_or(|&(last, _)| time > last) {
        line.push((time, current));
    }
    line.push((time + ramp, target));
}

/// The force windows of one pedal.
///
/// Every controller event moves the foot force to the value the pedal's
/// curve gives for it, over `ramp_s`; an event that arrives during a ramp
/// redirects it from where the force is at that moment. `lead_in` is added
/// to the event times. A pedal that is still down at the end is held until
/// `end` (performance time) and then let go.
pub fn pedal_windows(
    pedal: Pedal,
    events: &[PedalEvent],
    config: &PedalTouchConfig,
    lead_in: f64,
    end: f64,
) -> Vec<PressWindow> {
    let curve = match pedal {
        Pedal::Sustain => &config.sustain_force_n,
        Pedal::Sostenuto => &config.sostenuto_force_n,
        Pedal::UnaCorda => &config.una_corda_force_n,
    };
    let ramp = config.ramp_s.max(MIN_RAMP);

    // The force as one polyline, starting from zero.
    let mut line: Vec<(f64, f64)> = Vec::new();
    for event in events.iter().filter(|event| event.pedal == pedal) {
        if !event.time.is_finite() {
            continue;
        }
        let target = curve.eval(event.value.min(127) as f64).max(0.0);
        move_to(&mut line, ramp, event.time + lead_in, target);
    }
    if line.last().is_some_and(|&(_, force)| force > 0.0) {
        move_to(&mut line, ramp, end, 0.0);
    }

    // Cut the line into windows wherever the foot is off the pedal.
    let mut windows = Vec::new();
    let mut samples: Vec<ForceSample> = Vec::new();
    let mut flush = |samples: &mut Vec<ForceSample>| {
        if samples.len() >= 2 && samples.iter().any(|sample| sample.force > 0.0) {
            windows.push(PressWindow {
                channel: Channel::Pedal(pedal),
                samples: std::mem::take(samples),
            });
        }
        samples.clear();
    };
    for pair in line.windows(2) {
        let ((t0, f0), (t1, f1)) = (pair[0], pair[1]);
        if f0 as f32 == 0.0 && f1 as f32 == 0.0 {
            flush(&mut samples);
            continue;
        }
        push_sample(&mut samples, t0, f0);
        push_sample(&mut samples, t1, f1);
    }
    flush(&mut samples);
    windows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::Performance;

    fn event(pedal: Pedal, time: f64, value: u8) -> PedalEvent {
        PedalEvent { pedal, time, value }
    }

    #[test]
    fn steps_become_ramps() {
        let config = PedalTouchConfig::default();
        let full = config.sustain_force_n.eval(127.0);
        let events = [
            event(Pedal::Sustain, 1.0, 127),
            event(Pedal::UnaCorda, 1.5, 127),
            event(Pedal::Sustain, 2.0, 0),
            event(Pedal::Sustain, 3.0, 64),
            event(Pedal::Sustain, 4.0, 0),
        ];
        let windows = pedal_windows(Pedal::Sustain, &events, &config, 0.5, 10.0);
        assert_eq!(windows.len(), 2);
        let performance = Performance::new(windows).unwrap();
        let force = |t: f64| performance.force_at(Channel::Pedal(Pedal::Sustain), t);
        assert_eq!(force(1.4), 0.0);
        assert!((force(1.5 + 0.5 * config.ramp_s) - 0.5 * full).abs() < 1e-4);
        assert!((force(2.0) - full).abs() < 1e-4);
        assert!((force(2.5 + 0.5 * config.ramp_s) - 0.5 * full).abs() < 1e-4);
        assert_eq!(force(3.0), 0.0);
        let half = config.sustain_force_n.eval(64.0);
        assert!((force(4.0) - half).abs() < 1e-4);
        assert_eq!(force(4.5 + config.ramp_s), 0.0);
    }

    #[test]
    fn an_event_during_a_ramp_redirects_it() {
        let config = PedalTouchConfig::default();
        let full = config.sustain_force_n.eval(127.0);
        let ramp = config.ramp_s;
        // Down, and up again halfway through the ramp.
        let events = [
            event(Pedal::Sustain, 1.0, 127),
            event(Pedal::Sustain, 1.0 + 0.5 * ramp, 0),
        ];
        let windows = pedal_windows(Pedal::Sustain, &events, &config, 0.0, 10.0);
        assert_eq!(windows.len(), 1);
        let window = &windows[0];
        window.validate().unwrap();
        assert!((window.force_at(1.0 + 0.5 * ramp) - 0.5 * full).abs() < 1e-4);
        assert!((window.end() - (1.0 + 1.5 * ramp)).abs() < 1e-12);
        assert_eq!(window.samples.last().unwrap().force, 0.0);
        let peak = window.samples.iter().map(|s| s.force).fold(0.0, f32::max);
        assert!((peak as f64 - 0.5 * full).abs() < 1e-4);
    }

    #[test]
    fn a_pedal_left_down_is_held_to_the_end() {
        let config = PedalTouchConfig::default();
        let events = [event(Pedal::Sostenuto, 2.0, 127)];
        let windows = pedal_windows(Pedal::Sostenuto, &events, &config, 0.5, 30.0);
        assert_eq!(windows.len(), 1);
        let window = &windows[0];
        window.validate().unwrap();
        assert!(window.force_at(29.9) > 40.0);
        assert!((window.end() - (30.0 + config.ramp_s)).abs() < 1e-12);
        // Repeated values and other pedals add nothing.
        let events = [
            event(Pedal::Sostenuto, 2.0, 0),
            event(Pedal::Sustain, 2.0, 127),
            event(Pedal::Sostenuto, 3.0, 0),
        ];
        assert!(pedal_windows(Pedal::Sostenuto, &events, &config, 0.5, 30.0).is_empty());
    }
}
