//! The piano action: from forces on keys and pedals to hammer strikes,
//! damper positions and keybed impacts.
//!
//! See DESIGN.md, "Action". The pieces:
//!
//! - [`key`]: one key and its hammer as two bodies, with let-off, repetition
//!   and the felts at both ends of the key travel.
//! - [`pedal`]: a pedal following the foot with a time constant.
//! - [`force`]: the piecewise-linear force of one channel.
//! - [`envelope`]: thinning control signals to sparse envelopes.
//!
//! Every body is integrated on the same time grid `t = n · time_step_s`, and
//! only while it moves or the force on it can move it, so the result does not
//! depend on how the force is cut into windows and a long piece costs little
//! more than its notes.

pub mod envelope;
pub mod force;
pub mod key;
pub mod pedal;

#[cfg(test)]
mod tests;

use crate::config::Config;
use crate::curve::Envelope;
use crate::error::Result;
use crate::input::{Channel, FIRST_KEY, ForceSample, KEY_COUNT, Pedal, Performance, key_index};
use crate::stage::{ActionOutput, HammerStrike, KeybedImpact};

pub use envelope::SparseEncoder;
pub use force::ForceTrack;
pub use key::{
    GRAVITY, KeyParams, KeyRun, KeyState, Landing, LetOff, Motion, StepEvents, drive_key, run_key,
};

/// Simulate the keys and pedals under the given forces.
pub fn simulate(performance: &Performance, config: &Config) -> Result<ActionOutput> {
    performance.validate()?;
    let action = &config.piano.action;
    let pedals = &config.piano.pedals;
    action.validate()?;
    pedals.validate()?;
    let dt = action.time_step_s;
    let tolerance = action.envelope_tolerance;

    // The windows of every channel, in time order.
    let mut key_runs: Vec<Vec<&[ForceSample]>> = vec![Vec::new(); KEY_COUNT];
    let mut pedal_runs: [Vec<&[ForceSample]>; 3] = Default::default();
    for window in &performance.windows {
        match window.channel {
            Channel::Key(key) => {
                let index = key_index(key).expect("validated above");
                key_runs[index].push(&window.samples);
            }
            Channel::Pedal(Pedal::Sustain) => pedal_runs[0].push(&window.samples),
            Channel::Pedal(Pedal::Sostenuto) => pedal_runs[1].push(&window.samples),
            Channel::Pedal(Pedal::UnaCorda) => pedal_runs[2].push(&window.samples),
        }
    }
    let [sustain_runs, sostenuto_runs, una_corda_runs] = pedal_runs;
    let mut end_time = 0.0f64;

    // Sustain pedal: lifts every damper once it is past its free play.
    let lift_span = pedals.sustain_lift_end - pedals.sustain_lift_start;
    let mut encoder = SparseEncoder::new(tolerance);
    let mut track = ForceTrack::new(sustain_runs);
    end_time = end_time.max(pedal::drive_pedal(
        &pedals.sustain,
        &mut track,
        dt,
        |time, _, position| {
            let lift = ((position - pedals.sustain_lift_start) / lift_span).clamp(0.0, 1.0);
            encoder.push(time, lift);
        },
    ));
    let sustain_lift = envelope::simplify(&encoder.finish());

    // Sostenuto pedal: the intervals during which it is past its threshold.
    let threshold = pedals.sostenuto_threshold;
    let mut engaged: Vec<(f64, Option<f64>)> = Vec::new();
    let mut track = ForceTrack::new(sostenuto_runs);
    end_time = end_time.max(pedal::drive_pedal(
        &pedals.sostenuto,
        &mut track,
        dt,
        |time, before, after| {
            let crossing = || time - dt * (after - threshold) / (after - before);
            if before < threshold && after >= threshold {
                engaged.push((crossing(), None));
            } else if before >= threshold
                && after < threshold
                && let Some(interval) = engaged.last_mut()
            {
                interval.1 = Some(crossing());
            }
        },
    ));

    // Una corda pedal: the hammer shift equals the pedal position.
    let mut encoder = SparseEncoder::new(tolerance);
    let mut track = ForceTrack::new(una_corda_runs);
    end_time = end_time.max(pedal::drive_pedal(
        &pedals.una_corda,
        &mut track,
        dt,
        |time, _, position| encoder.push(time, position),
    ));
    let una_corda = envelope::simplify(&encoder.finish());

    // Keys.
    let mut strikes: Vec<HammerStrike> = Vec::new();
    let mut impacts: Vec<KeybedImpact> = Vec::new();
    let mut damper_lift: Vec<Envelope> = Vec::with_capacity(KEY_COUNT);
    for (index, runs) in key_runs.into_iter().enumerate() {
        let key = FIRST_KEY + index as u8;
        let mut key_lift = Envelope::default();
        if !runs.is_empty() {
            let params = KeyParams::new(config, key);
            let mut state = KeyState::rest();
            let mut track = ForceTrack::new(runs);
            let start = track.start().map_or(0, |t| (t / dt).floor() as i64);
            let mut encoder = SparseEncoder::new(tolerance);
            encoder.push(start as f64 * dt, 0.0);
            let (stop, _) = drive_key(
                &params,
                &mut state,
                &mut track,
                start,
                None,
                |n, state, events| {
                    encoder.push(n as f64 * dt, params.damper_lift(state.x));
                    if let Some((time, velocity)) = events.let_off.and_then(|l| l.strike) {
                        strikes.push(HammerStrike {
                            key,
                            time,
                            velocity,
                        });
                    }
                    if let Some(landing) = events.landing {
                        let impulse = action.thump.transfer * landing.momentum;
                        if action.thump.enabled && impulse > 0.0 {
                            impacts.push(KeybedImpact {
                                key,
                                time: landing.time,
                                impulse,
                            });
                        }
                    }
                },
            );
            end_time = end_time.max(stop as f64 * dt);
            key_lift = envelope::simplify(&encoder.finish());
        }

        // The damper follows whichever lifts it further: its key or the
        // sustain pedal. The sostenuto rod catches the dampers that are up
        // at the moment it engages and holds them until it is let go.
        let mut lift = envelope::maximum(&key_lift, &sustain_lift);
        let caught: Vec<(f64, Option<f64>)> = engaged
            .iter()
            .copied()
            .filter(|&(from, _)| lift.value_at(from) > 0.5)
            .collect();
        if !caught.is_empty() {
            lift = envelope::maximum(&lift, &envelope::gate(&caught, dt));
        }
        end_time = end_time.max(lift.last_time());
        damper_lift.push(lift);
    }

    strikes.sort_by(|a, b| a.time.total_cmp(&b.time).then(a.key.cmp(&b.key)));
    impacts.sort_by(|a, b| a.time.total_cmp(&b.time).then(a.key.cmp(&b.key)));
    if let Some(last) = strikes.last() {
        end_time = end_time.max(last.time);
    }
    end_time = end_time.max(una_corda.last_time());

    Ok(ActionOutput {
        strikes,
        impacts,
        damper_lift,
        una_corda,
        end_time,
    })
}
