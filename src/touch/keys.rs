//! The notes of one key as force windows.
//!
//! Each note gets an attack, a settle to the hold force and a release. The
//! attack of a note whose key is at rest comes from a calibration that is
//! cached per key and velocity. When a note follows so closely on the same
//! key that the key has not come back to rest, the earlier note is let go
//! early enough for the key to pass the repetition point, and the new attack
//! is solved for the state the key is actually in.
//!
//! Where the release begins depends on what the note-off marks. When it
//! marks the damper reaching the strings, the release begins early by the
//! time the key takes to rise that far, which is measured on the action
//! model and cached per key and hold force.

use std::collections::HashMap;

use crate::action::{ForceTrack, KeyParams, KeyState, drive_key};
use crate::config::{AttackShape, Config, OnsetReference, ReleaseReference, TouchConfig};
use crate::input::{Channel, ForceSample, PressWindow};

use super::attack::{Attack, MIN_RAMP, find_root, push_sample, solve_amplitude, try_attack};

/// A strike this much later than asked for is taken as on time, seconds.
const LATE_TOLERANCE: f64 = 1.0e-4;
/// Extra time given to the key when an earlier note is cut short, seconds.
const SQUEEZE_MARGIN: f64 = 2.0e-4;
/// How often the release of the earlier note is moved to make room.
const SQUEEZE_ATTEMPTS: usize = 4;

/// The attack that plays a note on a resting key, and what it does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calibration {
    /// The attack force.
    pub attack: Attack,
    /// Time from the start of the attack to the hammer strike, seconds, or
    /// `None` when the hammer does not reach the string.
    pub strike_delay: Option<f64>,
    /// Hammer speed at the string, m/s (zero without a strike).
    pub speed: f64,
    /// Time from the start of the attack until the key is on the keybed and
    /// the attack is over, seconds.
    pub duration: f64,
}

/// Finds and remembers the attack for each key and velocity.
pub struct Calibrator<'a> {
    config: &'a Config,
    template: Attack,
    cache: HashMap<(u8, u8), Calibration>,
    /// Release lead per key and hold force (the bits of its `f32` value).
    leads: HashMap<(u8, u32), f64>,
}

impl<'a> Calibrator<'a> {
    pub fn new(config: &'a Config) -> Self {
        Calibrator {
            config,
            template: Attack::new(&config.touch, 0.0),
            cache: HashMap::new(),
            leads: HashMap::new(),
        }
    }

    fn touch(&self) -> &'a TouchConfig {
        &self.config.touch
    }

    /// Hammer speed at the string asked for by a MIDI velocity, m/s.
    pub fn target_speed(&self, velocity: u8) -> f64 {
        self.touch().hammer_velocity.eval(velocity as f64).max(0.0)
    }

    /// The attack for `velocity` on `key` starting from rest.
    pub fn calibrate(&mut self, key: u8, velocity: u8) -> Calibration {
        if let Some(&known) = self.cache.get(&(key, velocity)) {
            return known;
        }
        let p = KeyParams::new(self.config, key);
        let rest = KeyState::rest();
        let amplitude = if self.touch().calibrate {
            let wanted = p.let_off_speed_for(self.target_speed(velocity));
            solve_amplitude(&p, rest, 0, 0.0, &self.template, wanted)
        } else {
            let peak = self.touch().peak_force_n.eval(velocity as f64).max(0.0);
            match self.template.shape {
                AttackShape::Constant | AttackShape::HalfSine => peak,
                AttackShape::Ramp => self.ramp_slope_for_peak(&p, peak),
            }
        };
        let attack = self.template.with_amplitude(amplitude);
        let trial = try_attack(&p, rest, 0, 0.0, &attack, false);
        let strike = trial.let_off.and_then(|let_off| let_off.strike);
        let calibration = Calibration {
            attack,
            strike_delay: strike.map(|(time, _)| time),
            speed: strike.map_or(0.0, |(_, speed)| speed),
            duration: trial.end.max(MIN_RAMP),
        };
        self.cache.insert((key, velocity), calibration);
        calibration
    }

    /// Slope of a ramp that has grown to `peak` at the moment the key lands.
    fn ramp_slope_for_peak(&self, p: &KeyParams, peak: f64) -> f64 {
        if peak <= 0.0 {
            return 0.0;
        }
        // The steeper the ramp, the higher the force at landing.
        let excess = |slope: f64| {
            let attack = self.template.with_amplitude(slope);
            slope * try_attack(p, KeyState::rest(), 0, 0.0, &attack, false).end - peak
        };
        let mut lo = (0.0, -peak);
        let mut slope = peak / 0.05;
        let mut hi = loop {
            let value = excess(slope);
            if value >= 0.0 || slope > 1.0e7 {
                break (slope, value);
            }
            lo = (slope, value);
            slope *= 2.0;
        };
        while lo.0 == 0.0 && hi.0 > 1.0e-6 {
            let slope = 0.5 * hi.0;
            let value = excess(slope);
            if value < 0.0 {
                lo = (slope, value);
            } else {
                hi = (slope, value);
            }
        }
        find_root(excess, lo, hi, 1.0e-9 * hi.0, 1.0e-6 * peak)
    }

    /// Time from the start of an unhurried release until the damper of
    /// `key` is back on the strings, seconds, for a key that is held on the
    /// keybed with the force `hold`.
    ///
    /// Measured on the action model: the key is pressed down firmly, held
    /// with `hold` and let go over `release_s`; the clock runs from the
    /// start of that release until the key has risen to where its damper
    /// lift is zero.
    pub fn release_lead(&mut self, key: u8, hold: f64) -> f64 {
        let id = (key, (hold as f32).to_bits());
        if let Some(&known) = self.leads.get(&id) {
            return known;
        }
        let touch = self.touch();
        let p = KeyParams::new(self.config, key);
        let press = (20.0 * p.down_weight).max(hold);
        let landed = 0.5;
        let release_start = landed + touch.settle_s.max(MIN_RAMP) + 0.05;
        let mut samples = Vec::new();
        for (time, force) in [
            (0.0, 0.0),
            (0.005, press),
            (landed, press),
            (landed + touch.settle_s.max(MIN_RAMP), hold),
            (release_start, hold),
            (release_start + touch.release_s.max(MIN_RAMP), 0.0),
        ] {
            push_sample(&mut samples, time, force);
        }
        let mut state = KeyState::rest();
        let mut track = ForceTrack::single(&samples);
        let mut down: Option<f64> = None;
        drive_key(&p, &mut state, &mut track, 0, None, |n, state, _| {
            let time = n as f64 * p.dt;
            if down.is_none() && time >= release_start && p.damper_lift(state.x) == 0.0 {
                down = Some(time);
            }
        });
        let lead = down.map_or(0.0, |down| (down - release_start).max(0.0));
        self.leads.insert(id, lead);
        lead
    }

    /// The attack for `velocity` on a key that is in `state` at `step`, to
    /// begin at time `start`.
    fn attack_for(
        &mut self,
        p: &KeyParams,
        state: KeyState,
        step: i64,
        start: f64,
        velocity: u8,
    ) -> Attack {
        let resting = self.calibrate(p.key, velocity).attack;
        if state.is_at_rest() || !self.touch().calibrate {
            return resting;
        }
        let wanted = p.let_off_speed_for(self.target_speed(velocity));
        let amplitude = solve_amplitude(p, state, step, start, &self.template, wanted);
        self.template.with_amplitude(amplitude)
    }
}

/// A note of one key in performance time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyNote {
    pub velocity: u8,
    /// Note-on time, seconds.
    pub on: f64,
    /// Note-off time, seconds.
    pub off: f64,
}

/// A note whose attack is settled and whose release is still open, because
/// it depends on what follows.
#[derive(Clone, Copy, Debug)]
struct OpenNote {
    /// Start of the attack.
    start: f64,
    attack: Attack,
    /// End of the attack: the key is down.
    down: f64,
    /// Force with which the key is held down.
    hold: f64,
    /// Time at which the force is back at zero when nothing hurries it.
    unhurried_end: f64,
}

/// The key at the start of a step, with every earlier window applied.
#[derive(Clone, Copy, Debug)]
struct Tracker {
    state: KeyState,
    step: i64,
}

/// Where the next attack goes once the earlier note has been closed.
struct Placement {
    start: f64,
    attack: Attack,
    tracker: Tracker,
    /// The moment the note is heard to begin as the onset reference counts
    /// it: the hammer strike, or the start of the force.
    reached: f64,
}

/// Turns the notes of one key into windows.
pub struct KeyWriter<'c, 'a> {
    calibrator: &'c mut Calibrator<'a>,
    p: KeyParams,
}

impl<'c, 'a> KeyWriter<'c, 'a> {
    pub fn new(calibrator: &'c mut Calibrator<'a>, key: u8) -> Self {
        let p = KeyParams::new(calibrator.config, key);
        KeyWriter { calibrator, p }
    }

    fn touch(&self) -> &'a TouchConfig {
        self.calibrator.touch()
    }

    /// Earliest time at which the force of a note can be back at zero: the
    /// fastest release, begun when the key has landed.
    fn earliest_end(&self, note: &OpenNote) -> f64 {
        let touch = self.touch();
        note.down
            + touch
                .fast_release_s
                .clamp(MIN_RAMP, touch.release_s.max(MIN_RAMP))
    }

    /// The samples of a note whose force is back at zero at `end`.
    ///
    /// Without hurry the force settles from the attack to the hold force,
    /// stays there and is released over `release_s`. An earlier end first
    /// eats into the hold, then starts the release during the settle, and at
    /// last shortens the release itself.
    fn samples(&self, note: &OpenNote, end: f64) -> Vec<ForceSample> {
        let touch = self.touch();
        let settle = touch.settle_s.max(MIN_RAMP);
        let release = touch.release_s.max(MIN_RAMP);
        let fastest = touch.fast_release_s.clamp(MIN_RAMP, release);

        let mut samples = Vec::new();
        note.attack
            .write(note.start, note.down - note.start, &mut samples);
        let down_force = samples.last().map_or(0.0, |sample| sample.force as f64);

        let end = end.clamp(self.earliest_end(note), note.unhurried_end);
        let ramp = (end - note.down).clamp(fastest, release);
        let release_start = end - ramp;
        if release_start >= note.down + settle {
            push_sample(&mut samples, note.down + settle, note.hold);
            push_sample(&mut samples, release_start, note.hold);
        } else if release_start > note.down {
            let part = (release_start - note.down) / settle;
            push_sample(
                &mut samples,
                release_start,
                down_force + (note.hold - down_force) * part,
            );
        }
        push_sample(&mut samples, end, 0.0);
        samples
    }

    /// Time at which the damper is back on the strings when the force of
    /// `note` is back at zero at `end`. `landed` is the key at the end of
    /// the attack.
    fn damper_down(&self, note: &OpenNote, landed: Tracker, end: f64) -> f64 {
        let p = &self.p;
        let samples = self.samples(note, end);
        let mut track = ForceTrack::single(&samples);
        let mut state = landed.state;
        let mut step = landed.step;
        // The key is back up well within a second of the end of the force.
        let limit = ((end + 1.0) / p.dt).ceil() as i64;
        while step < limit {
            let force = track.force_at((step as f64 + 0.5) * p.dt);
            state.step(p, step, force);
            step += 1;
            if p.damper_lift(state.x) == 0.0 {
                break;
            }
        }
        step as f64 * p.dt
    }

    /// Settle the attack of a note that begins at `start` on a key in the
    /// state `tracker`, and work out when its force ends if nothing follows.
    fn open(&mut self, tracker: Tracker, start: f64, attack: Attack, off: f64) -> OpenNote {
        let touch = self.touch();
        let settle = touch.settle_s.max(MIN_RAMP);
        let release = touch.release_s.max(MIN_RAMP);
        let trial = try_attack(&self.p, tracker.state, tracker.step, start, &attack, false);
        let down = trial.end.max(start + MIN_RAMP);

        // A key that was played softly is held softly: the hold force never
        // exceeds the peak of the attack. (Any force above the up-weight
        // keeps a key down.)
        let mut samples = Vec::new();
        attack.write(start, down - start, &mut samples);
        let peak = samples
            .iter()
            .fold(0.0f32, |peak, sample| peak.max(sample.force));
        let hold = touch.hold_force_n.min(peak as f64);

        // The release that begins at the note-off, or as soon after the
        // attack as the force has settled.
        let at_note_off = off.max(down + settle) + release;
        let mut note = OpenNote {
            start,
            attack,
            down,
            hold,
            unhurried_end: at_note_off,
        };
        if touch.release_reference == ReleaseReference::DamperDown {
            // The damper is to land at the note-off, so the release begins
            // early by the time the key takes to rise that far.
            let release_start = off - self.calibrator.release_lead(self.p.key, hold);
            note.unhurried_end = if release_start >= down + settle {
                release_start + release
            } else {
                // A short note: the release cuts into the settle or begins
                // right at the landing. Find by trial the end of the force
                // that brings the damper down at the note-off; the earliest
                // possible end has to do when even that is too late.
                let landed = Tracker {
                    state: trial.state,
                    step: trial.step,
                };
                let (soonest, latest) = (self.earliest_end(&note), down + settle + release);
                let error = |end: f64| self.damper_down(&note, landed, end) - off;
                let (too_soon, too_late) = (error(soonest), error(latest));
                if too_soon >= 0.0 {
                    soonest
                } else if too_late <= 0.0 {
                    latest
                } else {
                    find_root(
                        error,
                        (soonest, too_soon),
                        (latest, too_late),
                        1.0e-5,
                        5.0e-5,
                    )
                }
            };
        }
        note
    }

    /// Find where the attack of `note` goes when the key has just played the
    /// window `earlier` (starting from `tracker`).
    fn place(&mut self, tracker: Tracker, earlier: &[ForceSample], note: &KeyNote) -> Placement {
        let p = self.p;
        let dt = p.dt;
        let resting = self.calibrator.calibrate(p.key, note.velocity);
        let by_strike = self.touch().onset_reference == OnsetReference::HammerStrike
            && resting.strike_delay.is_some();
        let strike_delay = resting.strike_delay.unwrap_or(0.0);
        let wanted = if by_strike {
            note.on - strike_delay
        } else {
            note.on
        };

        // Play the earlier window to its end. The new attack may begin with
        // the first step that lies entirely after it.
        let window_end = earlier.last().map_or(0.0, |sample| sample.t);
        let free = ((window_end / dt).ceil() as i64).max(tracker.step);
        let mut state = tracker.state;
        let mut track = ForceTrack::single(earlier);
        drive_key(
            &p,
            &mut state,
            &mut track,
            tracker.step,
            Some(free),
            |_, _, _| {},
        );
        // Without force the key rises. It must pass the repetition point
        // and pick up the hammer before it can throw it again.
        let mut step = free;
        while !state.engaged && step < free + 1_000_000 {
            state.step(&p, step, 0.0);
            step += 1;
        }
        let lowest = Tracker { state, step };
        let earliest = step as f64 * dt;

        // The usual case: the key is back at rest when the attack is due.
        let start = wanted.max(earliest);
        let due = (start / dt).floor() as i64;
        while !state.is_at_rest() && step < due {
            state.step(&p, step, 0.0);
            step += 1;
        }
        if state.is_at_rest() {
            return Placement {
                start,
                attack: resting.attack,
                tracker: Tracker { state, step: due },
                reached: if by_strike {
                    start + strike_delay
                } else {
                    start
                },
            };
        }

        // The key is still on its way up. Follow it to rest, step by step.
        let mut rising = vec![lowest.state];
        let mut state = lowest.state;
        let mut step = lowest.step;
        while !state.is_at_rest() && rising.len() < 1_000_000 {
            state.step(&p, step, 0.0);
            step += 1;
            rising.push(state);
        }
        let at = |time: f64| {
            let step = ((time / dt).floor() as i64).max(lowest.step);
            let index = ((step - lowest.step) as usize).min(rising.len() - 1);
            Tracker {
                state: rising[index],
                step,
            }
        };
        // The attack that plays the note when begun at `time`, and when its
        // hammer strikes.
        let mut attack_at = |time: f64| {
            let from = at(time);
            let attack = self
                .calibrator
                .attack_for(&p, from.state, from.step, time, note.velocity);
            let strike = try_attack(&p, from.state, from.step, time, &attack, true)
                .let_off
                .and_then(|let_off| let_off.strike)
                .map(|(time, _)| time);
            (attack, strike)
        };

        if !by_strike {
            let (attack, _) = attack_at(start);
            return Placement {
                start,
                attack,
                tracker: at(start),
                reached: start,
            };
        }
        // A shorter stroke takes less time, so the attack that strikes on
        // time begins between the earliest possible moment and the moment
        // the key is back at rest.
        let (attack, strike) = attack_at(earliest);
        let Some(strike) = strike else {
            return Placement {
                start: earliest,
                attack,
                tracker: lowest,
                reached: f64::INFINITY,
            };
        };
        if strike >= note.on - LATE_TOLERANCE {
            return Placement {
                start: earliest,
                attack,
                tracker: lowest,
                reached: strike,
            };
        }
        let rest_time = (lowest.step + rising.len() as i64 - 1) as f64 * dt;
        let mut lateness = |time: f64| attack_at(time).1.map_or(1.0, |strike| strike - note.on);
        let at_rest = lateness(rest_time);
        let start = if at_rest <= 0.0 {
            rest_time
        } else {
            find_root(
                &mut lateness,
                (earliest, strike - note.on),
                (rest_time, at_rest),
                1.0e-6,
                0.2 * LATE_TOLERANCE,
            )
        };
        let (attack, strike) = attack_at(start);
        Placement {
            start,
            attack,
            tracker: at(start),
            reached: strike.unwrap_or(f64::INFINITY),
        }
    }

    /// Close the note `earlier` so that `note` can follow it, shortening it
    /// as far as needed for `note` to begin on time. Returns the samples of
    /// the closed note and the place of the new attack.
    fn close(
        &mut self,
        tracker: Tracker,
        earlier: &OpenNote,
        note: &KeyNote,
    ) -> (Vec<ForceSample>, Placement) {
        let earliest_end = self.earliest_end(earlier);
        let mut end = earlier.unhurried_end;
        let mut attempt = 1;
        loop {
            let samples = self.samples(earlier, end);
            let placement = self.place(tracker, &samples, note);
            let late = placement.reached - note.on;
            if late <= LATE_TOLERANCE || end <= earliest_end || attempt == SQUEEZE_ATTEMPTS {
                return (samples, placement);
            }
            // Letting go earlier by the lateness moves everything after it
            // earlier by as much.
            end = if late.is_finite() {
                (end - late - SQUEEZE_MARGIN).max(earliest_end)
            } else {
                earliest_end
            };
            attempt += 1;
        }
    }

    /// Write the windows for the notes of this key, which must be sorted by
    /// time and must not overlap.
    ///
    /// Every note keeps its hammer speed. A note that follows too closely
    /// for the key to repeat in time begins as early as the key allows, late
    /// by the difference; if that is not before the next note of the key is
    /// due, the note is left out.
    pub fn write(&mut self, notes: &[KeyNote], out: &mut Vec<PressWindow>) {
        let p = self.p;
        let channel = Channel::Key(p.key);
        let mut tracker = Tracker {
            state: KeyState::rest(),
            step: 0,
        };
        let mut open: Option<OpenNote> = None;
        for (index, note) in notes.iter().enumerate() {
            let (start, attack) = match open.take() {
                None => {
                    let resting = self.calibrator.calibrate(p.key, note.velocity);
                    let by_strike = self.touch().onset_reference == OnsetReference::HammerStrike;
                    let lead = if by_strike {
                        resting.strike_delay.unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    let start = (note.on - lead).max(0.0);
                    tracker.step = (start / p.dt).floor() as i64;
                    (start, resting.attack)
                }
                Some(earlier) => {
                    let (samples, placement) = self.close(tracker, &earlier, note);
                    let next_on = notes.get(index + 1).map(|next| next.on);
                    if next_on.is_some_and(|next_on| placement.reached >= next_on) {
                        // The key cannot repeat this fast: the note would
                        // begin when the one after it is already due. It is
                        // left out, so that lateness cannot pile up over a
                        // run of such notes.
                        open = Some(earlier);
                        continue;
                    }
                    out.push(PressWindow { channel, samples });
                    tracker = placement.tracker;
                    (placement.start, placement.attack)
                }
            };
            open = Some(self.open(tracker, start, attack, note.off));
        }
        if let Some(last) = open {
            let samples = self.samples(&last, last.unhurried_end);
            out.push(PressWindow { channel, samples });
        }
    }
}
