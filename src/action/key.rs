//! One key and its hammer as two bodies (DESIGN.md, "Action").
//!
//! The key front moves between the rest position `x = 0` and the keybed at
//! `x = dip`. While the hammer is carried by the key ("engaged") it adds its
//! mass times the lever ratio squared to the key's inertia. At the let-off
//! point the hammer is thrown and flies the remaining gap to the string on
//! its own, slowed by gravity; the key cannot throw it again before it has
//! risen above the repetition point, where it picks the hammer up again.
//!
//! Both ends of the travel are felts: one-sided springs with dampers. The
//! keybed felt is simulated as such. The felt under the resting key only
//! brakes: once it has stopped the rising key, the key is put at `x = 0`
//! and stays there until the finger force exceeds the down-weight.
//!
//! Energy only leaves this model: through friction, in the felts, and when
//! the rising key picks up the hammer. The hammer's kinetic energy at
//! let-off is the finger's work minus those losses and minus the share that
//! stays in the key.

use crate::config::Config;
use crate::input::ForceSample;

use super::force::ForceTrack;

/// Standard gravity, m/s². It slows the hammer of a grand piano on its free
/// flight up to the string.
pub const GRAVITY: f64 = 9.806_65;

/// Speed below which a key creeping into a felt counts as stopped, m/s.
const CREEP_SPEED: f64 = 1.0e-6;
/// A key this close to the rest position (or beyond it, in the felt) that
/// rises more slowly than [`REST_SPEED`] has arrived there, m.
const REST_POSITION: f64 = 2.0e-5;
/// See [`REST_POSITION`], m/s.
const REST_SPEED: f64 = 1.0e-3;

/// The constants of one key's mechanism, derived from the configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyParams {
    /// MIDI key number.
    pub key: u8,
    /// Integration step, s.
    pub dt: f64,
    /// Key travel from rest to the keybed, m.
    pub dip: f64,
    /// Key position at which the hammer is released, m.
    pub let_off_x: f64,
    /// Key position above which (smaller x) a released hammer is picked up
    /// again, m.
    pub reset_x: f64,
    /// Key position above which a key that has landed can land again, m.
    pub rearm_x: f64,
    /// Hammer travel per key travel while engaged.
    pub lever_ratio: f64,
    /// Distance the hammer flies freely from let-off to the string, m.
    pub let_off_gap: f64,
    /// Hammer mass, kg.
    pub hammer_mass: f64,
    /// Inertia at the key front without the hammer, kg.
    pub key_mass: f64,
    /// Inertia at the key front with the hammer engaged, kg.
    pub engaged_mass: f64,
    /// Force that just moves a resting key, N.
    pub down_weight: f64,
    /// Restoring force towards the rest position, N.
    pub balance_force: f64,
    /// Sliding friction, N.
    pub friction_force: f64,
    /// Stiffness of the felts at both ends of the travel, N/m.
    pub stop_stiffness: f64,
    /// Damping of the felts at both ends of the travel, N·s/m.
    pub stop_damping: f64,
    /// Key position at which the damper starts to lift, m.
    pub lift_start_x: f64,
    /// Key position at which the damper is clear of the strings, m.
    pub lift_end_x: f64,
}

impl KeyParams {
    /// The mechanism of `key` as configured in `[piano.action]`, with the
    /// hammer mass from `[piano.hammers]`.
    pub fn new(config: &Config, key: u8) -> Self {
        let action = &config.piano.action;
        let dip = action.key_dip_m;
        let let_off_x = action.let_off_key_fraction * dip;
        let lever_ratio = (action.blow_distance_m - action.let_off_distance_m) / let_off_x;
        let hammer_mass = config.piano.hammers.mass_kg.eval_key(key);
        KeyParams {
            key,
            dt: action.time_step_s,
            dip,
            let_off_x,
            reset_x: action.repetition_reset * dip,
            rearm_x: let_off_x.min(0.95 * dip),
            lever_ratio,
            let_off_gap: action.let_off_distance_m,
            hammer_mass,
            key_mass: action.key_inertia_kg,
            engaged_mass: action.key_inertia_kg + lever_ratio * lever_ratio * hammer_mass,
            down_weight: action.down_weight_n,
            balance_force: 0.5 * (action.down_weight_n + action.up_weight_n),
            friction_force: 0.5 * (action.down_weight_n - action.up_weight_n),
            stop_stiffness: action.keybed_stiffness_n_per_m,
            stop_damping: action.keybed_damping_n_s_per_m,
            lift_start_x: action.damper_lift_start * dip,
            lift_end_x: action.damper_lift_end * dip,
        }
    }

    /// Damper lift (0 on the strings, 1 clear of them) for key position `x`.
    pub fn damper_lift(&self, x: f64) -> f64 {
        ((x - self.lift_start_x) / (self.lift_end_x - self.lift_start_x)).clamp(0.0, 1.0)
    }

    /// Hammer speed at let-off that arrives at the string with `speed`, m/s.
    pub fn let_off_speed_for(&self, speed: f64) -> f64 {
        (speed * speed + 2.0 * GRAVITY * self.let_off_gap).sqrt()
    }

    /// Spring force of the felt at position `x` (positive pushes towards
    /// rest), and whether the key touches a felt there.
    fn felt(&self, x: f64) -> (f64, bool) {
        if x > self.dip {
            (self.stop_stiffness * (x - self.dip), true)
        } else if x < 0.0 {
            (self.stop_stiffness * x, true)
        } else {
            (0.0, false)
        }
    }

    /// Extra force a key lying in a felt withstands before it creeps on, N.
    fn creep_force(&self) -> f64 {
        2.0 * self.stop_damping * CREEP_SPEED
    }

    /// Range of finger forces under which a key stopped at `x` stays there.
    fn stuck_band(&self, x: f64) -> (f64, f64) {
        let (spring, in_felt) = self.felt(x);
        let margin = self.friction_force + if in_felt { self.creep_force() } else { 0.0 };
        let centre = self.balance_force + spring;
        (centre - margin, centre + margin)
    }
}

/// Whether a key needs integrating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motion {
    /// At the rest position; moves once the force exceeds the down-weight.
    Rest,
    /// Held in place by friction somewhere along the travel or on the keybed.
    Stuck,
    /// In motion.
    Moving,
}

/// The state of one key at a step boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyState {
    /// Position of the key front, m: 0 at rest, `dip` on the keybed.
    pub x: f64,
    /// Velocity of the key front, m/s, positive downwards.
    pub v: f64,
    /// True while the key carries the hammer.
    pub engaged: bool,
    /// True from a landing on the keybed until the key has left it again.
    pub on_keybed: bool,
    /// Whether the key is moving.
    pub motion: Motion,
    /// Work done by the finger so far, J.
    pub finger_work: f64,
}

/// The hammer leaving the key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LetOff {
    /// Time of the release, s.
    pub time: f64,
    /// Hammer speed at the release, m/s.
    pub hammer_speed: f64,
    /// Time and speed at which the hammer reaches the string, or `None` when
    /// it is too slow to cover the gap against gravity and falls back.
    pub strike: Option<(f64, f64)>,
}

/// The key reaching the keybed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landing {
    /// Time of the landing, s.
    pub time: f64,
    /// Key speed at that moment, m/s.
    pub speed: f64,
    /// Momentum of the moving parts at that moment, N·s.
    pub momentum: f64,
}

/// What happened during one step.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct StepEvents {
    pub let_off: Option<LetOff>,
    pub landing: Option<Landing>,
}

/// Time after the start of a step, and speed, at which a body that starts at
/// `x0` with speed `v0 >= 0` and accelerates uniformly to `v1` over `dt`
/// reaches `target >= x0`.
fn crossing(x0: f64, v0: f64, v1: f64, dt: f64, target: f64) -> (f64, f64) {
    let acceleration = (v1 - v0) / dt;
    let distance = target - x0;
    let squared = v0 * v0 + 2.0 * acceleration * distance;
    if squared >= 0.0 {
        let speed = squared.sqrt();
        if v0 + speed > 0.0 {
            return ((2.0 * distance / (v0 + speed)).clamp(0.0, dt), speed);
        }
    }
    (dt, v1.max(0.0))
}

impl KeyState {
    /// A key at rest with its hammer in place.
    pub fn rest() -> Self {
        KeyState {
            x: 0.0,
            v: 0.0,
            engaged: true,
            on_keybed: false,
            motion: Motion::Rest,
            finger_work: 0.0,
        }
    }

    /// True for a key at the rest position.
    pub fn is_at_rest(&self) -> bool {
        self.motion == Motion::Rest
    }

    /// The range of finger forces under which this key does not move, or
    /// `None` while it is moving.
    pub fn idle_band(&self, p: &KeyParams) -> Option<(f64, f64)> {
        match self.motion {
            Motion::Rest => Some((f64::NEG_INFINITY, p.down_weight)),
            Motion::Stuck => Some(p.stuck_band(self.x)),
            Motion::Moving => None,
        }
    }

    /// Advance from `n·dt` to `(n + 1)·dt` under a finger force that is
    /// taken as constant over the step.
    ///
    /// The velocity update treats the felt at either end of the travel
    /// implicitly, so the step is stable for any felt stiffness and damping;
    /// the position follows with the mean of old and new velocity, which is
    /// exact for a constant force.
    pub fn step(&mut self, p: &KeyParams, n: i64, force: f64) -> StepEvents {
        let mut events = StepEvents::default();
        if let Some((lo, hi)) = self.idle_band(p) {
            if force >= lo && force <= hi {
                return events;
            }
            self.motion = Motion::Moving;
        }
        let dt = p.dt;
        let mass = if self.engaged {
            p.engaged_mass
        } else {
            p.key_mass
        };
        let (spring, in_felt) = p.felt(self.x);
        // Everything except friction and the part of the felt force that
        // depends on the new velocity.
        let drive = force - p.balance_force - spring;
        let friction = if self.v > 0.0 {
            -p.friction_force
        } else if self.v < 0.0 {
            p.friction_force
        } else {
            let margin = p.friction_force + if in_felt { p.creep_force() } else { 0.0 };
            if drive.abs() <= margin {
                self.motion = Motion::Stuck;
                return events;
            }
            -p.friction_force.min(drive.abs()) * drive.signum()
        };

        let mut v_new = self.v + dt * (drive + friction + spring) / mass;
        if in_felt {
            // m·(v' − v)/dt = drive + friction − k·dt·v' − c·v'
            let (k, c) = (p.stop_stiffness, p.stop_damping);
            let implicit =
                (mass * self.v + dt * (drive + friction)) / (mass + dt * c + dt * dt * k);
            // The felt can push but not pull: keep its force only when it
            // points back into the travel.
            let felt_force = spring + (k * dt + c) * implicit;
            let pushes_back = if self.x > p.dip {
                felt_force > 0.0
            } else {
                felt_force < 0.0
            };
            if pushes_back {
                v_new = implicit;
            }
        }
        // Friction stops a body, it does not turn it around within a step.
        // The next step decides from standstill which way it goes.
        if self.v * v_new < 0.0 {
            v_new = 0.0;
        }
        let x_new = self.x + 0.5 * dt * (self.v + v_new);
        let t0 = n as f64 * dt;

        if self.engaged && self.x < p.let_off_x && x_new >= p.let_off_x {
            let (tau, key_speed) = crossing(self.x, self.v, v_new, dt, p.let_off_x);
            let time = t0 + tau;
            let hammer_speed = p.lever_ratio * key_speed;
            // Free flight against gravity over the let-off gap.
            let squared = hammer_speed * hammer_speed - 2.0 * GRAVITY * p.let_off_gap;
            let strike = (squared > 0.0).then(|| {
                let speed = squared.sqrt();
                (time + (hammer_speed - speed) / GRAVITY, speed)
            });
            events.let_off = Some(LetOff {
                time,
                hammer_speed,
                strike,
            });
            self.engaged = false;
        }
        if !self.on_keybed && self.x < p.dip && x_new >= p.dip {
            let (tau, speed) = crossing(self.x, self.v, v_new, dt, p.dip);
            events.landing = Some(Landing {
                time: t0 + tau,
                speed,
                momentum: mass * speed,
            });
            self.on_keybed = true;
        } else if self.on_keybed && x_new < p.rearm_x {
            self.on_keybed = false;
        }

        self.finger_work += force * (x_new - self.x);
        self.x = x_new;
        self.v = v_new;

        if !self.engaged && self.x < p.reset_x {
            // The rising key picks the hammer up again: an inelastic
            // coupling that conserves momentum.
            self.engaged = true;
            self.v *= p.key_mass / p.engaged_mass;
        }

        let (spring, in_felt) = p.felt(self.x);
        if self.engaged && self.x <= REST_POSITION && self.v <= 0.0 && self.v >= -REST_SPEED {
            // A rising key that the rest felt has stopped stays where it
            // is put: whatever the felt has stored is lost in it. The key
            // rests there, or starts down again from standstill if the
            // finger is already pressing harder than the down-weight.
            self.x = 0.0;
            self.v = 0.0;
            if force <= p.down_weight {
                self.motion = Motion::Rest;
            }
        } else if in_felt
            && self.v.abs() < CREEP_SPEED
            && (force - p.balance_force - spring).abs() <= p.friction_force + p.creep_force()
        {
            // A key sinking into a felt approaches its equilibrium without
            // ever reaching it; call it stopped once it is slow enough.
            self.v = 0.0;
            self.motion = Motion::Stuck;
        }
        events
    }
}

/// Advance a key over a force track on the global time grid `t = n·dt`.
///
/// Starts with the step `from` and stops before the step `until` (when
/// given), or when the key has come to a stop and the force will never move
/// it again. Stretches during which the key cannot move are skipped. After
/// every step and every skip `observe` is called with the index of the next
/// step, the state at its start and the events of the step just taken.
///
/// Returns the index of the next step and whether the track is exhausted,
/// i.e. the key is idle for good.
pub fn drive_key(
    p: &KeyParams,
    state: &mut KeyState,
    track: &mut ForceTrack,
    from: i64,
    until: Option<i64>,
    mut observe: impl FnMut(i64, &KeyState, &StepEvents),
) -> (i64, bool) {
    let dt = p.dt;
    let mut n = from;
    loop {
        if until.is_some_and(|limit| n >= limit) {
            return (n, false);
        }
        if let Some((lo, hi)) = state.idle_band(p) {
            match track.next_exit(n as f64 * dt, lo, hi) {
                None => return (n, true),
                Some(wake) => {
                    let mut target = (wake / dt).floor() as i64;
                    if let Some(limit) = until {
                        target = target.min(limit);
                    }
                    if target > n {
                        n = target;
                        observe(n, state, &StepEvents::default());
                        continue;
                    }
                }
            }
        }
        let force = track.force_at((n as f64 + 0.5) * dt);
        let events = state.step(p, n, force);
        n += 1;
        observe(n, state, &events);
    }
}

/// What one key does under a force trace, start to finish.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct KeyRun {
    /// Every release of the hammer, in time order.
    pub let_offs: Vec<LetOff>,
    /// Every landing on the keybed, in time order.
    pub landings: Vec<Landing>,
    /// Time at which the key stopped for good, s.
    pub end_time: f64,
    /// State of the key at that time.
    pub final_state: Option<KeyState>,
}

impl KeyRun {
    /// `(time, hammer speed)` of every hammer that reached the string.
    pub fn strikes(&self) -> Vec<(f64, f64)> {
        self.let_offs.iter().filter_map(|l| l.strike).collect()
    }
}

/// Run one key from rest under a single force trace until it stops for good.
///
/// This is the single-key entry point for calibration and inspection: it
/// reports when the hammer is released, when and how fast it strikes, and
/// when the key reaches the keybed.
pub fn run_key(p: &KeyParams, samples: &[ForceSample]) -> KeyRun {
    let mut run = KeyRun::default();
    let mut state = KeyState::rest();
    let mut track = ForceTrack::single(samples);
    let start = track.start().map_or(0, |t| (t / p.dt).floor() as i64);
    let (n, _) = drive_key(p, &mut state, &mut track, start, None, |_, _, events| {
        run.let_offs.extend(events.let_off);
        run.landings.extend(events.landing);
    });
    run.end_time = n as f64 * p.dt;
    run.final_state = Some(state);
    run
}
