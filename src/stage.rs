//! The data passed between pipeline stages.
//!
//! These types are the contract between independently written modules:
//!
//! ```text
//! Performance ──action──► ActionOutput ──solver──► InstrumentOutput ──room──► Sound
//!                                           ▲
//!                         Config ──build──► PianoModel
//! ```
//!
//! Units are SI throughout: metres, kilograms, seconds, newtons, pascals.
//! DESIGN.md gives the equations these numbers enter.

use crate::curve::Envelope;

// ---------------------------------------------------------------------------
// Action -> solver
// ---------------------------------------------------------------------------

/// A hammer reaching its string(s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HammerStrike {
    /// MIDI key number.
    pub key: u8,
    /// Time at which the hammer first touches the string, seconds.
    pub time: f64,
    /// Hammer speed at that moment, m/s, positive towards the string.
    pub velocity: f64,
}

/// A key landing on the keybed. This is the source of the attack "thump".
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeybedImpact {
    /// MIDI key number.
    pub key: u8,
    /// Time of the impact, seconds.
    pub time: f64,
    /// Momentum handed to the keybed, N·s.
    pub impulse: f64,
}

/// Everything the action model derives from the force input.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct ActionOutput {
    /// Hammer strikes sorted by time.
    pub strikes: Vec<HammerStrike>,
    /// Keybed impacts sorted by time.
    pub impacts: Vec<KeybedImpact>,
    /// Damper lift per key, index `key - 21`, always 88 entries. 0 means the
    /// damper rests on the strings, 1 means it is clear of them. The lift
    /// already combines the key's own motion with the sustain and sostenuto
    /// pedals. Keys without a damper are handled by the solver, not here.
    pub damper_lift: Vec<Envelope>,
    /// Una corda shift: 0 is the normal hammer position, 1 fully shifted.
    pub una_corda: Envelope,
    /// Time after which no control changes any more, seconds.
    pub end_time: f64,
}

// ---------------------------------------------------------------------------
// Model: the piano reduced to numbers
// ---------------------------------------------------------------------------

/// A dense row-major matrix of `f64`.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    /// `data[row * cols + col]`.
    pub data: Vec<f64>,
}

impl Matrix {
    /// A zero matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Matrix {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// One row as a slice.
    pub fn row(&self, row: usize) -> &[f64] {
        &self.data[row * self.cols..(row + 1) * self.cols]
    }

    /// One row as a mutable slice.
    pub fn row_mut(&mut self, row: usize) -> &mut [f64] {
        &mut self.data[row * self.cols..(row + 1) * self.cols]
    }

    /// One element.
    pub fn get(&self, row: usize, col: usize) -> f64 {
        self.data[row * self.cols + col]
    }

    /// Set one element.
    pub fn set(&mut self, row: usize, col: usize, value: f64) {
        self.data[row * self.cols + col] = value;
    }
}

/// Direction in which a string vibrates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Polarization {
    /// Perpendicular to the soundboard, the direction the hammer strikes in.
    Vertical,
    /// Parallel to the soundboard.
    Horizontal,
}

/// One vibration mode of a string.
///
/// Mode `n` (1-based, position in [`StringModel::modes`] plus one) has the
/// shape `sin(n π x / L)` with `x` measured from the agraffe (`x = 0`) to the
/// bridge (`x = L`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StringMode {
    /// Angular frequency of the partial for a string with rigid ends, rad/s.
    /// Includes stiffness (inharmonicity) and tuning.
    pub omega: f64,
    /// Decay rate of the amplitude with the damper lifted, 1/s. Internal and
    /// air losses only: the loss into the soundboard comes from the coupling.
    pub decay: f64,
    /// Extra decay rate with the damper fully down, 1/s.
    pub damper_decay: f64,
}

/// One polarization of one physical string.
#[derive(Clone, Debug, PartialEq)]
pub struct StringModel {
    /// MIDI key number the string belongs to.
    pub key: u8,
    pub polarization: Polarization,
    /// Speaking length L, m.
    pub length: f64,
    /// Tension T, N.
    pub tension: f64,
    /// Mass per unit length μ, kg/m.
    pub linear_density: f64,
    /// Bending stiffness E·I, N·m². Informational: `modes` already include it.
    pub bending_stiffness: f64,
    /// Hammer strike point x_H, metres from the agraffe.
    pub strike_position: f64,
    /// Row of [`BoardModel::bridge_shapes`] this string is attached to.
    pub bridge_point: usize,
    /// Coupling weight γ between this polarization and the board's normal
    /// motion at the bridge: 1 for vertical, smaller for horizontal.
    pub bridge_coupling: f64,
    /// Modes in order of partial number, starting at 1.
    pub modes: Vec<StringMode>,
}

/// The part of a hammer that touches one physical string.
///
/// Felt compression is `ξ = η − Σ w·u(x_H)` over `strings`, where `η` is the
/// hammer position; the contact force `F = K·ξᵖ·(1 + μ·dξ/dt)` (zero for
/// `ξ ≤ 0`) pushes the hammer back and pushes each listed string with `w·F`.
#[derive(Clone, Debug, PartialEq)]
pub struct HammerContact {
    /// Stiffness K of this contact, N/mᵖ. The contacts of one hammer share
    /// the hammer's total stiffness between them.
    pub stiffness: f64,
    /// Stiffness multiplier with the una corda pedal fully down: 0 when the
    /// shifted hammer misses this string, below 1 for softer felt. The solver
    /// interpolates linearly with pedal position.
    pub una_corda_stiffness_scale: f64,
    /// `(index into PianoModel::strings, direction weight w)`: one entry per
    /// polarization of the physical string.
    pub strings: Vec<(usize, f64)>,
}

/// One hammer.
#[derive(Clone, Debug, PartialEq)]
pub struct HammerModel {
    /// Hammer mass, kg.
    pub mass: f64,
    /// Felt exponent p.
    pub exponent: f64,
    /// Felt hysteresis μ, s/m.
    pub hysteresis: f64,
    /// One contact per physical string of the key.
    pub contacts: Vec<HammerContact>,
}

/// Everything belonging to one key.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyModel {
    /// MIDI key number.
    pub key: u8,
    pub hammer: HammerModel,
    /// Indices into [`PianoModel::strings`] of every polarization of every
    /// string of this key.
    pub strings: Vec<usize>,
    /// False for the top notes, which have no damper and always ring.
    pub has_damper: bool,
}

/// One vibration mode of the soundboard.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoardMode {
    /// Angular frequency, rad/s.
    pub omega: f64,
    /// Decay rate of the amplitude, 1/s.
    pub decay: f64,
    /// Modal mass for the mode shape normalization used in the shape
    /// matrices, kg.
    pub mass: f64,
}

/// The soundboard reduced to modes.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct BoardModel {
    pub modes: Vec<BoardMode>,
    /// `[bridge point][mode]`: mode shape value where strings attach.
    pub bridge_shapes: Matrix,
    /// Mode shape values at the point where keybed impacts enter the board.
    pub keybed_shape: Vec<f64>,
}

/// One sound source handed to the room: a region of the soundboard radiating
/// into a cone of directions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceDescriptor {
    /// Which soundboard panel the source belongs to. Sources with the same
    /// panel share a position and differ in direction.
    pub panel: usize,
    /// Position in the instrument frame, m: origin at the centre of the
    /// soundboard, x along the keyboard from bass to treble, y away from the
    /// player, z up.
    pub position: [f64; 3],
    /// Unit vector along the centre of the cone, instrument frame.
    pub direction: [f64; 3],
}

/// How board motion becomes source signals.
///
/// Source `s` emits `Σ_m accel_weights[s][m]·ä_m(t) + velocity_weights[s][m]·ȧ_m(t)`,
/// where `a_m` is the modal coordinate of board mode `m`. The signal is in
/// Pa·m: the free-field pressure at distance `r` along the source direction is
/// `signal(t − r/c) / r`.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct RadiationModel {
    pub sources: Vec<SourceDescriptor>,
    /// `[source][mode]`, Pa·m per (m/s²).
    pub accel_weights: Matrix,
    /// `[source][mode]`, Pa·m per (m/s).
    pub velocity_weights: Matrix,
}

/// The whole instrument as numbers, ready for time stepping.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct PianoModel {
    /// Every simulated string polarization.
    pub strings: Vec<StringModel>,
    /// One entry per key, index `key - 21`, always 88 entries.
    pub keys: Vec<KeyModel>,
    pub board: BoardModel,
    pub radiation: RadiationModel,
}

// ---------------------------------------------------------------------------
// Solver -> room
// ---------------------------------------------------------------------------

/// The sound leaving the instrument.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct InstrumentOutput {
    /// Samples per second of `signals`.
    pub sample_rate: u32,
    /// The sources, in the same order as [`RadiationModel::sources`].
    pub sources: Vec<SourceDescriptor>,
    /// `signals[source][sample]` in Pa·m (see [`RadiationModel`]). All
    /// signals have the same length and start at performance time zero.
    pub signals: Vec<Vec<f32>>,
}

// ---------------------------------------------------------------------------
// Room
// ---------------------------------------------------------------------------

/// Impulse responses from every source to every microphone.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct RoomResponse {
    /// Samples per second of the impulse responses.
    pub sample_rate: u32,
    /// `impulse_responses[microphone][source]`, in 1/m: convolving a source
    /// signal (Pa·m) with it gives pressure in pascals at the microphone. A
    /// free-field path of length `r` is a pulse of height `1/r` at `r/c`.
    pub impulse_responses: Vec<Vec<Vec<f32>>>,
}
