//! Hand-built models and signal analysis for the solver's tests.

use std::f64::consts::PI;

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

use crate::config::Config;
use crate::curve::Envelope;
use crate::stage::{
    ActionOutput, BoardMode, BoardModel, HammerContact, HammerModel, HammerStrike, KeyModel,
    Matrix, PianoModel, Polarization, RadiationModel, SourceDescriptor, StringMode, StringModel,
};

// ---------------------------------------------------------------------------
// Small models
// ---------------------------------------------------------------------------

/// A board with the given modes `(frequency Hz, decay 1/s, mass kg)` and
/// `n_points` bridge points. Every mode shape value, at the bridge points
/// and at the keybed, is 1.
pub(crate) fn board(modes: &[(f64, f64, f64)], n_points: usize) -> BoardModel {
    let mut bridge_shapes = Matrix::zeros(n_points, modes.len());
    bridge_shapes.data.fill(1.0);
    BoardModel {
        modes: modes
            .iter()
            .map(|&(f, decay, mass)| BoardMode {
                omega: 2.0 * PI * f,
                decay,
                mass,
            })
            .collect(),
        bridge_shapes,
        keybed_shape: vec![1.0; modes.len()],
    }
}

/// A board so heavy that the bridge is effectively rigid: one mode of
/// 10⁹ kg at 50 Hz, one bridge point.
pub(crate) fn rigid_board() -> BoardModel {
    board(&[(50.0, 1.0, 1.0e9)], 1)
}

/// A model with 88 keys without strings on `board` and no sound sources.
pub(crate) fn blank_model(board: BoardModel) -> PianoModel {
    let n_modes = board.modes.len();
    PianoModel {
        strings: Vec::new(),
        keys: (21..=108u8)
            .map(|key| KeyModel {
                key,
                hammer: HammerModel {
                    mass: 0.01,
                    exponent: 2.5,
                    hysteresis: 0.0,
                    contacts: Vec::new(),
                },
                strings: Vec::new(),
                has_damper: true,
            })
            .collect(),
        board,
        radiation: RadiationModel {
            sources: Vec::new(),
            accel_weights: Matrix::zeros(0, n_modes),
            velocity_weights: Matrix::zeros(0, n_modes),
        },
    }
}

/// Add a source that radiates `accel·ä + velocity·ȧ` summed over all modes.
pub(crate) fn add_source(model: &mut PianoModel, accel: f64, velocity: f64) {
    let n_modes = model.board.modes.len();
    let radiation = &mut model.radiation;
    radiation.sources.push(SourceDescriptor {
        panel: radiation.sources.len(),
        position: [0.0; 3],
        direction: [0.0, 0.0, 1.0],
    });
    radiation.accel_weights.rows += 1;
    radiation.accel_weights.cols = n_modes;
    radiation
        .accel_weights
        .data
        .extend(std::iter::repeat_n(accel, n_modes));
    radiation.velocity_weights.rows += 1;
    radiation.velocity_weights.cols = n_modes;
    radiation
        .velocity_weights
        .data
        .extend(std::iter::repeat_n(velocity, n_modes));
}

/// Description of one string for [`StringSpec::build`]. The default is a
/// plain steel string of middle C.
#[derive(Clone, Debug)]
pub(crate) struct StringSpec {
    pub key: u8,
    /// Frequency of the first partial, Hz.
    pub f1: f64,
    /// Inharmonicity coefficient B.
    pub inharmonicity: f64,
    pub length: f64,
    pub linear_density: f64,
    pub n_modes: usize,
    /// Strike point as a fraction of the length from the agraffe.
    pub strike_fraction: f64,
    /// Decay rate `σ₀ + σ₁·ω²` with the damper up.
    pub decay: f64,
    pub decay_quadratic: f64,
    /// Extra decay rate of every mode with the damper down.
    pub damper_decay: f64,
    pub bridge_point: usize,
    pub coupling: f64,
    pub polarization: Polarization,
}

impl Default for StringSpec {
    fn default() -> Self {
        StringSpec {
            key: 60,
            f1: 261.63,
            inharmonicity: 0.0,
            length: 0.64,
            // 1 mm steel wire.
            linear_density: 7850.0 * PI * 0.25e-6,
            n_modes: 38,
            strike_fraction: 0.12,
            decay: 0.5,
            decay_quadratic: 6.0e-9,
            damper_decay: 60.0,
            bridge_point: 0,
            coupling: 1.0,
            polarization: Polarization::Vertical,
        }
    }
}

impl StringSpec {
    /// The string as the solver wants it. The tension is chosen so that the
    /// first partial lies at `f1`.
    pub(crate) fn build(&self) -> StringModel {
        let b = self.inharmonicity;
        let f0 = self.f1 / (1.0 + b).sqrt();
        let tension = self.linear_density * (2.0 * self.length * f0).powi(2);
        let modes = (1..=self.n_modes)
            .map(|n| {
                let n = n as f64;
                let omega = 2.0 * PI * n * f0 * (1.0 + b * n * n).sqrt();
                StringMode {
                    omega,
                    decay: self.decay + self.decay_quadratic * omega * omega,
                    damper_decay: self.damper_decay,
                }
            })
            .collect();
        StringModel {
            key: self.key,
            polarization: self.polarization,
            length: self.length,
            tension,
            linear_density: self.linear_density,
            bending_stiffness: b * tension * self.length * self.length / (PI * PI),
            strike_position: self.strike_fraction * self.length,
            bridge_point: self.bridge_point,
            bridge_coupling: self.coupling,
            modes,
        }
    }
}

/// A hammer for [`add_key`]. The default is a middle-C hammer.
#[derive(Clone, Debug)]
pub(crate) struct HammerSpec {
    pub mass: f64,
    /// Total stiffness, shared equally between the strings of the key.
    pub stiffness: f64,
    pub exponent: f64,
    pub hysteresis: f64,
}

impl Default for HammerSpec {
    fn default() -> Self {
        HammerSpec {
            mass: 8.5e-3,
            stiffness: 4.5e9,
            exponent: 2.5,
            hysteresis: 0.1,
        }
    }
}

/// Give `key` the listed strings, each struck by its own contact with
/// direction weight 1 and an equal share of the hammer's stiffness. Returns
/// the indices of the new strings in `model.strings`.
pub(crate) fn add_key(
    model: &mut PianoModel,
    key: u8,
    strings: Vec<StringModel>,
    hammer: &HammerSpec,
) -> Vec<usize> {
    let first = model.strings.len();
    let indices: Vec<usize> = (first..first + strings.len()).collect();
    let share = hammer.stiffness / strings.len().max(1) as f64;
    for mut string in strings {
        string.key = key;
        model.strings.push(string);
    }
    let entry = &mut model.keys[(key - 21) as usize];
    entry.strings = indices.clone();
    entry.hammer = HammerModel {
        mass: hammer.mass,
        exponent: hammer.exponent,
        hysteresis: hammer.hysteresis,
        contacts: indices
            .iter()
            .map(|&s| HammerContact {
                stiffness: share,
                una_corda_stiffness_scale: 1.0,
                strings: vec![(s, 1.0)],
            })
            .collect(),
    };
    indices
}

/// An action output in which every damper sits at `lift` for all time and
/// nothing else happens.
pub(crate) fn steady_action(lift: f64, end_time: f64) -> ActionOutput {
    ActionOutput {
        strikes: Vec::new(),
        impacts: Vec::new(),
        damper_lift: vec![Envelope::constant(lift); 88],
        una_corda: Envelope::constant(0.0),
        end_time,
    }
}

/// A strike.
pub(crate) fn strike(key: u8, time: f64, velocity: f64) -> HammerStrike {
    HammerStrike {
        key,
        time,
        velocity,
    }
}

// ---------------------------------------------------------------------------
// A full-size procedural model
// ---------------------------------------------------------------------------

/// A small deterministic random number generator (xorshift64*).
pub(crate) struct Rng(pub u64);

impl Rng {
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[0, 1)`.
    pub(crate) fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in `[lo, hi)`.
    pub(crate) fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }
}

/// `∫ sin(a·x)·exp(i·b·(x − xc)) dx` over `[x0, x1]`, real and imaginary part.
fn sine_times_phase(a: f64, b: f64, x0: f64, x1: f64, xc: f64) -> (f64, f64) {
    // sin(ax)·cos(bu) = ½[sin((a+b)x − b·xc) + sin((a−b)x + b·xc)]
    // sin(ax)·sin(bu) = ½[cos((a−b)x + b·xc) − cos((a+b)x − b·xc)]
    let int_sin = |k: f64, phase: f64| {
        if k.abs() < 1e-9 {
            phase.sin() * (x1 - x0)
        } else {
            -((k * x1 + phase).cos() - (k * x0 + phase).cos()) / k
        }
    };
    let int_cos = |k: f64, phase: f64| {
        if k.abs() < 1e-9 {
            phase.cos() * (x1 - x0)
        } else {
            ((k * x1 + phase).sin() - (k * x0 + phase).sin()) / k
        }
    };
    let re = 0.5 * (int_sin(a + b, -b * xc) + int_sin(a - b, b * xc));
    let im = 0.5 * (int_cos(a - b, b * xc) - int_cos(a + b, -b * xc));
    (re, im)
}

/// A piano of realistic size built from the default configuration by the
/// formulas of DESIGN.md, section 5 (without the tuning stretch): 236
/// strings, each in two polarizations when `horizontal` is set, on a ribbed
/// rectangular board with its `board_modes` lowest modes, 88 bridge points
/// and two panels radiating into `directions` directions per hemisphere.
pub(crate) fn large_model(horizontal: bool, board_modes: usize, directions: usize) -> PianoModel {
    let config = Config::default();
    let piano = &config.piano;
    let (sc, hc, dc, bc) = (
        &piano.strings,
        &piano.hammers,
        &piano.dampers,
        &piano.soundboard,
    );
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);

    // Soundboard: orthotropic plate with smeared ribs, simply supported.
    let (lx, ly, h) = (bc.size_x_m, bc.size_y_m, bc.thickness_m);
    let nu_rl = bc.poisson_ratio * bc.youngs_across_grain_pa / bc.youngs_along_grain_pa;
    let denom = 12.0 * (1.0 - bc.poisson_ratio * nu_rl);
    let d_y = bc.youngs_along_grain_pa * h.powi(3) / denom;
    let rib_inertia = bc.rib_width_m * bc.rib_height_m.powi(3) / 12.0
        + 0.5 * bc.rib_width_m * bc.rib_height_m * (0.5 * (bc.rib_height_m + h)).powi(2);
    let d_x = bc.youngs_across_grain_pa * h.powi(3) / denom
        + bc.youngs_along_grain_pa * rib_inertia / bc.rib_spacing_m;
    let h_xy = nu_rl * d_y + 2.0 * bc.shear_modulus_pa * h.powi(3) / 12.0;
    let area_mass = bc.density_kg_m3 * h
        + bc.density_kg_m3 * bc.rib_width_m * bc.rib_height_m / bc.rib_spacing_m;
    let mut plate_modes = Vec::new();
    for i in 1..=90usize {
        for j in 1..=90usize {
            let (kx, ky) = (i as f64 / lx, j as f64 / ly);
            let omega2 = PI.powi(4) / area_mass
                * (d_x * kx.powi(4) + 2.0 * h_xy * kx * kx * ky * ky + d_y * ky.powi(4));
            plate_modes.push((omega2.sqrt(), i, j));
        }
    }
    plate_modes.sort_by(|a, b| a.0.total_cmp(&b.0));
    plate_modes.truncate(board_modes);
    let n_modes = plate_modes.len();
    let shape = |i: usize, j: usize, x: f64, y: f64| {
        (i as f64 * PI * x / lx).sin() * (j as f64 * PI * y / ly).sin()
    };
    let mut bridge_shapes = Matrix::zeros(88, n_modes);
    for key in 21..=108u8 {
        let (x, y) = (
            bc.bridge_x.eval_key(key) * lx,
            bc.bridge_y.eval_key(key) * ly,
        );
        for (m, &(_, i, j)) in plate_modes.iter().enumerate() {
            bridge_shapes.set((key - 21) as usize, m, shape(i, j, x, y));
        }
    }
    let board = BoardModel {
        modes: plate_modes
            .iter()
            .map(|&(omega, _, _)| BoardMode {
                omega,
                decay: 0.5 * bc.loss_factor.eval(omega / (2.0 * PI)) * omega,
                mass: 0.25 * area_mass * lx * ly,
            })
            .collect(),
        bridge_shapes,
        keybed_shape: plate_modes
            .iter()
            .map(|&(_, i, j)| shape(i, j, bc.keybed_point[0] * lx, bc.keybed_point[1] * ly))
            .collect(),
    };

    // Radiation: two panels side by side, directions on a cone of 45° above
    // the board and mirrored below it in antiphase.
    let (rho_air, c_air) = (config.air.density(), config.air.sound_speed());
    let n_sources = 2 * 2 * directions;
    let mut radiation = RadiationModel {
        sources: Vec::with_capacity(n_sources),
        accel_weights: Matrix::zeros(n_sources, n_modes),
        velocity_weights: Matrix::zeros(n_sources, n_modes),
    };
    for panel in 0..2usize {
        let (x0, x1) = (panel as f64 * 0.5 * lx, (panel + 1) as f64 * 0.5 * lx);
        let (xc, yc) = (0.5 * (x0 + x1), 0.5 * ly);
        for side in [1.0, -1.0] {
            for d in 0..directions {
                let azimuth = 2.0 * PI * (d as f64 + 0.5) / directions as f64;
                let direction = [
                    azimuth.cos() * 0.5f64.sqrt(),
                    azimuth.sin() * 0.5f64.sqrt(),
                    side * 0.5f64.sqrt(),
                ];
                let s = radiation.sources.len();
                radiation.sources.push(SourceDescriptor {
                    panel,
                    position: [xc - 0.5 * lx, yc - 0.5 * ly, 0.0],
                    direction,
                });
                for (m, &(omega, i, j)) in plate_modes.iter().enumerate() {
                    let k = omega / c_air;
                    let (xr, xi) =
                        sine_times_phase(i as f64 * PI / lx, k * direction[0], x0, x1, xc);
                    let (yr, yi) =
                        sine_times_phase(j as f64 * PI / ly, k * direction[1], 0.0, ly, yc);
                    let (re, im) = (xr * yr - xi * yi, xr * yi + xi * yr);
                    let scale = side * rho_air / (2.0 * PI);
                    radiation.accel_weights.set(s, m, scale * re);
                    radiation.velocity_weights.set(s, m, -scale * omega * im);
                }
            }
        }
    }

    // Strings and hammers.
    let mut model = blank_model(board);
    model.radiation = radiation;
    let angle = sc.strike_angle_deg.to_radians();
    for key in 21..=108u8 {
        let l = sc.speaking_length_m.eval_key(key);
        let d = sc.core_diameter_m.eval_key(key);
        let mu = sc.wrap_mass_ratio.eval_key(key) * sc.density_kg_m3 * PI * d * d / 4.0;
        let ei = sc.youngs_modulus_pa * PI * d.powi(4) / 64.0;
        let count = sc.strings_per_key.eval_key(key).round() as usize;
        let has_damper = key <= dc.last_damped_key;
        let hammer_stiffness = hc.stiffness.eval_key(key);
        let mut contacts = Vec::new();
        let mut indices = Vec::new();
        for unison in 0..count {
            let cents = sc.unison_detune_cents * rng.range(-1.0, 1.0);
            let polarizations: &[(Polarization, f64, f64, f64)] = if horizontal {
                &[
                    (Polarization::Vertical, 1.0, 0.0, angle.cos()),
                    (
                        Polarization::Horizontal,
                        sc.horizontal_bridge_coupling,
                        sc.horizontal_detune_cents,
                        angle.sin(),
                    ),
                ]
            } else {
                &[(Polarization::Vertical, 1.0, 0.0, 1.0)]
            };
            let mut struck = Vec::new();
            for &(polarization, coupling, extra_cents, weight) in polarizations {
                let f1 =
                    440.0 * 2f64.powf((key as f64 - 69.0) / 12.0 + (cents + extra_cents) / 1200.0);
                let tension = 4.0 * l * l * f1 * f1 * mu - PI * PI * ei / (l * l);
                let f0 = (tension / mu).sqrt() / (2.0 * l);
                let b = PI * PI * ei / (tension * l * l);
                let mut modes = Vec::new();
                for n in 1..=sc.max_partials {
                    let nf = n as f64;
                    let f = nf * f0 * (1.0 + b * nf * nf).sqrt();
                    if f > sc.max_frequency_hz {
                        break;
                    }
                    let omega = 2.0 * PI * f;
                    let kn = nf * PI / l;
                    let damper_length = dc.length_m.eval_key(key);
                    let damper_decay = if has_damper {
                        dc.resistance_n_s_per_m.eval_key(key) / (mu * l)
                            * (0.5
                                - (2.0 * kn * dc.position * l).cos() * (kn * damper_length).sin()
                                    / (2.0 * kn * damper_length))
                    } else {
                        0.0
                    };
                    modes.push(StringMode {
                        omega,
                        decay: sc.loss_constant.eval_key(key)
                            + sc.loss_quadratic.eval_key(key) * omega * omega,
                        damper_decay,
                    });
                }
                struck.push((model.strings.len(), weight));
                indices.push(model.strings.len());
                model.strings.push(StringModel {
                    key,
                    polarization,
                    length: l,
                    tension,
                    linear_density: mu,
                    bending_stiffness: ei,
                    strike_position: hc.strike_position.eval_key(key) * l,
                    bridge_point: (key - 21) as usize,
                    bridge_coupling: coupling,
                    modes,
                });
            }
            contacts.push(HammerContact {
                stiffness: hammer_stiffness / count as f64
                    * (1.0 + hc.irregularity * rng.range(-1.0, 1.0)),
                una_corda_stiffness_scale: if count == 3 && unison == 0 {
                    0.0
                } else {
                    hc.una_corda_softening
                },
                strings: struck,
            });
        }
        model.keys[(key - 21) as usize] = KeyModel {
            key,
            hammer: HammerModel {
                mass: hc.mass_kg.eval_key(key),
                exponent: hc.exponent.eval_key(key),
                hysteresis: hc.hysteresis_s_per_m,
                contacts,
            },
            strings: indices,
            has_damper,
        };
    }
    model
}

// ---------------------------------------------------------------------------
// Signal analysis
// ---------------------------------------------------------------------------

/// Magnitude spectrum of a Hann-windowed signal, zero-padded to at least
/// four times its length. Returns the magnitudes up to the Nyquist frequency
/// and the spacing of the bins in Hz.
pub(crate) fn spectrum(signal: &[f64], rate: f64) -> (Vec<f64>, f64) {
    let n = signal.len();
    let size = (4 * n).next_power_of_two();
    let mut buffer = vec![Complex::new(0.0, 0.0); size];
    for (i, (b, &x)) in buffer.iter_mut().zip(signal).enumerate() {
        let window = 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos();
        b.re = x * window;
    }
    FftPlanner::new()
        .plan_fft_forward(size)
        .process(&mut buffer);
    let magnitudes = buffer[..size / 2].iter().map(|c| c.norm()).collect();
    (magnitudes, rate / size as f64)
}

/// The strongest spectral peak within `half_width` Hz of `frequency`:
/// its frequency (by parabolic interpolation of the log magnitude) and its
/// magnitude.
pub(crate) fn peak_near(
    magnitudes: &[f64],
    bin_hz: f64,
    frequency: f64,
    half_width: f64,
) -> (f64, f64) {
    let lo = (((frequency - half_width) / bin_hz).floor().max(1.0)) as usize;
    let hi = (((frequency + half_width) / bin_hz).ceil() as usize).min(magnitudes.len() - 2);
    let mut best = lo;
    for i in lo..=hi {
        if magnitudes[i] > magnitudes[best] {
            best = i;
        }
    }
    let (a, b, c) = (
        magnitudes[best - 1].max(1e-300).ln(),
        magnitudes[best].max(1e-300).ln(),
        magnitudes[best + 1].max(1e-300).ln(),
    );
    let curvature = a - 2.0 * b + c;
    let offset = if curvature < 0.0 {
        (0.5 * (a - c) / curvature).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    ((best as f64 + offset) * bin_hz, magnitudes[best])
}

/// Spectral centroid of the power spectrum between `lo` and `hi` Hz.
pub(crate) fn centroid(magnitudes: &[f64], bin_hz: f64, lo: f64, hi: f64) -> f64 {
    let (mut weighted, mut total) = (0.0, 0.0);
    for (i, m) in magnitudes.iter().enumerate() {
        let f = i as f64 * bin_hz;
        if f >= lo && f <= hi {
            weighted += f * m * m;
            total += m * m;
        }
    }
    weighted / total
}

/// Least-squares slope and intercept of `y` against `x`.
pub(crate) fn fit_line(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (x, y) in x.iter().zip(y) {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx) * (x - mx);
    }
    let slope = sxy / sxx;
    (slope, my - slope * mx)
}

/// Convert a signal to double precision.
pub(crate) fn to_f64(signal: &[f32]) -> Vec<f64> {
    signal.iter().map(|&x| x as f64).collect()
}
