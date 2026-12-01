//! The soundboard (DESIGN.md 5.5): a rectangular, simply supported,
//! orthotropic plate with the grain along y and the ribs along x, the ribs
//! smeared into stiffness and mass.
//!
//! ```text
//! Φᵢⱼ(x,y) = sin(i·π·x/Lx)·sin(j·π·y/Ly)
//! ωᵢⱼ²     = (π⁴/m″)·[ D_x·(i/Lx)⁴ + 2·H·(i/Lx)²·(j/Ly)² + D_y·(j/Ly)⁴ ]
//! modal mass = m″·Lx·Ly/4,   decay = η(f)·ω/2
//! ```
//!
//! Plate coordinates run from a corner: `x` from the bass edge (0) to the
//! treble edge (`Lx`), `y` from the edge at the player (0) to the far edge
//! (`Ly`). The instrument frame of [`crate::stage::SourceDescriptor`] has the
//! same axes with its origin at the centre of the board.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::f64::consts::PI;

use rustfft::num_complex::Complex64;

use crate::config::SoundboardConfig;
use crate::error::{Error, Result};
use crate::stage::{BoardMode, BoardModel, Matrix};

use super::scale::{FIRST_KEY, KEY_COUNT, LAST_KEY, key_index};

/// The plate equivalent to the ribbed board.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plate {
    /// Size along x (across the grain, along the ribs), m.
    pub size_x: f64,
    /// Size along y (along the grain), m.
    pub size_y: f64,
    /// Bending stiffness for curvature along x, N·m: the plate across its
    /// grain together with the ribs.
    pub d_x: f64,
    /// Bending stiffness for curvature along y, N·m: the plate along its grain.
    pub d_y: f64,
    /// Effective torsional stiffness H, N·m.
    pub d_xy: f64,
    /// Mass per area m″ including the ribs, kg/m².
    pub mass_per_area: f64,
}

impl Plate {
    /// Smear plate and ribs into one orthotropic plate.
    ///
    /// ```text
    /// D_y = E_L·h³ / (12·(1 − ν_LR·ν_RL)),   ν_RL = ν_LR·E_R/E_L
    /// D_x = E_R′·h³/12 + E_R′·h·z₀² + E_L·I_rib / s,   E_R′ = E_R / (1 − ν_LR·ν_RL)
    /// H   = ν_RL·D_y + 2·G·h³/12
    /// m″  = ρ·h + ρ·b·h_rib / s
    /// ```
    ///
    /// For bending along x, one rib (width `b`, height `h_rib`, grain along
    /// its length, hence modulus `E_L`) and the strip of plate of width `s`
    /// (the rib spacing) above it bend together as a T-section. Its neutral
    /// axis lies `z₀ = A_rib·e / (A_plate + A_rib)` below the middle of the
    /// plate, where `e = (h + h_rib)/2` is the distance to the middle of the
    /// rib and `A = E·area` are the axial stiffnesses. `I_rib = b·h_rib³/12 +
    /// b·h_rib·(e − z₀)²` is the second moment of the rib about that axis,
    /// and `E_R′·h·z₀²` is the same parallel-axis term for the plate.
    pub fn from_config(config: &SoundboardConfig) -> Plate {
        let h = config.thickness_m;
        let e_l = config.youngs_along_grain_pa;
        let e_r = config.youngs_across_grain_pa;
        let nu_lr = config.poisson_ratio;
        let nu_rl = nu_lr * e_r / e_l;
        let reduction = 1.0 - nu_lr * nu_rl;
        let h3_12 = h * h * h / 12.0;

        let d_y = e_l * h3_12 / reduction;
        let e_r_plate = e_r / reduction;
        let spacing = config.rib_spacing_m;
        let (b, h_rib) = (config.rib_width_m, config.rib_height_m);

        let axial_plate = e_r_plate * spacing * h;
        let axial_rib = e_l * b * h_rib;
        let offset = 0.5 * (h + h_rib);
        let neutral_axis = axial_rib * offset / (axial_plate + axial_rib);
        let rib_moment = b * h_rib * (h_rib * h_rib / 12.0 + (offset - neutral_axis).powi(2));
        let d_x =
            e_r_plate * (h3_12 + h * neutral_axis * neutral_axis) + e_l * rib_moment / spacing;

        Plate {
            size_x: config.size_x_m,
            size_y: config.size_y_m,
            d_x,
            d_y,
            d_xy: nu_rl * d_y + 2.0 * config.shear_modulus_pa * h3_12,
            mass_per_area: config.density_kg_m3 * (h + b * h_rib / spacing),
        }
    }

    /// Angular frequency of mode `(i, j)`, rad/s.
    pub fn mode_omega(&self, i: u32, j: u32) -> f64 {
        let kx2 = (f64::from(i) / self.size_x).powi(2);
        let ky2 = (f64::from(j) / self.size_y).powi(2);
        let stiffness = self.d_x * kx2 * kx2 + 2.0 * self.d_xy * kx2 * ky2 + self.d_y * ky2 * ky2;
        PI * PI * (stiffness / self.mass_per_area).sqrt()
    }

    /// Frequency of mode `(i, j)`, Hz.
    pub fn mode_frequency(&self, i: u32, j: u32) -> f64 {
        self.mode_omega(i, j) / (2.0 * PI)
    }

    /// Modal mass `m″·Lx·Ly/4` of every mode (shapes of unit amplitude), kg.
    pub fn modal_mass(&self) -> f64 {
        self.mass_per_area * self.size_x * self.size_y / 4.0
    }

    /// Mode shape `Φᵢⱼ` at the plate coordinates `(x, y)`.
    pub fn mode_shape(&self, i: u32, j: u32, x: f64, y: f64) -> f64 {
        (f64::from(i) * PI * x / self.size_x).sin() * (f64::from(j) * PI * y / self.size_y).sin()
    }
}

/// The board model together with what the radiation model needs to know
/// about its modes.
#[derive(Clone, Debug, PartialEq)]
pub struct Soundboard {
    /// The equivalent plate.
    pub plate: Plate,
    /// Mode numbers `(i, j)` of each entry of `model.modes`: half-waves along
    /// x and along y.
    pub mode_numbers: Vec<(u32, u32)>,
    /// Modes sorted by frequency, with their shapes at the bridge points and
    /// the keybed point.
    pub model: BoardModel,
}

/// The modes of `plate` in order of frequency, lowest first, as
/// `(frequency in Hz, i, j)`: those up to `max_frequency_hz`, at most
/// `max_modes` of them.
///
/// The frequency grows with either mode number, so the next mode in order is
/// always a neighbour `(i, j + 1)` or `(i + 1, 1)` of one already taken. The
/// search keeps those neighbours in a heap and never looks at modes far above
/// the ones it returns.
fn lowest_modes(plate: &Plate, max_frequency_hz: f64, max_modes: usize) -> Vec<(f64, u32, u32)> {
    // Positive floats are ordered like their bit patterns; ties go to the
    // smaller mode numbers.
    let candidate = |i: u32, j: u32| Reverse((plate.mode_frequency(i, j).to_bits(), i, j));
    let mut frontier = BinaryHeap::from([candidate(1, 1)]);
    let mut found = Vec::new();
    while let Some(Reverse((bits, i, j))) = frontier.pop() {
        let frequency = f64::from_bits(bits);
        if found.len() == max_modes || frequency > max_frequency_hz || !frequency.is_finite() {
            break;
        }
        found.push((frequency, i, j));
        frontier.push(candidate(i, j + 1));
        if j == 1 {
            frontier.push(candidate(i + 1, 1));
        }
    }
    found
}

/// Build the modal model of the soundboard.
///
/// Modes are kept up to `max_frequency_hz`, at most `max_modes` of them,
/// lowest first. `bridge_shapes` has one row per key (row `key - 21`).
pub fn build_soundboard(config: &SoundboardConfig) -> Result<Soundboard> {
    let plate = Plate::from_config(config);

    let found = lowest_modes(&plate, config.max_frequency_hz, config.max_modes);
    if found.is_empty() {
        return Err(Error::Config(format!(
            "piano.soundboard.max_frequency_hz = {} Hz is below the first soundboard mode at \
             {:.1} Hz",
            config.max_frequency_hz,
            plate.mode_frequency(1, 1)
        )));
    }

    let mass = plate.modal_mass();
    let modes: Vec<BoardMode> = found
        .iter()
        .map(|&(frequency, _, _)| {
            let omega = 2.0 * PI * frequency;
            BoardMode {
                omega,
                decay: config.loss_factor.eval(frequency) * omega / 2.0,
                mass,
            }
        })
        .collect();
    let mode_numbers: Vec<(u32, u32)> = found.iter().map(|&(_, i, j)| (i, j)).collect();

    let shape_at = |x: f64, y: f64| -> Vec<f64> {
        mode_numbers
            .iter()
            .map(|&(i, j)| plate.mode_shape(i, j, x, y))
            .collect()
    };
    // The bridge acts as a lever between string and plate: the board moves
    // the string end by 1/√factor of its own motion and feels the same share
    // of the string's force, so the mobility seen by the string is 1/factor
    // of the plate's.
    let lever = 1.0 / config.bridge_impedance_factor.sqrt();
    let mut bridge_shapes = Matrix::zeros(KEY_COUNT, modes.len());
    for key in FIRST_KEY..=LAST_KEY {
        let x = config.bridge_x.eval_key(key) * plate.size_x;
        let y = config.bridge_y.eval_key(key) * plate.size_y;
        let row = bridge_shapes.row_mut(key_index(key));
        row.copy_from_slice(&shape_at(x, y));
        row.iter_mut().for_each(|value| *value *= lever);
    }
    let keybed_shape = shape_at(
        config.keybed_point[0] * plate.size_x,
        config.keybed_point[1] * plate.size_y,
    );

    Ok(Soundboard {
        plate,
        mode_numbers,
        model: BoardModel {
            modes,
            bridge_shapes,
            keybed_shape,
        },
    })
}

/// Driving-point mobility (velocity per force, m/(N·s)) of the board at a
/// point, at `frequency_hz`.
///
/// `shape` holds the mode shape values at the point, for example a row of
/// [`BoardModel::bridge_shapes`]. From the modal equation
/// `M·(ä + 2σ·ȧ + ω_m²·a) = Φ·F`:
///
/// ```text
/// Y(ω) = Σ_m Φ_m² · iω / ( M_m·(ω_m² − ω² + 2i·σ_m·ω) )
/// ```
pub fn point_mobility(modes: &[BoardMode], shape: &[f64], frequency_hz: f64) -> Complex64 {
    let omega = 2.0 * PI * frequency_hz;
    modes
        .iter()
        .zip(shape)
        .map(|(mode, &phi)| {
            let denominator = Complex64::new(
                mode.omega * mode.omega - omega * omega,
                2.0 * mode.decay * omega,
            ) * mode.mass;
            Complex64::new(0.0, omega * phi * phi) / denominator
        })
        .sum()
}

/// The driving-point mobility averaged over the band from `low_hz` to
/// `high_hz`, sampled at `steps` evenly spaced frequencies, m/(N·s).
///
/// Returns `(mean of |Y|, mean of Re Y)`. The reciprocal of the first is a
/// single figure for the impedance a string meets at that point. The second
/// is what sets the power the board takes from the strings; for a large plate
/// it tends to the mobility of the infinite plate, `n(f)/(4·M)` with the
/// modal density `n(f)` and the plate mass `M`.
pub fn mean_mobility(
    modes: &[BoardMode],
    shape: &[f64],
    low_hz: f64,
    high_hz: f64,
    steps: usize,
) -> (f64, f64) {
    let (mut magnitude, mut real) = (0.0, 0.0);
    for n in 0..steps {
        let frequency = low_hz + (high_hz - low_hz) * (n as f64 + 0.5) / steps as f64;
        let mobility = point_mobility(modes, shape, frequency);
        magnitude += mobility.norm();
        real += mobility.re;
    }
    (magnitude / steps as f64, real / steps as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curve::Curve;

    /// An isotropic plate without ribs.
    fn isotropic(e: f64, nu: f64) -> SoundboardConfig {
        SoundboardConfig {
            size_x_m: 1.1,
            size_y_m: 0.8,
            thickness_m: 0.008,
            density_kg_m3: 450.0,
            youngs_along_grain_pa: e,
            youngs_across_grain_pa: e,
            shear_modulus_pa: e / (2.0 * (1.0 + nu)),
            poisson_ratio: nu,
            rib_height_m: 0.0,
            rib_width_m: 0.0,
            max_frequency_hz: 3_000.0,
            ..SoundboardConfig::default()
        }
    }

    #[test]
    fn isotropic_plate_has_the_textbook_frequencies() {
        let (e, nu) = (9.0e9, 0.3);
        let config = isotropic(e, nu);
        let board = build_soundboard(&config).unwrap();
        let h = config.thickness_m;
        let d = e * h.powi(3) / (12.0 * (1.0 - nu * nu));
        assert!((board.plate.d_x / d - 1.0).abs() < 1e-12);
        assert!((board.plate.d_y / d - 1.0).abs() < 1e-12);
        assert!((board.plate.d_xy / d - 1.0).abs() < 1e-12);
        let wave = (d / (config.density_kg_m3 * h)).sqrt();
        assert!(board.model.modes.len() > 50);
        let mut worst: f64 = 0.0;
        for (mode, &(i, j)) in board.model.modes.iter().zip(&board.mode_numbers) {
            let expected = PI
                * PI
                * ((f64::from(i) / config.size_x_m).powi(2)
                    + (f64::from(j) / config.size_y_m).powi(2))
                * wave;
            assert!(
                (mode.omega / expected - 1.0).abs() < 1e-12,
                "mode ({i}, {j})"
            );
            worst = worst.max((mode.omega / expected - 1.0).abs());
        }
        println!(
            "isotropic plate: {} modes, largest relative frequency error {worst:.1e}",
            board.model.modes.len()
        );
        // The fundamental by hand: D = 9·10⁹ · 5.12·10⁻⁷ / (12 · 0.91) = 421.978 N·m,
        // ρh = 3.6 kg/m², √(D/ρh) = 10.8267 m²/s,
        // f₁₁ = (π/2)·(1/1.21 + 1/0.64)·10.8267 = 40.627 Hz.
        assert_eq!(board.mode_numbers[0], (1, 1));
        let f11 = board.model.modes[0].omega / (2.0 * PI);
        assert!((f11 - 40.627).abs() < 0.01, "f11 = {f11}");
    }

    #[test]
    fn orthotropic_stiffnesses_enter_the_right_directions() {
        // No ribs: x is across the grain (soft), y along it (stiff).
        let config = SoundboardConfig {
            rib_height_m: 0.0,
            ..SoundboardConfig::default()
        };
        let plate = Plate::from_config(&config);
        let h3_12 = config.thickness_m.powi(3) / 12.0;
        let nu_rl =
            config.poisson_ratio * config.youngs_across_grain_pa / config.youngs_along_grain_pa;
        let reduction = 1.0 - config.poisson_ratio * nu_rl;
        assert!((plate.d_y - config.youngs_along_grain_pa * h3_12 / reduction).abs() < 1e-9);
        assert!((plate.d_x - config.youngs_across_grain_pa * h3_12 / reduction).abs() < 1e-9);
        let h = nu_rl * plate.d_y + 2.0 * config.shear_modulus_pa * h3_12;
        assert!((plate.d_xy - h).abs() < 1e-9);
        assert!(plate.d_y > 5.0 * plate.d_x);
        assert!((plate.mass_per_area - config.density_kg_m3 * config.thickness_m).abs() < 1e-12);

        // A mode with many half-waves along the stiff direction is higher.
        assert!(plate.mode_frequency(1, 3) > plate.mode_frequency(3, 1));
        // The general formula, written out for one mode.
        let (i, j) = (2.0, 3.0);
        let (lx, ly) = (config.size_x_m, config.size_y_m);
        let omega2 = PI.powi(4) / plate.mass_per_area
            * (plate.d_x * (i / lx).powi(4)
                + 2.0 * plate.d_xy * (i / lx).powi(2) * (j / ly).powi(2)
                + plate.d_y * (j / ly).powi(4));
        assert!((plate.mode_omega(2, 3) / omega2.sqrt() - 1.0).abs() < 1e-12);
    }

    /// The smeared rib stiffness against a direct numerical integration of
    /// `E(z)·(z − z₀)²` over the T-section of one rib and its strip of plate.
    #[test]
    fn rib_stiffness_is_that_of_the_t_section() {
        let config = SoundboardConfig {
            thickness_m: 0.008,
            rib_height_m: 0.022,
            rib_width_m: 0.028,
            rib_spacing_m: 0.13,
            ..SoundboardConfig::default()
        };
        let plate = Plate::from_config(&config);
        let nu_rl =
            config.poisson_ratio * config.youngs_across_grain_pa / config.youngs_along_grain_pa;
        let e_plate = config.youngs_across_grain_pa / (1.0 - config.poisson_ratio * nu_rl);
        let e_rib = config.youngs_along_grain_pa;
        let (h, h_rib) = (config.thickness_m, config.rib_height_m);
        // E·width as a function of depth z below the top face of the plate.
        let stiffness_per_depth = |z: f64| {
            if z < h {
                e_plate * config.rib_spacing_m
            } else {
                e_rib * config.rib_width_m
            }
        };
        let steps = 300_000;
        let dz = (h + h_rib) / steps as f64;
        let depths = || (0..steps).map(|n| (n as f64 + 0.5) * dz);
        let axial: f64 = depths().map(|z| stiffness_per_depth(z) * dz).sum();
        let first: f64 = depths().map(|z| stiffness_per_depth(z) * z * dz).sum();
        let neutral = first / axial;
        let bending: f64 = depths()
            .map(|z| stiffness_per_depth(z) * (z - neutral).powi(2) * dz)
            .sum();
        let expected = bending / config.rib_spacing_m;
        println!(
            "T-section: D_x = {:.2} N·m, by integration {expected:.2} N·m",
            plate.d_x
        );
        assert!(
            (plate.d_x / expected - 1.0).abs() < 1e-6,
            "{} vs {expected}",
            plate.d_x
        );
        // Ribs dominate the stiffness across the grain.
        assert!(plate.d_x > 20.0 * e_plate * h.powi(3) / 12.0);
        let ribs = config.density_kg_m3 * config.rib_width_m * h_rib / config.rib_spacing_m;
        assert!((plate.mass_per_area - config.density_kg_m3 * h - ribs).abs() < 1e-12);
    }

    #[test]
    fn modal_mass_is_the_integral_of_the_squared_shape() {
        let board = build_soundboard(&SoundboardConfig::default()).unwrap();
        let plate = &board.plate;
        let n = 400;
        let (dx, dy) = (plate.size_x / n as f64, plate.size_y / n as f64);
        for &m in &[0usize, 3, 17] {
            let (i, j) = board.mode_numbers[m];
            let mut integral = 0.0;
            for a in 0..n {
                for b in 0..n {
                    let phi = plate.mode_shape(i, j, (a as f64 + 0.5) * dx, (b as f64 + 0.5) * dy);
                    integral += plate.mass_per_area * phi * phi * dx * dy;
                }
            }
            assert!((board.model.modes[m].mass / integral - 1.0).abs() < 1e-9);
        }
        let expected = plate.mass_per_area * plate.size_x * plate.size_y / 4.0;
        assert!(board.model.modes.iter().all(|m| m.mass == expected));
    }

    #[test]
    fn sampled_mode_shapes_are_orthogonal() {
        let board = build_soundboard(&SoundboardConfig::default()).unwrap();
        let plate = &board.plate;
        let count = 40;
        let n = 96;
        let (dx, dy) = (plate.size_x / n as f64, plate.size_y / n as f64);
        let samples: Vec<Vec<f64>> = board.mode_numbers[..count]
            .iter()
            .map(|&(i, j)| {
                let mut values = Vec::with_capacity(n * n);
                for a in 0..n {
                    for b in 0..n {
                        values.push(plate.mode_shape(
                            i,
                            j,
                            (a as f64 + 0.5) * dx,
                            (b as f64 + 0.5) * dy,
                        ));
                    }
                }
                values
            })
            .collect();
        let norm = plate.size_x * plate.size_y / 4.0;
        let mut worst: f64 = 0.0;
        for a in 0..count {
            for b in 0..=a {
                let product: f64 = samples[a]
                    .iter()
                    .zip(&samples[b])
                    .map(|(p, q)| p * q * dx * dy)
                    .sum();
                let expected = if a == b { norm } else { 0.0 };
                assert!(
                    (product - expected).abs() < 1e-9 * norm,
                    "modes {a} and {b}: {product}"
                );
                worst = worst.max((product - expected).abs() / norm);
            }
        }
        println!("orthogonality of {count} sampled modes: largest deviation {worst:.1e}");
    }

    #[test]
    fn mode_shapes_vanish_on_the_supported_edges() {
        let plate = Plate::from_config(&SoundboardConfig::default());
        for (i, j) in [(1, 1), (2, 5), (7, 3)] {
            for t in [0.0, 0.3, 0.77, 1.0] {
                assert!(plate.mode_shape(i, j, 0.0, t * plate.size_y).abs() < 1e-12);
                assert!(plate.mode_shape(i, j, plate.size_x, t * plate.size_y).abs() < 1e-12);
                assert!(plate.mode_shape(i, j, t * plate.size_x, 0.0).abs() < 1e-12);
                assert!(plate.mode_shape(i, j, t * plate.size_x, plate.size_y).abs() < 1e-12);
            }
        }
        // Unit amplitude at the antinode.
        assert!(
            (plate.mode_shape(1, 1, 0.5 * plate.size_x, 0.5 * plate.size_y) - 1.0).abs() < 1e-15
        );
    }

    #[test]
    fn modes_are_sorted_and_limited() {
        let config = SoundboardConfig {
            max_frequency_hz: 2_000.0,
            ..SoundboardConfig::default()
        };
        let all = build_soundboard(&config).unwrap();
        let plate = &all.plate;
        assert!(all.model.modes.windows(2).all(|w| w[1].omega >= w[0].omega));
        assert!(
            all.model
                .modes
                .iter()
                .all(|m| m.omega <= 2.0 * PI * 2_000.0)
        );
        // Complete: every mode number pair below the limit is present once.
        let mut expected = 0;
        for i in 1..200 {
            for j in 1..200 {
                if plate.mode_frequency(i, j) <= 2_000.0 {
                    expected += 1;
                    assert!(
                        all.mode_numbers.contains(&(i, j)),
                        "mode ({i}, {j}) is missing"
                    );
                }
            }
        }
        assert_eq!(all.model.modes.len(), expected);
        assert_eq!(all.model.bridge_shapes.rows, KEY_COUNT);
        assert_eq!(all.model.bridge_shapes.cols, expected);
        assert_eq!(all.model.keybed_shape.len(), expected);

        // A cap on the number keeps the lowest modes.
        let capped = build_soundboard(&SoundboardConfig {
            max_modes: 25,
            ..config.clone()
        })
        .unwrap();
        assert_eq!(capped.model.modes.len(), 25);
        assert_eq!(capped.model.modes[..], all.model.modes[..25]);
        assert_eq!(capped.mode_numbers[..], all.mode_numbers[..25]);
        assert_eq!(capped.model.bridge_shapes.cols, 25);

        // No mode below the limit is an error, not an empty board.
        let none = SoundboardConfig {
            max_frequency_hz: 0.5 * plate.mode_frequency(1, 1),
            ..config
        };
        assert!(build_soundboard(&none).is_err());
    }

    #[test]
    fn decay_follows_the_loss_factor_curve() {
        let config = SoundboardConfig {
            loss_factor: Curve::linear(&[(100.0, 0.01), (1_000.0, 0.03)]),
            ..SoundboardConfig::default()
        };
        let board = build_soundboard(&config).unwrap();
        for mode in &board.model.modes {
            let eta = config.loss_factor.eval(mode.omega / (2.0 * PI));
            assert!((mode.decay - eta * mode.omega / 2.0).abs() < 1e-9 * mode.decay);
            assert!(mode.decay < mode.omega, "modes are underdamped");
        }
    }

    #[test]
    fn bridge_and_keybed_shapes_are_sampled_at_the_configured_points() {
        let config = SoundboardConfig::default();
        let board = build_soundboard(&config).unwrap();
        let plate = &board.plate;
        for key in [21u8, 40, 41, 60, 108] {
            let x = config.bridge_x.eval_key(key) * config.size_x_m;
            let y = config.bridge_y.eval_key(key) * config.size_y_m;
            let row = board.model.bridge_shapes.row(key_index(key));
            for (m, &(i, j)) in board.mode_numbers.iter().enumerate().step_by(7) {
                let expected = (f64::from(i) * PI * x / config.size_x_m).sin()
                    * (f64::from(j) * PI * y / config.size_y_m).sin()
                    / config.bridge_impedance_factor.sqrt();
                assert!((row[m] - expected).abs() < 1e-12);
            }
        }
        let (x, y) = (
            config.keybed_point[0] * plate.size_x,
            config.keybed_point[1] * plate.size_y,
        );
        for (m, &(i, j)) in board.mode_numbers.iter().enumerate() {
            assert_eq!(board.model.keybed_shape[m], plate.mode_shape(i, j, x, y));
        }
    }

    #[test]
    fn mobility_of_a_single_mode_is_that_of_an_oscillator() {
        let mode = BoardMode {
            omega: 2.0 * PI * 100.0,
            decay: 5.0,
            mass: 2.0,
        };
        let shape = [0.5];
        // At resonance the mobility is real: Φ²/(2·M·σ).
        let at_resonance = point_mobility(&[mode], &shape, 100.0);
        assert!((at_resonance.re - 0.25 / (2.0 * 2.0 * 5.0)).abs() < 1e-12);
        assert!(at_resonance.im.abs() < 1e-12);
        // Far below it is a spring (Y = iω/k), far above a mass (Y = 1/(iωM)).
        let below = point_mobility(&[mode], &shape, 1.0);
        let stiffness = mode.mass * mode.omega * mode.omega / 0.25;
        assert!((below.im / (2.0 * PI / stiffness) - 1.0).abs() < 1e-3);
        let above = point_mobility(&[mode], &shape, 10_000.0);
        let omega = 2.0 * PI * 10_000.0;
        assert!((above.im / (-0.25 / (omega * mode.mass)) - 1.0).abs() < 1e-3);
        assert!(
            below.re > 0.0 && above.re > 0.0,
            "the board only absorbs power"
        );
    }

    /// Number of modes per hertz, averaged from zero up to `limit_hz`.
    fn modal_density(board: &Soundboard, limit_hz: f64) -> f64 {
        let count = board
            .model
            .modes
            .iter()
            .filter(|m| m.omega <= 2.0 * PI * limit_hz)
            .count();
        count as f64 / limit_hz
    }

    #[test]
    fn default_board_meets_the_literature_targets() {
        let config = SoundboardConfig::default();
        let board = build_soundboard(&config).unwrap();
        let modes = &board.model.modes;

        let first = modes[0].omega / (2.0 * PI);
        assert_eq!(board.mode_numbers[0], (1, 1));
        assert!((40.0..=70.0).contains(&first), "first mode at {first} Hz");

        for limit in [1_000.0, 3_000.0, config.max_frequency_hz] {
            let density = modal_density(&board, limit);
            assert!(
                (0.02..=0.1).contains(&density),
                "{density} modes per Hz up to {limit} Hz"
            );
        }
        assert!(modes.len() < config.max_modes, "the mode cap does not bite");
        assert!(modes.last().unwrap().omega <= 2.0 * PI * 10_000.0);

        // Impedance seen by the strings: reciprocal of the mean mobility
        // magnitude between 200 Hz and 2 kHz.
        let mut sum = 0.0;
        let keys = [33u8, 45, 57, 69, 81];
        for key in keys {
            let shape = board.model.bridge_shapes.row(key_index(key));
            let (magnitude, real) = mean_mobility(modes, shape, 200.0, 2_000.0, 4_000);
            let impedance = 1.0 / magnitude;
            assert!(
                (300.0..=3_000.0).contains(&impedance),
                "key {key}: bridge impedance {impedance} kg/s"
            );
            assert!(real > 0.0 && real <= magnitude);
            sum += impedance;
        }
        let mean = sum / keys.len() as f64;
        assert!(
            (500.0..=2_000.0).contains(&mean),
            "mean bridge impedance {mean} kg/s"
        );
    }

    /// Averaged over the plate and over a band holding many modes, the real
    /// part of the mobility of a finite plate is that of the infinite plate,
    /// `n(f)/(4·M)`. This ties the modal masses, the mode count and the
    /// mobility formula together.
    #[test]
    fn mean_real_mobility_is_that_of_the_infinite_plate() {
        let board = build_soundboard(&SoundboardConfig::default()).unwrap();
        let plate = &board.plate;
        let modes = &board.model.modes;
        let (low, high) = (500.0, 3_000.0);
        let in_band = modes
            .iter()
            .filter(|m| (low..=high).contains(&(m.omega / (2.0 * PI))))
            .count();
        let density = in_band as f64 / (high - low);
        let total_mass = plate.mass_per_area * plate.size_x * plate.size_y;
        let expected = density / (4.0 * total_mass);

        // The mean of Φ² over the plate is 1/4 for every mode, so the
        // mobility averaged over all driving points is that of a point where
        // every shape has the value 1/2.
        let shape = vec![0.5; modes.len()];
        let mean = mean_mobility(modes, &shape, low, high, 5_000).1;
        println!(
            "mean Re Y over the plate, {low} to {high} Hz: {mean:.3e} m/(N·s); infinite plate \
             n/(4M) = {expected:.3e} ({in_band} modes, {total_mass:.1} kg)"
        );
        assert!((mean / expected - 1.0).abs() < 0.1, "{mean} vs {expected}");
    }
}
