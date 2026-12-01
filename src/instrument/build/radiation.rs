//! Radiation (DESIGN.md 5.6): how board motion becomes directional point
//! sources for the room.
//!
//! The board is cut into `panels_x × panels_y` panels. Each panel is a point
//! source at its centre that sends a different signal into each of a set of
//! directions. For a panel, a unit direction `d` above the board and a board
//! mode `m` with wavenumber `k = ω_m/c` in air,
//!
//! ```text
//! D_m(d) = ∫∫_panel Φ_m(x,y) · exp( i·k·(d_x·(x − x_c) + d_y·(y − y_c)) ) dx dy
//!
//! accel_weight    =  (ρ₀/2π)·Re D_m
//! velocity_weight = −(ρ₀/2π)·ω_m·Im D_m
//! ```
//!
//! This is the far field of the Rayleigh integral of a baffled plate,
//! `p·r = (ρ₀/2π)·∫∫ ẅ(x, t − r/c + d·(x − x_c)/c) dS`, with the advance
//! `d·(x − x_c)/c` of each surface element turned into a phase at the mode's
//! own frequency: for `a(t) = Re A·e^{iωt}` the advanced acceleration is
//! `Re(D)·ä − ω·Im(D)·ȧ`.
//!
//! The mode shapes are products of sines, so the integral factors into one
//! integral along x and one along y, each with the closed form
//!
//! ```text
//! ∫ sin(a·x)·e^{iκ(x − x_c)} dx  over a strip of width w centred at x_c
//!   = (w/2)·[ sin(a·x_c)·(s₊ + s₋) − i·cos(a·x_c)·(s₊ − s₋) ],
//!   s± = sinc((κ ± a)·w/2),   sinc(z) = sin(z)/z
//! ```
//!
//! Written with `sinc`, the case `κ = ±a` (the trace of the sound wave along
//! the board matches the mode's wavelength) needs no special treatment.

use std::f64::consts::PI;

use rustfft::num_complex::Complex64;

use crate::config::RadiationConfig;
use crate::stage::{Matrix, RadiationModel, SourceDescriptor};

use super::sinc;
use super::soundboard::{Plate, Soundboard};

/// Unit vectors spread evenly over the hemisphere `z > 0`.
///
/// The points lie on a Fibonacci spiral: heights `z = 1 − (n + ½)/count`
/// (equal steps in height are equal areas on a sphere) and azimuths advancing
/// by the golden angle. A single direction points straight up.
pub fn hemisphere_directions(count: usize) -> Vec<[f64; 3]> {
    if count == 1 {
        return vec![[0.0, 0.0, 1.0]];
    }
    let golden_angle = PI * (3.0 - 5f64.sqrt());
    (0..count)
        .map(|n| {
            let z = 1.0 - (n as f64 + 0.5) / count as f64;
            let radius = (1.0 - z * z).sqrt();
            let azimuth = golden_angle * n as f64;
            [radius * azimuth.cos(), radius * azimuth.sin(), z]
        })
        .collect()
}

/// A rectangular piece of the board, in plate coordinates (origin at a
/// corner of the board), m.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanelRect {
    /// Edge towards the bass.
    pub x0: f64,
    /// Edge towards the treble.
    pub x1: f64,
    /// Edge towards the player.
    pub y0: f64,
    /// Edge away from the player.
    pub y1: f64,
}

impl PanelRect {
    /// Centre of the panel, plate coordinates.
    pub fn centre(&self) -> [f64; 2] {
        [0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1)]
    }
}

/// Cut a board of the given size into `panels_x × panels_y` equal panels.
/// Panel `py·panels_x + px` is column `px` along x and row `py` along y.
pub fn panel_rects(size_x: f64, size_y: f64, panels_x: usize, panels_y: usize) -> Vec<PanelRect> {
    let (wx, wy) = (size_x / panels_x as f64, size_y / panels_y as f64);
    (0..panels_y)
        .flat_map(|py| {
            (0..panels_x).map(move |px| PanelRect {
                x0: px as f64 * wx,
                x1: (px + 1) as f64 * wx,
                y0: py as f64 * wy,
                y1: (py + 1) as f64 * wy,
            })
        })
        .collect()
}

/// `∫ sin(a·x)·exp(i·κ·(x − x_c)) dx` over `[x_c − w/2, x_c + w/2]`.
fn strip_integral(a: f64, kappa: f64, centre: f64, width: f64) -> Complex64 {
    let plus = sinc(0.5 * (kappa + a) * width);
    let minus = sinc(0.5 * (kappa - a) * width);
    Complex64::new(
        (a * centre).sin() * (plus + minus),
        -(a * centre).cos() * (plus - minus),
    ) * (0.5 * width)
}

/// The directivity integral `D_m(d)` of mode `(i, j)` of `plate` over one
/// panel, for the air wavenumber `wavenumber` (rad/m) and the unit direction
/// `direction`, m². Only the components of the direction in the plane of the
/// board enter, so a direction and its mirror image below the board give the
/// same value.
pub fn panel_directivity(
    plate: &Plate,
    (i, j): (u32, u32),
    panel: &PanelRect,
    wavenumber: f64,
    direction: [f64; 3],
) -> Complex64 {
    let [xc, yc] = panel.centre();
    let along_x = strip_integral(
        f64::from(i) * PI / plate.size_x,
        wavenumber * direction[0],
        xc,
        panel.x1 - panel.x0,
    );
    let along_y = strip_integral(
        f64::from(j) * PI / plate.size_y,
        wavenumber * direction[1],
        yc,
        panel.y1 - panel.y0,
    );
    along_x * along_y
}

/// Build the sources and their weights.
///
/// Sources are ordered by panel; within a panel come the directions above
/// the board, then (unless `underside_gain` is zero) their mirror images
/// below it, whose weights are those above multiplied by `underside_gain`.
/// Positions are in the instrument frame (origin at the centre of the board).
pub fn build_radiation(
    config: &RadiationConfig,
    board: &Soundboard,
    sound_speed: f64,
    air_density: f64,
) -> RadiationModel {
    let plate = &board.plate;
    let panels = panel_rects(plate.size_x, plate.size_y, config.panels_x, config.panels_y);
    let above = hemisphere_directions(config.directions_per_hemisphere);
    let below = config.underside_gain != 0.0;
    let per_panel = above.len() * if below { 2 } else { 1 };
    let mode_count = board.model.modes.len();
    let source_count = panels.len() * per_panel;

    let mut sources = Vec::with_capacity(source_count);
    let mut accel_weights = Matrix::zeros(source_count, mode_count);
    let mut velocity_weights = Matrix::zeros(source_count, mode_count);
    let scale = air_density / (2.0 * PI);

    for (panel_index, panel) in panels.iter().enumerate() {
        let [xc, yc] = panel.centre();
        let position = [xc - 0.5 * plate.size_x, yc - 0.5 * plate.size_y, 0.0];
        for (n, &direction) in above.iter().enumerate() {
            let upper = panel_index * per_panel + n;
            for (m, (mode, &numbers)) in board
                .model
                .modes
                .iter()
                .zip(&board.mode_numbers)
                .enumerate()
            {
                let d =
                    panel_directivity(plate, numbers, panel, mode.omega / sound_speed, direction);
                accel_weights.set(upper, m, scale * d.re);
                velocity_weights.set(upper, m, -scale * mode.omega * d.im);
            }
        }
        for &direction in &above {
            sources.push(SourceDescriptor {
                panel: panel_index,
                position,
                direction,
            });
        }
        if below {
            for (n, &[dx, dy, dz]) in above.iter().enumerate() {
                let upper = panel_index * per_panel + n;
                let lower = upper + above.len();
                for m in 0..mode_count {
                    let accel = config.underside_gain * accel_weights.get(upper, m);
                    let velocity = config.underside_gain * velocity_weights.get(upper, m);
                    accel_weights.set(lower, m, accel);
                    velocity_weights.set(lower, m, velocity);
                }
                sources.push(SourceDescriptor {
                    panel: panel_index,
                    position,
                    direction: [dx, dy, -dz],
                });
            }
        }
    }

    RadiationModel {
        sources,
        accel_weights,
        velocity_weights,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SoundboardConfig;
    use crate::instrument::build::soundboard::build_soundboard;

    fn unit(v: [f64; 3]) -> [f64; 3] {
        let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / norm, v[1] / norm, v[2] / norm]
    }

    fn test_plate() -> Plate {
        Plate {
            size_x: 1.4,
            size_y: 1.1,
            d_x: 2000.0,
            d_y: 800.0,
            d_xy: 150.0,
            mass_per_area: 6.0,
        }
    }

    /// Nodes and weights of the 8-point Gauss-Legendre rule on [−1, 1]
    /// (positive half; the rule is symmetric).
    const GAUSS_NODES: [f64; 4] = [
        0.183_434_642_495_649_8,
        0.525_532_409_916_329,
        0.796_666_477_413_626_7,
        0.960_289_856_497_536_3,
    ];
    const GAUSS_WEIGHTS: [f64; 4] = [
        0.362_683_783_378_362,
        0.313_706_645_877_887_3,
        0.222_381_034_453_374_5,
        0.101_228_536_290_376_3,
    ];

    /// Quadrature points and weights on `[a, b]`: the interval is cut into
    /// `cells` pieces with an 8-point Gauss-Legendre rule on each.
    fn quadrature_points(a: f64, b: f64, cells: usize) -> Vec<(f64, f64)> {
        let width = (b - a) / cells as f64;
        let mut points = Vec::with_capacity(8 * cells);
        for cell in 0..cells {
            let middle = a + (cell as f64 + 0.5) * width;
            for (node, weight) in GAUSS_NODES.iter().zip(GAUSS_WEIGHTS) {
                for sign in [-1.0, 1.0] {
                    points.push((middle + sign * 0.5 * width * node, 0.5 * width * weight));
                }
            }
        }
        points
    }

    /// The directivity integral by brute force: the integrand of the
    /// definition, evaluated on a two-dimensional grid of 192 × 192 points.
    fn directivity_by_quadrature(
        plate: &Plate,
        (i, j): (u32, u32),
        panel: &PanelRect,
        wavenumber: f64,
        direction: [f64; 3],
    ) -> Complex64 {
        let [xc, yc] = panel.centre();
        let xs = quadrature_points(panel.x0, panel.x1, 24);
        let ys = quadrature_points(panel.y0, panel.y1, 24);
        let mut sum = Complex64::new(0.0, 0.0);
        for &(x, wx) in &xs {
            for &(y, wy) in &ys {
                let phase = wavenumber * (direction[0] * (x - xc) + direction[1] * (y - yc));
                sum += Complex64::from_polar(wx * wy * plate.mode_shape(i, j, x, y), phase);
            }
        }
        sum
    }

    #[test]
    fn the_quadrature_rule_integrates_known_functions() {
        let integral = |f: &dyn Fn(f64) -> f64, a: f64, b: f64| -> f64 {
            quadrature_points(a, b, 3)
                .iter()
                .map(|&(x, w)| w * f(x))
                .sum()
        };
        assert!((integral(&|x| x.powi(14), -1.0, 1.0) - 2.0 / 15.0).abs() < 1e-14);
        assert!((integral(&|x| x.sin(), 0.0, PI) - 2.0).abs() < 1e-14);
        assert!(
            (integral(&|x| (3.0 * x).cos(), 0.2, 1.7) - (5.1f64.sin() - 0.6f64.sin()) / 3.0).abs()
                < 1e-14
        );
    }

    #[test]
    fn closed_form_matches_quadrature() {
        let plate = test_plate();
        let whole = panel_rects(plate.size_x, plate.size_y, 1, 1)[0];
        let halves = panel_rects(plate.size_x, plate.size_y, 2, 1);
        let quarters = panel_rects(plate.size_x, plate.size_y, 2, 2);
        let odd = PanelRect {
            x0: 0.23,
            x1: 0.71,
            y0: 0.4,
            y1: 1.03,
        };
        let panels = [whole, halves[0], halves[1], quarters[2], odd];
        let directions = [
            [0.0, 0.0, 1.0],
            unit([1.0, 0.0, 0.02]),
            unit([-0.3, 0.8, 0.5]),
            unit([0.6, -0.5, 0.3]),
        ];
        let modes = [(1, 1), (2, 1), (1, 2), (3, 2), (5, 4), (8, 3)];
        let mut checked = 0;
        let mut worst: f64 = 0.0;
        for &mode in &modes {
            for panel in &panels {
                for &direction in &directions {
                    for wavenumber in [0.0, 0.9, 7.3, 31.0] {
                        let exact = panel_directivity(&plate, mode, panel, wavenumber, direction);
                        let numeric =
                            directivity_by_quadrature(&plate, mode, panel, wavenumber, direction);
                        assert!(
                            (exact - numeric).norm() < 1e-8,
                            "mode {mode:?}, k = {wavenumber}, d = {direction:?}: {exact} vs {numeric}"
                        );
                        worst = worst.max((exact - numeric).norm());
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 6 * 5 * 4 * 4);
        println!("closed form against quadrature, {checked} cases: largest error {worst:.1e} m²");
    }

    /// When the trace wavenumber of the sound along the board equals the
    /// mode's wavenumber, the textbook primitive `e^{i(κ±a)x}/(κ±a)` divides
    /// by zero; the closed form used here stays finite and correct.
    #[test]
    fn closed_form_is_correct_at_and_near_the_singular_case() {
        let plate = test_plate();
        let panels = [
            panel_rects(plate.size_x, plate.size_y, 1, 1)[0],
            panel_rects(plate.size_x, plate.size_y, 2, 1)[1],
        ];
        let mut worst: f64 = 0.0;
        for &(i, j) in &[(3u32, 1u32), (2, 4), (6, 5)] {
            let a = f64::from(i) * PI / plate.size_x;
            let b = f64::from(j) * PI / plate.size_y;
            for relative in [0.0, 1e-12, -1e-9, 1e-6, 1e-4, -1e-3, 1e-2] {
                for panel in &panels {
                    // κ_x = ±a·(1 + relative) with the wave travelling along x.
                    let wavenumber = 2.0 * a;
                    for sign in [1.0, -1.0] {
                        let dx: f64 = sign * 0.5 * (1.0 + relative);
                        let direction = [dx, 0.0, (1.0 - dx * dx).sqrt()];
                        let exact = panel_directivity(&plate, (i, j), panel, wavenumber, direction);
                        let numeric =
                            directivity_by_quadrature(&plate, (i, j), panel, wavenumber, direction);
                        assert!(exact.re.is_finite() && exact.im.is_finite());
                        assert!((exact - numeric).norm() < 1e-8, "mode ({i}, {j}) along x");
                        worst = worst.max((exact - numeric).norm());
                    }
                    // Both components matched at once.
                    let wavenumber = (a * a + b * b).sqrt() * (1.0 + relative) / 0.8;
                    let direction = [0.8 * a / a.hypot(b), 0.8 * b / a.hypot(b), 0.6];
                    let exact = panel_directivity(&plate, (i, j), panel, wavenumber, direction);
                    let numeric =
                        directivity_by_quadrature(&plate, (i, j), panel, wavenumber, direction);
                    assert!(
                        (exact - numeric).norm() < 1e-8,
                        "mode ({i}, {j}) along both"
                    );
                    worst = worst.max((exact - numeric).norm());
                }
            }
        }
        println!("closed form at and near the singular case: largest error {worst:.1e} m²");
        // At the match over the whole board the integral is known by hand:
        // ∫₀ᴸ sin(ax)·e^{ia(x − L/2)} dx = e^{−iaL/2}·iL/2 for a = iπ/L, and
        // the y factor for d_y = 0 is 2·Ly/(jπ) for odd j.
        let (i, j) = (3u32, 1u32);
        let a = f64::from(i) * PI / plate.size_x;
        let direction = [0.5, 0.0, 0.75f64.sqrt()];
        let whole = panel_rects(plate.size_x, plate.size_y, 1, 1)[0];
        let exact = panel_directivity(&plate, (i, j), &whole, 2.0 * a, direction);
        let by_hand = Complex64::from_polar(0.5 * plate.size_x, -0.5 * a * plate.size_x)
            * Complex64::new(0.0, 1.0)
            * (2.0 * plate.size_y / PI);
        assert!((exact - by_hand).norm() < 1e-12, "{exact} vs {by_hand}");
    }

    #[test]
    fn panels_add_up_to_the_whole_board() {
        let plate = test_plate();
        let whole = panel_rects(plate.size_x, plate.size_y, 1, 1)[0];
        let [wx, wy] = whole.centre();
        for (nx, ny) in [(2, 1), (3, 2)] {
            let panels = panel_rects(plate.size_x, plate.size_y, nx, ny);
            assert_eq!(panels.len(), nx * ny);
            for &mode in &[(1u32, 1u32), (2, 1), (4, 3), (7, 2)] {
                for &direction in &[
                    [0.0, 0.0, 1.0],
                    unit([0.7, 0.2, 0.4]),
                    unit([-0.5, -0.6, 0.1]),
                ] {
                    for wavenumber in [0.5, 4.0, 25.0] {
                        let total = panel_directivity(&plate, mode, &whole, wavenumber, direction);
                        // Each panel's phase refers to its own centre; shift
                        // it to the centre of the board before adding.
                        let sum: Complex64 = panels
                            .iter()
                            .map(|panel| {
                                let [xc, yc] = panel.centre();
                                let shift = wavenumber
                                    * (direction[0] * (xc - wx) + direction[1] * (yc - wy));
                                panel_directivity(&plate, mode, panel, wavenumber, direction)
                                    * Complex64::from_polar(1.0, shift)
                            })
                            .sum();
                        assert!((total - sum).norm() < 1e-12, "mode {mode:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn antisymmetric_modes_radiate_nothing_straight_up() {
        let plate = test_plate();
        let whole = panel_rects(plate.size_x, plate.size_y, 1, 1)[0];
        let up = [0.0, 0.0, 1.0];
        let reference = panel_directivity(&plate, (1, 1), &whole, 3.0, up).norm();
        // Straight up, (1,1) gives the volume displacement 4·Lx·Ly/π².
        assert!((reference - 4.0 * plate.size_x * plate.size_y / (PI * PI)).abs() < 1e-12);
        for mode in [(2, 1), (1, 2), (2, 2), (4, 3), (3, 6)] {
            let d = panel_directivity(&plate, mode, &whole, 3.0, up);
            assert!(d.norm() < 1e-12 * reference, "mode {mode:?}: {d}");
        }
        // Modes that are symmetric both ways do radiate upwards.
        let d = panel_directivity(&plate, (3, 1), &whole, 3.0, up);
        assert!((d.norm() / reference - 1.0 / 3.0).abs() < 1e-12);

        // The same through the weights of a whole-board source that points
        // straight up: only modes with odd numbers both ways have any.
        let board = build_soundboard(&SoundboardConfig {
            max_frequency_hz: 1_500.0,
            ..SoundboardConfig::default()
        })
        .unwrap();
        let config = RadiationConfig {
            panels_x: 1,
            panels_y: 1,
            directions_per_hemisphere: 1,
            underside_gain: 0.0,
        };
        let model = build_radiation(&config, &board, 343.0, 1.2);
        assert_eq!(model.sources.len(), 1);
        assert_eq!(model.sources[0].direction, up);
        let largest = model.accel_weights.get(0, 0).abs();
        let (mut silent, mut sounding) = (0, 0);
        for (m, &(i, j)) in board.mode_numbers.iter().enumerate() {
            let accel = model.accel_weights.get(0, m).abs();
            let velocity = model.velocity_weights.get(0, m).abs() / board.model.modes[m].omega;
            assert!(velocity < 1e-12 * largest, "no phase shift straight up");
            if i % 2 == 0 || j % 2 == 0 {
                assert!(accel < 1e-12 * largest, "mode ({i}, {j})");
                silent += 1;
            } else {
                let expected = largest / f64::from(i * j);
                assert!((accel / expected - 1.0).abs() < 1e-9, "mode ({i}, {j})");
                sounding += 1;
            }
        }
        assert!(silent > 20 && sounding > 10);
    }

    /// The weights of the two halves of a board, turned back into complex
    /// directivities and shifted to the centre of the board, add up to the
    /// weights of the undivided board.
    #[test]
    fn weights_of_a_split_board_add_up_to_the_whole() {
        let board = build_soundboard(&SoundboardConfig {
            max_frequency_hz: 3_000.0,
            ..SoundboardConfig::default()
        })
        .unwrap();
        let (c, rho) = (343.0, 1.2);
        let build = |panels_x| {
            let config = RadiationConfig {
                panels_x,
                panels_y: 1,
                directions_per_hemisphere: 5,
                underside_gain: -1.0,
            };
            build_radiation(&config, &board, c, rho)
        };
        let (whole, split) = (build(1), build(2));
        assert_eq!(whole.sources.len(), 10);
        assert_eq!(split.sources.len(), 20);
        // accel = (ρ₀/2π)·Re D and velocity = −(ρ₀/2π)·ω·Im D, inverted.
        let directivity = |model: &RadiationModel, source: usize, mode: usize| {
            let omega = board.model.modes[mode].omega;
            Complex64::new(
                model.accel_weights.get(source, mode),
                -model.velocity_weights.get(source, mode) / omega,
            ) * (2.0 * PI / rho)
        };
        let scale = board.plate.size_x * board.plate.size_y;
        for n in 0..10 {
            let direction = whole.sources[n].direction;
            assert_eq!(split.sources[n].direction, direction);
            assert_eq!(split.sources[10 + n].direction, direction);
            for (m, mode) in board.model.modes.iter().enumerate() {
                let k = mode.omega / c;
                let sum: Complex64 = [n, 10 + n]
                    .iter()
                    .map(|&s| {
                        let offset = split.sources[s].position[0] - whole.sources[n].position[0];
                        directivity(&split, s, m)
                            * Complex64::from_polar(1.0, k * direction[0] * offset)
                    })
                    .sum();
                let total = directivity(&whole, n, m);
                assert!((sum - total).norm() < 1e-12 * scale, "source {n}, mode {m}");
            }
        }
    }

    #[test]
    fn hemisphere_directions_are_unit_vectors_above_the_board() {
        for count in [1usize, 2, 6, 7, 40] {
            let directions = hemisphere_directions(count);
            assert_eq!(directions.len(), count);
            for d in &directions {
                let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                assert!((norm - 1.0).abs() < 1e-14);
                assert!(d[2] > 0.0);
            }
            // All different, and balanced around the vertical axis.
            for a in 0..count {
                for b in 0..a {
                    let dot: f64 = (0..3).map(|c| directions[a][c] * directions[b][c]).sum();
                    assert!(dot < 0.999);
                }
            }
            let mean_z = directions.iter().map(|d| d[2]).sum::<f64>() / count as f64;
            if count > 1 {
                assert!((mean_z - 0.5).abs() < 1e-12, "equal-area spacing in height");
            }
        }
        assert_eq!(hemisphere_directions(1), vec![[0.0, 0.0, 1.0]]);
        let many = hemisphere_directions(400);
        let mean_x = many.iter().map(|d| d[0]).sum::<f64>() / 400.0;
        let mean_y = many.iter().map(|d| d[1]).sum::<f64>() / 400.0;
        assert!(mean_x.abs() < 0.01 && mean_y.abs() < 0.01);
    }

    fn radiation(config: &RadiationConfig, board: &Soundboard) -> RadiationModel {
        build_radiation(config, board, 343.0, 1.2)
    }

    #[test]
    fn source_layout_follows_the_config() {
        let board = build_soundboard(&SoundboardConfig {
            max_frequency_hz: 1_500.0,
            ..SoundboardConfig::default()
        })
        .unwrap();
        let modes = board.model.modes.len();
        let config = RadiationConfig {
            panels_x: 3,
            panels_y: 2,
            directions_per_hemisphere: 5,
            underside_gain: -1.0,
        };
        let model = radiation(&config, &board);
        assert_eq!(model.sources.len(), 3 * 2 * 5 * 2);
        for matrix in [&model.accel_weights, &model.velocity_weights] {
            assert_eq!((matrix.rows, matrix.cols), (60, modes));
            assert_eq!(matrix.data.len(), 60 * modes);
        }
        let (lx, ly) = (board.plate.size_x, board.plate.size_y);
        for (s, source) in model.sources.iter().enumerate() {
            assert_eq!(source.panel, s / 10);
            let (px, py) = (source.panel % 3, source.panel / 3);
            let expected = [
                (px as f64 + 0.5) * lx / 3.0 - 0.5 * lx,
                (py as f64 + 0.5) * ly / 2.0 - 0.5 * ly,
                0.0,
            ];
            for (got, wanted) in source.position.iter().zip(expected) {
                assert!((got - wanted).abs() < 1e-12);
            }
            let d = source.direction;
            assert!(((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() - 1.0).abs() < 1e-14);
            // First the upper hemisphere, then its mirror image.
            assert_eq!(d[2] > 0.0, s % 10 < 5);
            if s % 10 >= 5 {
                let twin = model.sources[s - 5].direction;
                assert_eq!([d[0], d[1], d[2]], [twin[0], twin[1], -twin[2]]);
            }
        }
        // Panel centres average to the board centre, the frame's origin.
        for c in 0..2 {
            let mean = model.sources.iter().map(|s| s.position[c]).sum::<f64>() / 60.0;
            assert!(mean.abs() < 1e-12);
        }
    }

    #[test]
    fn underside_gain_scales_the_lower_hemisphere() {
        let board = build_soundboard(&SoundboardConfig {
            max_frequency_hz: 1_500.0,
            ..SoundboardConfig::default()
        })
        .unwrap();
        let modes = board.model.modes.len();
        for gain in [-1.0, -0.4, 0.5] {
            let config = RadiationConfig {
                panels_x: 2,
                panels_y: 1,
                directions_per_hemisphere: 4,
                underside_gain: gain,
            };
            let model = radiation(&config, &board);
            assert_eq!(model.sources.len(), 16);
            for s in (0..16).filter(|s| s % 8 < 4) {
                for m in 0..modes {
                    let upper = model.accel_weights.get(s, m);
                    assert_eq!(model.accel_weights.get(s + 4, m), gain * upper);
                    let upper = model.velocity_weights.get(s, m);
                    assert_eq!(model.velocity_weights.get(s + 4, m), gain * upper);
                }
            }
        }
        // A baffled board has no sources underneath at all.
        let config = RadiationConfig {
            panels_x: 2,
            panels_y: 1,
            directions_per_hemisphere: 4,
            underside_gain: 0.0,
        };
        let model = radiation(&config, &board);
        assert_eq!(model.sources.len(), 8);
        assert_eq!(model.accel_weights.rows, 8);
        assert_eq!(model.velocity_weights.rows, 8);
        assert!(model.sources.iter().all(|s| s.direction[2] > 0.0));
    }

    #[test]
    fn weights_are_the_scaled_directivity() {
        let board = build_soundboard(&SoundboardConfig {
            max_frequency_hz: 2_500.0,
            ..SoundboardConfig::default()
        })
        .unwrap();
        let config = RadiationConfig {
            panels_x: 2,
            panels_y: 2,
            directions_per_hemisphere: 3,
            underside_gain: 0.0,
        };
        let (c, rho) = (340.0, 1.25);
        let model = build_radiation(&config, &board, c, rho);
        let panels = panel_rects(board.plate.size_x, board.plate.size_y, 2, 2);
        for (s, source) in model.sources.iter().enumerate() {
            for (m, mode) in board.model.modes.iter().enumerate().step_by(5) {
                let d = directivity_by_quadrature(
                    &board.plate,
                    board.mode_numbers[m],
                    &panels[source.panel],
                    mode.omega / c,
                    source.direction,
                );
                let accel = rho / (2.0 * PI) * d.re;
                let velocity = -rho / (2.0 * PI) * mode.omega * d.im;
                assert!((model.accel_weights.get(s, m) - accel).abs() < 1e-8);
                assert!((model.velocity_weights.get(s, m) - velocity).abs() < 1e-8 * mode.omega);
            }
        }
    }

    /// A board much smaller than the wavelength of its first mode is a
    /// monopole: the same signal in every direction above the board, the
    /// opposite sign below a free plate, and the strength set by the volume
    /// acceleration, `p·r = ρ₀·Q̈/(2π)` with `Q = a·4·Lx·Ly/π²`.
    #[test]
    fn first_mode_at_low_frequency_is_a_monopole() {
        // A limp sheet: bending waves far slower than sound, so the first
        // mode lies at a fraction of a hertz.
        let board = build_soundboard(&SoundboardConfig {
            youngs_along_grain_pa: 1.0e6,
            youngs_across_grain_pa: 1.0e6,
            shear_modulus_pa: 4.0e5,
            rib_height_m: 0.0,
            max_frequency_hz: 3.0,
            ..SoundboardConfig::default()
        })
        .unwrap();
        assert_eq!(board.mode_numbers[0], (1, 1));
        let (c, rho) = (343.0, 1.2);
        let k = board.model.modes[0].omega / c;
        assert!(
            k * board.plate.size_x < 0.05,
            "the board is acoustically small"
        );

        let config = RadiationConfig {
            panels_x: 1,
            panels_y: 1,
            directions_per_hemisphere: 12,
            underside_gain: -1.0,
        };
        let model = build_radiation(&config, &board, c, rho);
        let volume = 4.0 * board.plate.size_x * board.plate.size_y / (PI * PI);
        let monopole = rho / (2.0 * PI) * volume;
        let mut worst: f64 = 0.0;
        for (s, source) in model.sources.iter().enumerate() {
            let weight = model.accel_weights.get(s, 0);
            let expected = if source.direction[2] > 0.0 {
                monopole
            } else {
                -monopole
            };
            assert!(
                (weight / expected - 1.0).abs() < 1e-3,
                "direction {:?}: {weight} vs {expected}",
                source.direction
            );
            worst = worst.max((weight / expected - 1.0).abs());
            // The quadrature part is small: it is a pure phase correction.
            let velocity = model.velocity_weights.get(s, 0) / board.model.modes[0].omega;
            assert!(velocity.abs() < 1e-9 * monopole.abs() + 1e-15);
        }

        println!(
            "monopole: k·Lx = {:.4}, weights within {worst:.1e} of ρ₀·V/(2π) in all {} directions",
            k * board.plate.size_x,
            model.sources.len()
        );

        // Split in two, each half radiates half the volume velocity.
        let split = build_radiation(
            &RadiationConfig {
                panels_x: 2,
                ..config
            },
            &board,
            c,
            rho,
        );
        for s in 0..split.sources.len() {
            let weight = split.accel_weights.get(s, 0).abs();
            assert!((weight / (0.5 * monopole) - 1.0).abs() < 0.01);
        }
    }
}
