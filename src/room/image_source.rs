//! Specular reflections in the box by the image-source method.
//!
//! Mirroring the source in a wall gives a virtual source whose direct sound
//! is the reflection off that wall; mirroring again gives the higher orders.
//! In a box the images form a lattice. Along one axis of length `L`, with the
//! source at `s`, image number `m` (any integer, 0 being the source itself)
//! sits at
//!
//! ```text
//! m even:  m·L + s          m odd:  (m + 1)·L − s
//! ```
//!
//! and its path has bounced `|m|` times off the two walls of that axis,
//! alternately, starting with the far wall for `m > 0` and the near wall for
//! `m < 0`. The reflection order of an image is `|m_x| + |m_y| + |m_z|`. Every
//! image is visible from every point of a box, so no visibility test is
//! needed.
//!
//! An image with odd `m` along an axis is a mirrored copy of the source, so
//! the direction in which the path left the real source is the direction
//! from the image to the microphone with that component negated.

use crate::config::BAND_COUNT;

use super::bands::{BandFilters, PULSE_TAPS, PulseKernel};
use super::geometry::{MicrophoneGeometry, Scene, SourceGroup, Vec3, norm, scale, sub};

/// One specular path from a source to a microphone.
#[derive(Clone, Debug)]
pub(crate) struct ImagePath {
    /// Travel time, seconds.
    pub delay_s: f64,
    /// Position in the group's member list of the source the path left from.
    pub member: usize,
    /// Pressure gain per band, 1/m: spreading, wall reflections, air and the
    /// microphone pattern.
    pub gains: [f64; BAND_COUNT],
    /// Number of wall reflections.
    #[cfg_attr(not(test), allow(dead_code))]
    pub order: u32,
}

/// The images along one axis.
struct AxisImage {
    coordinate: f64,
    /// Pressure reflection factors of all bounces on this axis, per band.
    gains: [f64; BAND_COUNT],
    /// Whether the image is mirrored along this axis.
    mirrored: bool,
    order: u32,
}

fn axis_images(scene: &Scene, axis: usize, source: f64, max_order: i64) -> Vec<AxisImage> {
    let length = scene.size[axis];
    // Pressure reflection factor √((1 − α)(1 − s)): the scattered part of the
    // reflected energy leaves the specular path.
    let factor = |wall: usize, band: usize| {
        let surface = &scene.walls[wall];
        ((1.0 - surface.absorption[band]) * (1.0 - surface.scattering[band])).sqrt()
    };
    (-max_order..=max_order)
        .map(|m| {
            let bounces = m.unsigned_abs() as i32;
            let (near, far) = if m > 0 {
                (bounces / 2, (bounces + 1) / 2)
            } else {
                ((bounces + 1) / 2, bounces / 2)
            };
            let mirrored = m.rem_euclid(2) == 1;
            AxisImage {
                coordinate: if mirrored {
                    (m + 1) as f64 * length - source
                } else {
                    m as f64 * length + source
                },
                gains: std::array::from_fn(|band| {
                    factor(2 * axis, band).powi(near) * factor(2 * axis + 1, band).powi(far)
                }),
                mirrored,
                order: bounces as u32,
            }
        })
        .collect()
}

/// All specular paths from the sources of `group` to `microphone` with at most
/// `max_order` reflections and a travel time below `max_time_s`.
pub(crate) fn image_paths(
    scene: &Scene,
    group: &SourceGroup,
    microphone: &MicrophoneGeometry,
    max_order: u32,
    max_time_s: f64,
) -> Vec<ImagePath> {
    let reach = max_time_s * scene.sound_speed;
    let axes: Vec<Vec<AxisImage>> = (0..3)
        .map(|axis| {
            // Image m is at least (|m| − 1) room lengths away from any point
            // in the room.
            let within_reach = (reach / scene.size[axis]).floor() as i64 + 1;
            axis_images(
                scene,
                axis,
                group.position[axis],
                within_reach.min(max_order as i64),
            )
        })
        .collect();
    let silent = |image: &AxisImage| image.gains.iter().all(|&g| g == 0.0);
    // Amplitude decay in air, nepers per metre.
    let air: [f64; BAND_COUNT] =
        std::array::from_fn(|band| scene.air_db_per_m[band] * std::f64::consts::LN_10 / 20.0);
    let mic = microphone.position;
    let reach2 = reach * reach;

    let mut paths = Vec::new();
    for ix in &axes[0] {
        let dx = ix.coordinate - mic[0];
        if dx * dx >= reach2 || silent(ix) {
            continue;
        }
        for iy in &axes[1] {
            let dy = iy.coordinate - mic[1];
            let dxy2 = dx * dx + dy * dy;
            if ix.order + iy.order > max_order || dxy2 >= reach2 || silent(iy) {
                continue;
            }
            for iz in &axes[2] {
                let dz = iz.coordinate - mic[2];
                let distance2 = dxy2 + dz * dz;
                let order = ix.order + iy.order + iz.order;
                if order > max_order || distance2 >= reach2 || silent(iz) {
                    continue;
                }
                let distance = distance2.sqrt();
                let toward_image: Vec3 = scale([dx, dy, dz], 1.0 / distance);
                let flip = |mirrored: bool, x: f64| if mirrored { x } else { -x };
                let departure = [
                    flip(ix.mirrored, toward_image[0]),
                    flip(iy.mirrored, toward_image[1]),
                    flip(iz.mirrored, toward_image[2]),
                ];
                let common = microphone.gain(toward_image) / distance;
                paths.push(ImagePath {
                    delay_s: distance / scene.sound_speed,
                    member: group.select(departure),
                    gains: std::array::from_fn(|band| {
                        common
                            * ix.gains[band]
                            * iy.gains[band]
                            * iz.gains[band]
                            * (-air[band] * distance).exp()
                    }),
                    order,
                });
            }
        }
    }
    paths
}

/// Distance between a source group and a microphone divided by the speed of
/// sound: the arrival time of the direct sound, seconds.
pub(crate) fn direct_delay_s(
    scene: &Scene,
    group: &SourceGroup,
    microphone: &MicrophoneGeometry,
) -> f64 {
    norm(sub(group.position, microphone.position)) / scene.sound_speed
}

/// Add the pulses of `paths` to `out`.
///
/// Each path becomes one band-limited pulse per band at its (fractional)
/// arrival sample, scaled by the band's gain; the bands then pass through
/// their filters and are summed. `filters` must be longer than the latest
/// pulse by at least `2·guard` samples: the circular filtering wraps the
/// ringing of the earliest pulses into the last `guard` samples, which are
/// dropped.
pub(crate) fn render_paths<'a>(
    paths: impl Iterator<Item = &'a ImagePath>,
    sample_rate: f64,
    filters: &BandFilters,
    guard: usize,
    kernel: &PulseKernel,
    out: &mut [f64],
) {
    let len = filters.len();
    let usable = len.saturating_sub(guard);
    let mut trains = vec![vec![0.0; len]; BAND_COUNT];
    let mut taps = [0.0; PULSE_TAPS];
    let mut any = false;
    for path in paths {
        let first = kernel.taps(path.delay_s * sample_rate, &mut taps);
        for (k, tap) in taps.iter().enumerate() {
            let index = first + k as i64;
            if *tap == 0.0 || index < 0 || index as usize >= usable {
                continue;
            }
            for (train, gain) in trains.iter_mut().zip(&path.gains) {
                train[index as usize] += gain * tap;
            }
        }
        any = true;
    }
    if !any {
        return;
    }
    let mut filtered = vec![0.0; len];
    filters.merge(&mut trains, &mut filtered);
    for (sample, value) in out.iter_mut().zip(&filtered[..usable]) {
        *sample += value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::room::testing::{box_config, omni_source};

    fn paths_for(config: &crate::Config, order: u32) -> (Scene, Vec<ImagePath>) {
        let scene = Scene::new(config, &[omni_source()]).unwrap();
        let paths = image_paths(&scene, &scene.groups[0], &scene.microphones[0], order, 10.0);
        (scene, paths)
    }

    #[test]
    fn the_number_of_images_follows_the_lattice() {
        let config = box_config([5.0, 4.0, 3.0], 0.1, 0.0);
        for order in [0u32, 1, 2, 3, 6] {
            let (_, paths) = paths_for(&config, order);
            // Lattice points with |m_x| + |m_y| + |m_z| ≤ K.
            let k = order as usize;
            assert_eq!(paths.len(), (2 * k + 1) * (2 * k * k + 2 * k + 3) / 3);
        }
        let (_, paths) = paths_for(&config, 3);
        for order in 0..=3u32 {
            let count = paths.iter().filter(|p| p.order == order).count();
            // 4K² + 2 points on the shell of order K.
            let expected = if order == 0 { 1 } else { 4 * order * order + 2 } as usize;
            assert_eq!(count, expected);
        }
    }

    #[test]
    fn first_order_images_are_the_mirror_images() {
        let mut config = box_config([5.0, 4.0, 3.0], 0.19, 0.0);
        config.room.piano.position_m = [1.2, 1.7, 0.9];
        config.room.microphones[0].position_m = [3.6, 2.2, 1.4];
        let (scene, paths) = paths_for(&config, 1);
        let c = scene.sound_speed;
        let s = [1.2, 1.7, 0.9];
        let m = [3.6, 2.2, 1.4];
        let mirrors = [
            [-s[0], s[1], s[2]],
            [10.0 - s[0], s[1], s[2]],
            [s[0], -s[1], s[2]],
            [s[0], 8.0 - s[1], s[2]],
            [s[0], s[1], -s[2]],
            [s[0], s[1], 6.0 - s[2]],
        ];
        let first_order: Vec<&ImagePath> = paths.iter().filter(|p| p.order == 1).collect();
        assert_eq!(first_order.len(), 6);
        for mirror in mirrors {
            let r = norm(sub(mirror, m));
            let found = first_order
                .iter()
                .find(|p| (p.delay_s - r / c).abs() < 1e-12)
                .expect("mirror image present");
            for gain in found.gains {
                assert!((gain - 0.9 / r).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn second_order_gain_uses_both_walls_in_turn() {
        // Different walls at x = 0 and x = size: the image two room lengths
        // up the x axis has bounced once off each.
        let mut config = box_config([5.0, 4.0, 3.0], 0.0, 0.0);
        config.room.materials.insert(
            "near".into(),
            crate::config::Material {
                absorption: [0.36; BAND_COUNT],
                scattering: [0.0; BAND_COUNT],
            },
        );
        config.room.materials.insert(
            "far".into(),
            crate::config::Material {
                absorption: [0.75; BAND_COUNT],
                scattering: [0.0; BAND_COUNT],
            },
        );
        config.room.surfaces.x_min = "near".into();
        config.room.surfaces.x_max = "far".into();
        let (scene, _) = paths_for(&config, 0);
        let images = axis_images(&scene, 0, 1.0, 3);
        let find = |m: i64| &images[(m + 3) as usize];
        assert!((find(0).gains[0] - 1.0).abs() < 1e-12);
        assert!((find(-1).gains[0] - 0.8).abs() < 1e-12);
        assert!((find(1).gains[0] - 0.5).abs() < 1e-12);
        assert!((find(2).gains[0] - 0.4).abs() < 1e-12);
        assert!((find(-2).gains[0] - 0.4).abs() < 1e-12);
        assert!((find(3).gains[0] - 0.2).abs() < 1e-12);
        assert!((find(-3).gains[0] - 0.32).abs() < 1e-12);
        assert!((find(-1).coordinate + 1.0).abs() < 1e-12);
        assert!((find(1).coordinate - 9.0).abs() < 1e-12);
        assert!((find(2).coordinate - 11.0).abs() < 1e-12);
        assert!((find(-2).coordinate + 9.0).abs() < 1e-12);
        assert!((find(3).coordinate - 19.0).abs() < 1e-12);
    }

    #[test]
    fn scattering_takes_energy_out_of_the_specular_path() {
        let config = box_config([5.0, 4.0, 3.0], 0.19, 0.75);
        let (scene, paths) = paths_for(&config, 2);
        for path in &paths {
            let r = path.delay_s * scene.sound_speed;
            // √(0.81 · 0.25) = 0.45 per bounce.
            let expected = 0.45f64.powi(path.order as i32) / r;
            assert!((path.gains[3] - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn departure_direction_is_found_by_unmirroring() {
        // Up and down sources: a path that leaves upwards and reaches the
        // microphone via the ceiling belongs to the upward source even
        // though it arrives from an image, and so on for every image.
        let mut config = box_config([5.0, 4.0, 3.0], 0.1, 0.0);
        config.room.piano.position_m = [1.2, 1.7, 1.3];
        config.room.microphones[0].position_m = [3.6, 2.2, 1.4];
        let up = crate::stage::SourceDescriptor {
            panel: 0,
            position: [0.0; 3],
            direction: [0.0, 0.0, 1.0],
        };
        let down = crate::stage::SourceDescriptor {
            direction: [0.0, 0.0, -1.0],
            ..up
        };
        let scene = Scene::new(&config, &[up, down]).unwrap();
        let group = &scene.groups[0];
        let mic = &scene.microphones[0];
        let paths = image_paths(&scene, group, mic, 1, 10.0);
        let c = scene.sound_speed;
        let member_at = |image: [f64; 3]| {
            let r = norm(sub(image, mic.position));
            paths
                .iter()
                .find(|p| (p.delay_s - r / c).abs() < 1e-12)
                .unwrap()
                .member
        };
        // Direct: the microphone is slightly above the source.
        assert_eq!(member_at([1.2, 1.7, 1.3]), 0);
        // Floor reflection leaves downwards, ceiling reflection upwards.
        assert_eq!(member_at([1.2, 1.7, -1.3]), 1);
        assert_eq!(member_at([1.2, 1.7, 4.7]), 0);
        // A side wall does not change the vertical direction.
        assert_eq!(member_at([-1.2, 1.7, 1.3]), 0);
    }

    #[test]
    fn rendering_places_pulses_at_fractional_delays() {
        let kernel = PulseKernel::new();
        let sample_rate = 48_000.0;
        let filters = BandFilters::new(8192, sample_rate);
        let path = ImagePath {
            delay_s: 300.25 / sample_rate,
            member: 0,
            gains: [0.5; BAND_COUNT],
            order: 0,
        };
        let mut out = vec![0.0; 2000];
        render_paths(
            [&path].into_iter(),
            sample_rate,
            &filters,
            1000,
            &kernel,
            &mut out,
        );
        let sum: f64 = out.iter().sum();
        assert!((sum - 0.5).abs() < 1e-9);
        let centroid: f64 = out
            .iter()
            .enumerate()
            .map(|(n, x)| n as f64 * x)
            .sum::<f64>()
            / sum;
        assert!((centroid - 300.25).abs() < 1e-3);
        let peak = out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap()
            .0;
        assert_eq!(peak, 300);
    }
}
