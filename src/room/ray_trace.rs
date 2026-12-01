//! The reverberant part of the response by ray tracing.
//!
//! Rays leave a source position in directions that cover the sphere evenly.
//! Each carries energy per octave band. At a surface the energy is multiplied
//! by `1 − α`; with probability `s` the ray continues in a random direction
//! drawn from Lambert's cosine law, otherwise it is mirrored. What reaches
//! each microphone is collected in a histogram over time and band, from which
//! [`super::late`] shapes noise.
//!
//! # Receiver model
//!
//! Every path from the source to a microphone ends with a last bounce, and the
//! two kinds of last bounce are collected by two estimators that do not
//! overlap:
//!
//! - **Last bounce diffuse: diffuse rain.** At every surface hit the part of
//!   the ray's energy that the surface scatters is sent to each microphone
//!   directly, as Lambert's law prescribes for that direction, provided no
//!   panel is in the way. This is the expected value of what the ray would
//!   deliver if it were scattered there, so it is counted at every hit
//!   whatever the ray itself does next.
//! - **Last bounce specular: sphere receiver.** A ray whose latest bounce was
//!   a mirror reflection is counted when it passes through a sphere around
//!   the microphone. A ray that has just been scattered is not counted until
//!   it has been mirrored again, because the diffuse rain already delivered
//!   that flight.
//!
//! Paths that are mirror reflections off walls only, with no more bounces than
//! the image-source order, are skipped by the sphere receiver: the image
//! sources supply them exactly. That includes the direct sound. Panels are not
//! known to the image sources, so a path that touched a panel is always
//! counted here.
//!
//! # Units and normalization
//!
//! A source signal `q(t)` produces the free-field pressure `q(t − r/c)/r`, so
//! the impulse response of a free path is a pulse of height `1/r`. Call the
//! sum of a squared impulse response over a stretch of time its *energy*; this
//! is what a histogram bin holds, and for the free path it is `1/r²`.
//!
//! Seen as a flow, that energy is a flux density `J = 1/r²` through a surface
//! facing the source. Through the whole sphere of radius `r` flows
//! `4π·r²·J = 4π`: the source emits `4π` in total, one unit per steradian.
//! `N` rays spread evenly over the sphere each stand for the solid angle
//! `4π/N` and so carry
//!
//! ```text
//! w = 4π / N.
//! ```
//!
//! *Sphere receiver.* A bundle carrying the amount `e` through a cross-section
//! `A` has flux density `e/A` inside the tube it sweeps. Averaged over a
//! detector volume `V` that the tube crosses along a chord of length `ℓ`, the
//! flux density is `(e/A)·(A·ℓ)/V`, so a ray adds
//!
//! ```text
//! ΔE = e · ℓ / V,        V = 4π·R³/3
//! ```
//!
//! to the bin of its arrival time. Check in free field: a ray hits the sphere
//! with probability `πR²/(4πr²)`, and the mean chord of a sphere is `4R/3`, so
//! the `N` rays add up to `N · R²/(4r²) · (4π/N) · (4R/3) / (4πR³/3) = 1/r²`,
//! the energy of the pulse of height `1/r`.
//!
//! *Diffuse rain.* A surface element that scatters the amount `e` by Lambert's
//! law sends `e·cos θ/π` per steradian into the direction at angle `θ` from
//! its normal (the integral over the hemisphere is `e`). At distance `d` the
//! flux density is therefore
//!
//! ```text
//! ΔE = e · cos θ / (π·d²),        e = (ray energy)·(1 − α)·s.
//! ```
//!
//! Both are multiplied by the squared microphone pattern for the direction of
//! arrival.
//!
//! *Check against room acoustics.* A ray of energy `e` flying the distance
//! `c·Δt` adds `e·c·Δt/V_room` to the volume average of the energy per time
//! step `Δt`. In a room without absorption the rays keep `Σe = 4π`, so every
//! bin of an omnidirectional microphone holds `4π·c·Δt/V_room` on average.
//! With absorption the sum over all bins after the direct sound is
//! `4π · (4V/S) · (1 − α)/α / V = 16π·(1 − α)/(S·α)`: the mean free path
//! `4V/S` times the mean number of flights after the first. This is the
//! classical reverberant level `p² = 4·W·ρc/R` with the room constant
//! `R = S·α/(1 − α)` and the power `W = 4π/(ρc)` of a unit source. The tests
//! verify both.
//!
//! # Bands
//!
//! The scattering coefficient decides where a ray goes, so bands with
//! different scattering coefficients cannot share a ray without weights whose
//! spread grows with every bounce. Bands for which every surface has the same
//! scattering coefficient are traced together, each ray carrying one energy
//! per band; `ray_count` rays are traced for every such set.
//!
//! Air absorption depends on path length only, which is the time of the bin,
//! so it is applied to the finished histogram ([`EnergyHistogram::attenuate`])
//! instead of to every ray.

use std::f64::consts::PI;

use rand::RngExt;
use rayon::prelude::*;

use crate::config::BAND_COUNT;

use super::geometry::{Scene, Vec3, add, dot, scale, sub};
use super::random::{self, Generator};

/// Energy per octave band.
pub(crate) type BandEnergy = [f64; BAND_COUNT];

/// Energy reaching each microphone from one source, over time and band.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct EnergyHistogram {
    bins: usize,
    /// `[microphone · bins + bin][band]`.
    cells: Vec<BandEnergy>,
}

impl EnergyHistogram {
    pub fn new(microphones: usize, bins: usize) -> Self {
        EnergyHistogram {
            bins,
            cells: vec![[0.0; BAND_COUNT]; microphones * bins],
        }
    }

    /// The bins of one microphone.
    pub fn microphone(&self, microphone: usize) -> &[BandEnergy] {
        &self.cells[microphone * self.bins..(microphone + 1) * self.bins]
    }

    /// Smooth one microphone's histogram over a time span that grows with the
    /// time since the direct sound.
    ///
    /// The energy of the bin at time `t` is spread evenly over
    /// `±fraction·(t − t_direct)` around the bin, `origin_bin` being
    /// `t_direct` in bins. The number of rays that fill a bin does not grow
    /// with time, while the reflections they stand for become ever denser,
    /// so the scatter from bin to bin late in the tail is sampling noise;
    /// averaging over a span proportional to the elapsed time removes it
    /// where the true envelope is smooth and leaves the early bins, where
    /// single reflections matter, as they are. Energy is moved, not created:
    /// the sum over bins is unchanged, and nothing moves ahead of the direct
    /// sound.
    pub fn smooth(&mut self, microphone: usize, origin_bin: f64, fraction: f64) {
        if fraction <= 0.0 {
            return;
        }
        let bins = self.bins;
        let cells = &mut self.cells[microphone * bins..(microphone + 1) * bins];
        let source = cells.to_vec();
        cells.fill([0.0; BAND_COUNT]);
        let first_allowed = origin_bin.floor().clamp(0.0, bins as f64);
        for (bin, values) in source.iter().enumerate() {
            if values.iter().all(|&value| value == 0.0) {
                continue;
            }
            let half_width = fraction * (bin as f64 + 0.5 - origin_bin).max(0.0);
            // The bin's own extent widened by the span, kept inside the
            // histogram and behind the direct sound.
            let from = (bin as f64 - half_width).max(first_allowed.min(bin as f64));
            let to = (bin as f64 + 1.0 + half_width).min(bins as f64);
            let share = 1.0 / (to - from);
            let targets = from as usize..(to.ceil() as usize).min(bins);
            for (target, cell) in cells[targets.clone()].iter_mut().enumerate() {
                let start = (targets.start + target) as f64;
                let overlap = (to.min(start + 1.0) - from.max(start)).max(0.0);
                for (sum, value) in cell.iter_mut().zip(values) {
                    *sum += value * overlap * share;
                }
            }
        }
    }

    /// Apply the absorption of air: energy arriving in a bin has travelled
    /// for the time of that bin.
    pub fn attenuate(&mut self, db_per_m: &[f64; BAND_COUNT], sound_speed: f64, bin_s: f64) {
        for (index, cell) in self.cells.iter_mut().enumerate() {
            let distance = ((index % self.bins) as f64 + 0.5) * bin_s * sound_speed;
            for (value, db) in cell.iter_mut().zip(db_per_m) {
                *value *= 10f64.powf(-db * distance / 10.0);
            }
        }
    }
}

/// Parameters of one ray-tracing run.
#[derive(Clone, Debug)]
pub(crate) struct TraceSettings {
    /// Rays per source position and per set of bands traced together.
    pub ray_count: usize,
    /// Width of a histogram bin, seconds.
    pub bin_s: f64,
    /// Number of histogram bins; rays are followed to the end of the last.
    pub bins: usize,
    /// A ray is dropped once its energy in every band is at or below this
    /// fraction of what it started with.
    pub energy_floor: f64,
    /// Mirror-only wall paths with at most this many bounces are left to the
    /// image sources. `None` counts every path, the direct sound included.
    pub covered_order: Option<u32>,
    /// Radius of the sphere receiver, m, before it is fitted into the room.
    pub receiver_radius: f64,
    pub seed: u64,
}

/// Rays traced by one task: the unit of parallel work.
const RAYS_PER_TASK: usize = 1024;
/// Diffuse rain treats a surface point as no closer to a microphone than
/// this, m, to bound the `1/d²` of a microphone lying on a surface.
const MIN_RAIN_DISTANCE: f64 = 0.01;
/// Smallest sphere receiver, m, for a microphone on a wall.
const MIN_RECEIVER_RADIUS: f64 = 0.01;

/// The sets of bands that can share rays: within a set every surface has one
/// scattering coefficient.
pub(crate) fn band_sets(scene: &Scene) -> Vec<Vec<usize>> {
    let signature = |band: usize| -> Vec<u64> {
        scene
            .walls
            .iter()
            .chain(scene.panels.iter().map(|panel| &panel.surface))
            .map(|surface| surface.scattering[band].to_bits())
            .collect()
    };
    let mut sets: Vec<(Vec<u64>, Vec<usize>)> = Vec::new();
    for band in 0..BAND_COUNT {
        let key = signature(band);
        match sets.iter_mut().find(|(existing, _)| *existing == key) {
            Some((_, bands)) => bands.push(band),
            None => sets.push((key, vec![band])),
        }
    }
    sets.into_iter().map(|(_, bands)| bands).collect()
}

/// Radius of the sphere receiver of each microphone: the configured radius,
/// reduced where needed so that the sphere stays inside the room.
pub(crate) fn receiver_radii(scene: &Scene, radius: f64) -> Vec<f64> {
    scene
        .microphones
        .iter()
        .map(|mic| {
            let to_wall = (0..3)
                .map(|axis| mic.position[axis].min(scene.size[axis] - mic.position[axis]))
                .fold(f64::INFINITY, f64::min);
            radius.min(to_wall).max(MIN_RECEIVER_RADIUS)
        })
        .collect()
}

type Rotation = [[f64; 3]; 3];

/// A rotation drawn uniformly from all rotations.
fn random_rotation(rng: &mut Generator) -> Rotation {
    // A uniformly distributed unit quaternion (Shoemake).
    let u: f64 = rng.random();
    let a = std::f64::consts::TAU * rng.random::<f64>();
    let b = std::f64::consts::TAU * rng.random::<f64>();
    let (x, y) = ((1.0 - u).sqrt() * a.sin(), (1.0 - u).sqrt() * a.cos());
    let (z, w) = (u.sqrt() * b.sin(), u.sqrt() * b.cos());
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ],
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Direction `index` of `count` directions that cover the sphere evenly: a
/// Fibonacci spiral, which gives every direction the same share of the solid
/// angle, turned by `rotation`.
fn ray_direction(index: usize, count: usize, rotation: &Rotation) -> Vec3 {
    // The golden angle π·(3 − √5).
    const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;
    let z = 1.0 - (2.0 * index as f64 + 1.0) / count as f64;
    let radius = (1.0 - z * z).max(0.0).sqrt();
    let azimuth = index as f64 * GOLDEN_ANGLE;
    let v = [radius * azimuth.cos(), radius * azimuth.sin(), z];
    [
        dot(rotation[0], v),
        dot(rotation[1], v),
        dot(rotation[2], v),
    ]
}

/// One task: some of the rays that belong to one source, for one band set.
struct Task {
    band_set: usize,
    /// Position of the source in the group's member list.
    member: usize,
    /// Number of the task among those of this source and band set.
    chunk: usize,
    /// Indices of the rays on the sphere.
    rays: Vec<u32>,
}

/// Trace the rays of one source position.
///
/// A ray is credited to the source of the group whose direction is closest
/// to the direction in which the ray set out. Returns one histogram per
/// member of the group, in the units of the module documentation, without
/// air absorption.
///
/// The result depends on the seed only, not on the number of threads: ray
/// directions and random streams are fixed per task, and the tasks' results
/// are added in a fixed order.
pub(crate) fn trace_group(
    scene: &Scene,
    group_index: usize,
    settings: &TraceSettings,
) -> Vec<EnergyHistogram> {
    let group = &scene.groups[group_index];
    let microphones = scene.microphones.len();
    let bins = settings.bins;
    let count = settings.ray_count;
    let mut histograms = vec![EnergyHistogram::new(microphones, bins); group.members.len()];
    if count == 0 || bins == 0 || microphones == 0 {
        return histograms;
    }

    let band_sets = band_sets(scene);
    let radii = receiver_radii(scene, settings.receiver_radius);
    let mut rotations = Vec::with_capacity(band_sets.len());
    let mut tasks = Vec::new();
    for set in 0..band_sets.len() {
        let stream = [0, group_index as u64, set as u64];
        let rotation = random_rotation(&mut random::stream(settings.seed, &stream));
        let mut rays_of_member = vec![Vec::new(); group.members.len()];
        for index in 0..count {
            let direction = ray_direction(index, count, &rotation);
            rays_of_member[group.select(direction)].push(index as u32);
        }
        for (member, rays) in rays_of_member.iter().enumerate() {
            for (chunk, rays) in rays.chunks(RAYS_PER_TASK).enumerate() {
                tasks.push(Task {
                    band_set: set,
                    member,
                    chunk,
                    rays: rays.to_vec(),
                });
            }
        }
        rotations.push(rotation);
    }

    let tracers: Vec<Tracer> = band_sets
        .iter()
        .map(|bands| Tracer::new(scene, group.position, bands, &radii, settings))
        .collect();
    let traced: Vec<Vec<f64>> = tasks
        .par_iter()
        .map(|task| {
            let tracer = &tracers[task.band_set];
            let stream = [
                1,
                group_index as u64,
                task.band_set as u64,
                task.member as u64,
                task.chunk as u64,
            ];
            let mut rng = random::stream(settings.seed, &stream);
            let mut local = vec![0.0; microphones * bins * tracer.bands.len()];
            for &index in &task.rays {
                let direction = ray_direction(index as usize, count, &rotations[task.band_set]);
                tracer.trace(direction, &mut rng, &mut local);
            }
            local
        })
        .collect();

    let weight = 4.0 * PI / count as f64;
    for (task, local) in tasks.iter().zip(&traced) {
        let bands = &band_sets[task.band_set];
        let histogram = &mut histograms[task.member];
        for (cell, values) in histogram
            .cells
            .iter_mut()
            .zip(local.chunks_exact(bands.len()))
        {
            for (&band, value) in bands.iter().zip(values) {
                cell[band] += weight * value;
            }
        }
    }
    histograms
}

/// What a ray needs to know about one surface.
struct SurfaceResponse {
    /// `1 − α` for each band of the set.
    reflectance: [f64; BAND_COUNT],
    /// The scattering coefficient shared by the bands of the set.
    scattering: f64,
}

/// A sphere receiver.
struct Receiver {
    radius2: f64,
    inverse_volume: f64,
}

/// Follows single rays for one set of bands.
struct Tracer<'a> {
    scene: &'a Scene,
    origin: Vec3,
    bands: &'a [usize],
    /// The six walls, then the panels.
    surfaces: Vec<SurfaceResponse>,
    receivers: Vec<Receiver>,
    bins: usize,
    /// Histogram bins per metre of path.
    bins_per_m: f64,
    /// Path length at the end of the histogram, m.
    max_distance: f64,
    energy_floor: f64,
    covered_order: Option<u32>,
}

impl<'a> Tracer<'a> {
    fn new(
        scene: &'a Scene,
        origin: Vec3,
        bands: &'a [usize],
        radii: &[f64],
        settings: &TraceSettings,
    ) -> Self {
        let surfaces = scene
            .walls
            .iter()
            .chain(scene.panels.iter().map(|panel| &panel.surface))
            .map(|surface| {
                let mut reflectance = [0.0; BAND_COUNT];
                for (slot, &band) in reflectance.iter_mut().zip(bands) {
                    *slot = 1.0 - surface.absorption[band];
                }
                SurfaceResponse {
                    reflectance,
                    scattering: surface.scattering[bands[0]],
                }
            })
            .collect();
        let receivers = radii
            .iter()
            .map(|&radius| Receiver {
                radius2: radius * radius,
                inverse_volume: 3.0 / (4.0 * PI * radius.powi(3)),
            })
            .collect();
        let bin_m = settings.bin_s * scene.sound_speed;
        Tracer {
            scene,
            origin,
            bands,
            surfaces,
            receivers,
            bins: settings.bins,
            bins_per_m: 1.0 / bin_m,
            max_distance: settings.bins as f64 * bin_m,
            energy_floor: settings.energy_floor,
            covered_order: settings.covered_order,
        }
    }

    /// Follow one ray and add what it delivers to `histogram`, laid out as
    /// `[microphone][bin][band of the set]`, in units of the ray's starting
    /// energy.
    fn trace(&self, mut direction: Vec3, rng: &mut Generator, histogram: &mut [f64]) {
        let scene = self.scene;
        let bands = self.bands.len();
        let mut origin = self.origin;
        let mut travelled = 0.0;
        let mut energy = [1.0; BAND_COUNT];
        let mut order = 0u32;
        // Whether the path so far is one the image sources also produce.
        let mut mirrored_off_walls_only = true;
        let mut just_scattered = false;
        let mut last_panel: Option<usize> = None;

        loop {
            let (mut flight, wall) = scene.exit_wall(origin, direction);
            let mut panel_hit = None;
            for (index, panel) in scene.panels.iter().enumerate() {
                if Some(index) == last_panel {
                    continue;
                }
                if let Some(t) = panel.hit(origin, direction, flight) {
                    flight = t;
                    panel_hit = Some(index);
                }
            }

            let covered = mirrored_off_walls_only && self.covered_order.is_some_and(|k| order <= k);
            if !just_scattered && !covered {
                for (m, (mic, receiver)) in
                    scene.microphones.iter().zip(&self.receivers).enumerate()
                {
                    let to_mic = sub(mic.position, origin);
                    let along = dot(to_mic, direction);
                    let aside2 = dot(to_mic, to_mic) - along * along;
                    if aside2 >= receiver.radius2 {
                        continue;
                    }
                    // The part of the chord that lies on this flight.
                    let half_chord = (receiver.radius2 - aside2).sqrt();
                    let enter = (along - half_chord).max(0.0);
                    let leave = (along + half_chord).min(flight);
                    if leave <= enter {
                        continue;
                    }
                    let bin = ((travelled + 0.5 * (enter + leave)) * self.bins_per_m) as usize;
                    if bin >= self.bins {
                        continue;
                    }
                    let pattern = mic.gain(scale(direction, -1.0));
                    let weight = (leave - enter) * receiver.inverse_volume * pattern * pattern;
                    let cell = &mut histogram[(m * self.bins + bin) * bands..][..bands];
                    for (value, e) in cell.iter_mut().zip(&energy) {
                        *value += e * weight;
                    }
                }
            }

            travelled += flight;
            if travelled >= self.max_distance {
                break;
            }
            let mut point = add(origin, scale(direction, flight));
            for (x, limit) in point.iter_mut().zip(scene.size) {
                *x = x.clamp(0.0, limit);
            }

            // The surface, its normal on the side the ray came from, and two
            // tangents.
            let (surface, normal, tangents) = match panel_hit {
                Some(index) => {
                    let panel = &scene.panels[index];
                    let normal = if dot(direction, panel.normal) > 0.0 {
                        scale(panel.normal, -1.0)
                    } else {
                        panel.normal
                    };
                    (&self.surfaces[6 + index], normal, (panel.u, panel.v))
                }
                None => {
                    let axis = wall / 2;
                    let mut u = [0.0; 3];
                    let mut v = [0.0; 3];
                    u[(axis + 1) % 3] = 1.0;
                    v[(axis + 2) % 3] = 1.0;
                    (&self.surfaces[wall], Scene::wall_normal(wall), (u, v))
                }
            };
            let scattering = surface.scattering;

            if scattering > 0.0 {
                for (m, mic) in scene.microphones.iter().enumerate() {
                    let to_mic = sub(mic.position, point);
                    let distance2 = dot(to_mic, to_mic).max(MIN_RAIN_DISTANCE * MIN_RAIN_DISTANCE);
                    let distance = distance2.sqrt();
                    let cos = dot(to_mic, normal) / distance;
                    if cos <= 0.0 {
                        continue;
                    }
                    let bin = ((travelled + distance) * self.bins_per_m) as usize;
                    if bin >= self.bins || scene.occluded(point, mic.position, panel_hit) {
                        continue;
                    }
                    let pattern = mic.gain(scale(to_mic, -1.0 / distance));
                    let weight = scattering * cos / (PI * distance2) * pattern * pattern;
                    let cell = &mut histogram[(m * self.bins + bin) * bands..][..bands];
                    for ((value, e), reflectance) in
                        cell.iter_mut().zip(&energy).zip(&surface.reflectance)
                    {
                        *value += e * reflectance * weight;
                    }
                }
            }

            let mut strongest: f64 = 0.0;
            for (e, reflectance) in energy[..bands].iter_mut().zip(&surface.reflectance) {
                *e *= reflectance;
                strongest = strongest.max(*e);
            }
            if strongest <= self.energy_floor {
                break;
            }
            order += 1;

            if scattering > 0.0 && (scattering >= 1.0 || rng.random::<f64>() < scattering) {
                direction = lambert_direction(normal, tangents, rng);
                just_scattered = true;
                mirrored_off_walls_only = false;
            } else {
                direction = sub(direction, scale(normal, 2.0 * dot(direction, normal)));
                just_scattered = false;
            }
            if panel_hit.is_some() {
                mirrored_off_walls_only = false;
                // Reflection off a tilted plane does not keep the length
                // exactly; off the walls it only flips a sign.
                direction = scale(direction, 1.0 / dot(direction, direction).sqrt());
            }
            last_panel = panel_hit;
            origin = point;
        }
    }
}

/// A direction drawn from Lambert's law around `normal`: probability density
/// `cos θ/π` per steradian. Projecting a uniform point of the unit disc up
/// onto the hemisphere gives exactly this distribution.
fn lambert_direction(normal: Vec3, tangents: (Vec3, Vec3), rng: &mut Generator) -> Vec3 {
    let (x, y, r2) = loop {
        let x = 2.0 * rng.random::<f64>() - 1.0;
        let y = 2.0 * rng.random::<f64>() - 1.0;
        let r2 = x * x + y * y;
        if r2 < 1.0 {
            break (x, y, r2);
        }
    };
    let z = (1.0 - r2).sqrt();
    add(
        add(scale(tangents.0, x), scale(tangents.1, y)),
        scale(normal, z),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Material, MicrophonePattern, Panel};
    use crate::room::testing::{box_config, omni_source};
    use crate::stage::SourceDescriptor;

    fn settings(ray_count: usize, bins: usize) -> TraceSettings {
        TraceSettings {
            ray_count,
            bin_s: 0.004,
            bins,
            energy_floor: 0.0,
            covered_order: None,
            receiver_radius: 0.5,
            seed: 11,
        }
    }

    fn total(histogram: &EnergyHistogram, microphone: usize, bins: std::ops::Range<usize>) -> f64 {
        histogram.microphone(microphone)[bins]
            .iter()
            .map(|cell| cell[0])
            .sum()
    }

    #[test]
    fn ray_directions_cover_the_sphere_evenly() {
        let rotation = random_rotation(&mut random::stream(1, &[]));
        // A rotation matrix: orthonormal rows, determinant one.
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((dot(rotation[i], rotation[j]) - expected).abs() < 1e-12);
            }
        }
        let count = 20_000;
        let mut mean = [0.0; 3];
        let mut second = [0.0; 3];
        let mut cap = 0;
        for index in 0..count {
            let d = ray_direction(index, count, &rotation);
            assert!((dot(d, d) - 1.0).abs() < 1e-12);
            for axis in 0..3 {
                mean[axis] += d[axis] / count as f64;
                second[axis] += d[axis] * d[axis] / count as f64;
            }
            if dot(d, [0.6, 0.0, 0.8]) > 0.9 {
                cap += 1;
            }
        }
        for axis in 0..3 {
            assert!(mean[axis].abs() < 1e-3);
            assert!((second[axis] - 1.0 / 3.0).abs() < 1e-3);
        }
        // A cap with cos θ > 0.9 holds the fraction (1 − 0.9)/2 of the sphere.
        assert!((cap as f64 / count as f64 - 0.05).abs() < 5e-4);
    }

    #[test]
    fn lambert_directions_follow_the_cosine_law() {
        let mut rng = random::stream(3, &[]);
        let normal = [0.0, 0.0, 1.0];
        let tangents = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let count = 200_000;
        let mut mean_cos = 0.0;
        let mut mean_x = 0.0;
        for _ in 0..count {
            let d = lambert_direction(normal, tangents, &mut rng);
            assert!((dot(d, d) - 1.0).abs() < 1e-12);
            assert!(d[2] >= 0.0);
            mean_cos += d[2] / count as f64;
            mean_x += d[0] / count as f64;
        }
        // ∫ cos θ · cos θ/π dΩ over the hemisphere = 2/3.
        assert!((mean_cos - 2.0 / 3.0).abs() < 3e-3);
        assert!(mean_x.abs() < 3e-3);
    }

    #[test]
    fn bands_with_equal_scattering_share_rays() {
        let config = box_config([5.0, 4.0, 3.0], 0.1, 0.3);
        let scene = Scene::new(&config, &[omni_source()]).unwrap();
        assert_eq!(band_sets(&scene), vec![(0..BAND_COUNT).collect::<Vec<_>>()]);

        let mut config = config;
        config.room.materials.insert(
            "other".into(),
            Material {
                absorption: [0.1; BAND_COUNT],
                scattering: [0.1, 0.1, 0.2, 0.2, 0.2, 0.5, 0.5, 0.1],
            },
        );
        config.room.surfaces.floor = "other".into();
        let scene = Scene::new(&config, &[omni_source()]).unwrap();
        assert_eq!(
            band_sets(&scene),
            vec![vec![0, 1, 7], vec![2, 3, 4], vec![5, 6]]
        );
    }

    #[test]
    fn sphere_receiver_measures_the_direct_sound() {
        // With every path counted and fully absorbing walls only the direct
        // sound arrives, and the sphere receiver must report 1/r² for it.
        let mut config = box_config([8.0, 7.0, 6.0], 1.0, 0.0);
        config.room.piano.position_m = [2.0, 3.0, 3.0];
        config.room.microphones[0].position_m = [6.0, 4.0, 3.5];
        let scene = Scene::new(&config, &[omni_source()]).unwrap();
        let histograms = trace_group(&scene, 0, &settings(400_000, 20));
        let r2: f64 = 16.0 + 1.0 + 0.25;
        let measured = total(&histograms[0], 0, 0..20);
        println!(
            "sphere receiver, direct sound: {:.4} of 1/r²",
            measured * r2
        );
        assert!((measured * r2 - 1.0).abs() < 0.02);
        // All of it in the bin of the arrival time r/c.
        let bin = (r2.sqrt() / scene.sound_speed / 0.004) as usize;
        assert!(histograms[0].microphone(0)[bin][0] > 0.8 * measured);
    }

    /// Energy at `mic` from a 6 m × 5 m floor that scatters everything it
    /// receives from `source`: the integral over the visible floor of
    /// (cos θ₁/r₁²) · cos θ₂/(π·r₂²), which is what arrives per area,
    /// re-radiated by Lambert's law.
    fn floor_rain(source: Vec3, mic: Vec3, visible: impl Fn(f64, f64) -> bool) -> f64 {
        let steps = 600;
        let mut sum = 0.0;
        for i in 0..steps {
            for j in 0..steps {
                let x = (i as f64 + 0.5) * 6.0 / steps as f64;
                let y = (j as f64 + 0.5) * 5.0 / steps as f64;
                if !visible(x, y) {
                    continue;
                }
                let r1 = sub([x, y, 0.0], source);
                let r2 = sub([x, y, 0.0], mic);
                let (d1, d2) = (dot(r1, r1), dot(r2, r2));
                sum += (source[2] / d1.sqrt()) / d1 * (mic[2] / d2.sqrt()) / (PI * d2);
            }
        }
        sum * 30.0 / (steps * steps) as f64
    }

    /// A 6 m × 5 m × 4 m room in which only the floor reflects, and scatters
    /// everything.
    fn scattering_floor_config() -> crate::Config {
        let mut config = box_config([6.0, 5.0, 4.0], 1.0, 0.0);
        config.room.materials.insert(
            "diffuser".into(),
            Material {
                absorption: [0.0; BAND_COUNT],
                scattering: [1.0; BAND_COUNT],
            },
        );
        config.room.materials.insert(
            "black".into(),
            Material {
                absorption: [1.0; BAND_COUNT],
                scattering: [0.0; BAND_COUNT],
            },
        );
        config.room.surfaces.floor = "diffuser".into();
        config.room.piano.position_m = [2.0, 2.0, 1.0];
        config.room.microphones[0].position_m = [4.0, 3.0, 1.5];
        config
    }

    #[test]
    fn diffuse_rain_measures_a_single_scattering_wall() {
        let config = scattering_floor_config();
        let scene = Scene::new(&config, &[omni_source()]).unwrap();
        let mut trace = settings(200_000, 40);
        // Leave out the direct sound.
        trace.covered_order = Some(0);
        let histograms = trace_group(&scene, 0, &trace);
        let measured = total(&histograms[0], 0, 0..40);
        let expected = floor_rain([2.0, 2.0, 1.0], [4.0, 3.0, 1.5], |_, _| true);
        println!(
            "diffuse rain, one scattering wall: {:.4} of the integral",
            measured / expected
        );
        assert!((measured / expected - 1.0).abs() < 0.02);
    }

    #[test]
    fn panels_shadow_the_diffuse_rain() {
        // A black shelf 0.3 m below the microphone, above the height of the
        // source so that the floor is lit as before, hides the floor from
        // the microphone except for a strip along one wall.
        let mut config = scattering_floor_config();
        config.room.panels = vec![Panel {
            center_m: [4.0, 3.0, 1.2],
            half_u_m: [0.6, 0.0, 0.0],
            half_v_m: [0.0, 0.6, 0.0],
            material: "black".into(),
        }];
        let scene = Scene::new(&config, &[omni_source()]).unwrap();
        let mut trace = settings(400_000, 40);
        trace.covered_order = Some(0);
        let histograms = trace_group(&scene, 0, &trace);
        let measured = total(&histograms[0], 0, 0..40);
        // The line from a floor point to the microphone passes the height of
        // the shelf after 4/5 of the way.
        let expected = floor_rain([2.0, 2.0, 1.0], [4.0, 3.0, 1.5], |x, y| {
            let at_shelf = [x + 0.8 * (4.0 - x), y + 0.8 * (3.0 - y)];
            (at_shelf[0] - 4.0).abs() > 0.6 || (at_shelf[1] - 3.0).abs() > 0.6
        });
        let open = floor_rain([2.0, 2.0, 1.0], [4.0, 3.0, 1.5], |_, _| true);
        println!(
            "diffuse rain past a shelf: {:.4} of the integral over the visible floor \
             ({:.1} % of the open floor)",
            measured / expected,
            100.0 * expected / open
        );
        assert!(expected < 0.1 * open);
        assert!((measured / expected - 1.0).abs() < 0.03);
    }

    #[test]
    fn energy_is_conserved_without_absorption() {
        // No absorption: the rays keep their energy for ever, and every bin
        // of an omnidirectional microphone must hold 4π·c·Δt/V once the
        // sound has spread through the room. Half the reflections scatter,
        // so both estimators contribute.
        let mut config = box_config([6.0, 5.0, 4.0], 0.0, 0.5);
        config.room.microphones.push(crate::config::Microphone {
            position_m: [1.3, 3.9, 2.9],
            pattern: MicrophonePattern::Cardioid,
            yaw_deg: 40.0,
            pitch_deg: 10.0,
        });
        config
            .room
            .microphones
            .push(crate::room::testing::omni_microphone([0.2, 2.6, 1.7]));
        let scene = Scene::new(&config, &[omni_source()]).unwrap();
        let bins = 250;
        let histograms = trace_group(&scene, 0, &settings(20_000, bins));
        let expected = 4.0 * PI * scene.sound_speed * 0.004 / scene.volume();
        let early = total(&histograms[0], 0, 50..100) / 50.0 / expected;
        let late = total(&histograms[0], 0, 200..250) / 50.0 / expected;
        println!("energy per bin against 4π·c·Δt/V: {early:.4} at 0.3 s, {late:.4} at 0.9 s");
        assert!((early - 1.0).abs() < 0.03);
        assert!((late - 1.0).abs() < 0.03);
        // A cardioid takes in a third of a diffuse field: the mean of
        // (1/2 + cos θ/2)² over the sphere.
        let cardioid = total(&histograms[0], 1, 100..250) / 150.0 / expected;
        println!("cardioid in the diffuse field: {cardioid:.4} (1/3 expected)");
        assert!((cardioid * 3.0 - 1.0).abs() < 0.04);
        // 0.2 m from a wall the sphere receiver shrinks to fit; the level
        // is the same.
        let near_wall = total(&histograms[0], 2, 100..250) / 150.0 / expected;
        println!("0.2 m from a wall: {near_wall:.4}");
        assert_eq!(receiver_radii(&scene, 0.5), vec![0.5, 0.5, 0.2]);
        assert!((near_wall - 1.0).abs() < 0.06);
    }

    #[test]
    fn each_band_is_traced_with_its_own_coefficients() {
        // Scattering and absorption both depend on the band, on walls that
        // differ from each other. Each band must come out as it does in a
        // room where its coefficients hold in all bands.
        let absorption = [0.1, 0.15, 0.2, 0.25, 0.3, 0.2, 0.1, 0.4];
        let scattering = [0.1, 0.1, 0.6, 0.6, 0.1, 0.9, 0.3, 0.3];
        let floor_absorption = [0.4, 0.3, 0.2, 0.1, 0.1, 0.5, 0.3, 0.2];
        let room = |bands: &dyn Fn(&[f64; BAND_COUNT]) -> [f64; BAND_COUNT]| {
            let mut config = box_config([6.0, 5.0, 4.0], 0.0, 0.0);
            config.room.materials.insert(
                "wall".into(),
                Material {
                    absorption: bands(&absorption),
                    scattering: bands(&scattering),
                },
            );
            config.room.materials.insert(
                "floor".into(),
                Material {
                    absorption: bands(&floor_absorption),
                    scattering: bands(&scattering),
                },
            );
            config.room.surfaces.floor = "floor".into();
            Scene::new(&config, &[omni_source()]).unwrap()
        };
        let mut trace = settings(40_000, 150);
        trace.covered_order = Some(0);
        trace.energy_floor = 1e-8;
        let mixed_scene = room(&|values| *values);
        assert_eq!(band_sets(&mixed_scene).len(), 4);
        let mixed = trace_group(&mixed_scene, 0, &trace);
        let band_total = |histogram: &EnergyHistogram, band: usize| -> f64 {
            histogram.microphone(0).iter().map(|cell| cell[band]).sum()
        };
        let mut worst: f64 = 0.0;
        for band in [0, 2, 5, 7] {
            let alone = trace_group(&room(&|values| [values[band]; BAND_COUNT]), 0, &trace);
            let ratio = band_total(&mixed[0], band) / band_total(&alone[0], 0);
            worst = worst.max((ratio - 1.0).abs());
        }
        println!(
            "bands traced together against each band alone: within {:.1} %",
            100.0 * worst
        );
        assert!(worst < 0.03);
    }

    #[test]
    fn energy_is_conserved_with_mirrors_only() {
        // The same without any scattering: only the sphere receiver works.
        let config = box_config([6.0, 5.0, 4.0], 0.0, 0.0);
        let scene = Scene::new(&config, &[omni_source()]).unwrap();
        let histograms = trace_group(&scene, 0, &settings(50_000, 250));
        let expected = 4.0 * PI * scene.sound_speed * 0.004 / scene.volume();
        let late = total(&histograms[0], 0, 100..250) / 150.0 / expected;
        println!("mirrors only, energy per bin against 4π·c·Δt/V: {late:.4}");
        assert!((late - 1.0).abs() < 0.03);
    }

    #[test]
    fn absorption_gives_the_diffuse_field_level() {
        // Everything after the direct sound adds up to 16π·(1 − α)/(S·α),
        // averaged over the room; four microphones stand for the average.
        let alpha = 0.25;
        let mut config = box_config([6.0, 5.0, 4.0], alpha, 0.7);
        let positions = [
            [4.1, 3.2, 2.3],
            [1.4, 3.7, 1.2],
            [4.8, 1.1, 2.9],
            [2.9, 2.4, 1.9],
        ];
        config.room.microphones = positions
            .iter()
            .map(|&position_m| crate::config::Microphone {
                position_m,
                pattern: MicrophonePattern::Omni,
                yaw_deg: 0.0,
                pitch_deg: 0.0,
            })
            .collect();
        let scene = Scene::new(&config, &[omni_source()]).unwrap();
        let mut trace = settings(20_000, 400);
        trace.covered_order = Some(0);
        trace.energy_floor = 1e-9;
        let histograms = trace_group(&scene, 0, &trace);
        let surface = 2.0 * (30.0 + 24.0 + 20.0);
        let expected = 16.0 * PI * (1.0 - alpha) / (surface * alpha);
        let mean = (0..4)
            .map(|m| total(&histograms[0], m, 0..400))
            .sum::<f64>()
            / 4.0;
        let db = 10.0 * (mean / expected).log10();
        println!("reverberant energy against 16π(1 − α)/(Sα): {db:+.2} dB");
        assert!(db.abs() < 0.5);
    }

    #[test]
    fn covered_paths_are_left_to_the_image_sources() {
        // Mirrors only, order limit 2: what the tracer reports plus the
        // image sources up to order 2 must equal what the tracer reports
        // with nothing left out.
        let config = box_config([6.0, 5.0, 4.0], 0.2, 0.0);
        let scene = Scene::new(&config, &[omni_source()]).unwrap();
        let mut trace = settings(100_000, 30);
        let everything = trace_group(&scene, 0, &trace);
        trace.covered_order = Some(2);
        let late = trace_group(&scene, 0, &trace);
        let images = crate::room::image_source::image_paths(
            &scene,
            &scene.groups[0],
            &scene.microphones[0],
            2,
            30.0 * 0.004,
        );
        let image_energy: f64 = images.iter().map(|p| p.gains[0] * p.gains[0]).sum();
        let all = total(&everything[0], 0, 0..30);
        let rest = total(&late[0], 0, 0..30);
        println!(
            "mirrors only, 0.12 s: all paths {all:.5}, order > 2 {rest:.5}, images {image_energy:.5}"
        );
        assert!(rest < all);
        assert!(((rest + image_energy) / all - 1.0).abs() < 0.03);
    }

    #[test]
    fn rays_are_credited_to_the_source_they_left_towards() {
        // Up and down sources in a room where only the ceiling reflects:
        // all of the energy belongs to the upward source.
        let mut config = box_config([6.0, 5.0, 4.0], 1.0, 0.0);
        config.room.materials.insert(
            "mirror".into(),
            Material {
                absorption: [0.0; BAND_COUNT],
                scattering: [0.5; BAND_COUNT],
            },
        );
        config.room.surfaces.ceiling = "mirror".into();
        let up = SourceDescriptor {
            panel: 0,
            position: [0.0; 3],
            direction: [0.0, 0.0, 1.0],
        };
        let down = SourceDescriptor {
            direction: [0.0, 0.0, -1.0],
            ..up
        };
        let scene = Scene::new(&config, &[up, down]).unwrap();
        let mut trace = settings(20_000, 40);
        trace.covered_order = Some(0);
        let histograms = trace_group(&scene, 0, &trace);
        assert!(total(&histograms[0], 0, 0..40) > 1e-3);
        assert_eq!(total(&histograms[1], 0, 0..40), 0.0);
    }

    #[test]
    fn panels_reflect_and_shadow() {
        let mut config = box_config([8.0, 6.0, 4.0], 1.0, 0.0);
        config.room.materials.insert(
            "mirror".into(),
            Material {
                absorption: [0.0; BAND_COUNT],
                scattering: [0.0; BAND_COUNT],
            },
        );
        config.room.materials.insert(
            "black".into(),
            Material {
                absorption: [1.0; BAND_COUNT],
                scattering: [0.0; BAND_COUNT],
            },
        );
        let source = [2.0, 3.0, 2.0];
        let mic = [6.0, 3.0, 2.0];
        config.room.piano.position_m = source;
        config.room.microphones[0].position_m = mic;
        let panel =
            |center_m: [f64; 3], half_u_m: [f64; 3], half_v_m: [f64; 3], material: &str| Panel {
                center_m,
                half_u_m,
                half_v_m,
                material: material.into(),
            };

        // A mirror lying 1 m above the line from source to microphone adds
        // the path via its image of the source, 2 m above the source.
        config.room.panels = vec![panel(
            [4.0, 3.0, 3.0],
            [1.5, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            "mirror",
        )];
        let scene = Scene::new(&config, &[omni_source()]).unwrap();
        let histograms = trace_group(&scene, 0, &settings(400_000, 20));
        let measured = total(&histograms[0], 0, 0..20);
        let expected = 1.0 / 16.0 + 1.0 / 20.0;
        println!(
            "direct sound plus panel reflection: {:.4} of the expected energy",
            measured / expected
        );
        assert!((measured / expected - 1.0).abs() < 0.03);

        // A black panel across the line of sight leaves nothing.
        config.room.panels = vec![panel(
            [4.0, 3.0, 2.0],
            [0.0, 1.5, 0.0],
            [0.0, 0.0, 1.5],
            "black",
        )];
        let scene = Scene::new(&config, &[omni_source()]).unwrap();
        let histograms = trace_group(&scene, 0, &settings(100_000, 20));
        assert_eq!(total(&histograms[0], 0, 0..20), 0.0);
    }

    #[test]
    fn the_result_depends_on_the_seed_only() {
        let config = box_config([5.0, 4.0, 3.0], 0.2, 0.4);
        let scene = Scene::new(&config, &[omni_source()]).unwrap();
        let mut trace = settings(4_000, 60);
        let a = trace_group(&scene, 0, &trace);
        let b = trace_group(&scene, 0, &trace);
        assert_eq!(a, b);
        let single = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| trace_group(&scene, 0, &trace));
        assert_eq!(a, single);
        trace.seed += 1;
        assert_ne!(a, trace_group(&scene, 0, &trace));
    }

    #[test]
    fn smoothing_moves_energy_without_changing_its_sum() {
        let mut histogram = EnergyHistogram::new(2, 200);
        // Microphone 1: spikes on a decaying floor, starting at bin 10.
        for bin in 10..200 {
            for (band, value) in histogram.cells[200 + bin].iter_mut().enumerate() {
                let spike = if bin % 7 == 0 { 3.0 } else { 0.2 };
                *value = spike * (-(bin as f64) / 40.0).exp() * (band + 1) as f64;
            }
        }
        let before = histogram.clone();
        histogram.smooth(1, 10.3, 0.05);
        let sum = |h: &EnergyHistogram, band: usize| -> f64 {
            h.microphone(1).iter().map(|cell| cell[band]).sum()
        };
        for band in 0..BAND_COUNT {
            assert!((sum(&histogram, band) / sum(&before, band) - 1.0).abs() < 1e-12);
        }
        // Nothing ahead of the direct sound, and the other microphone is
        // untouched.
        let (smoothed, original) = (histogram.microphone(1), before.microphone(1));
        assert!(smoothed[..10].iter().flatten().all(|&x| x == 0.0));
        assert_eq!(histogram.microphone(0), before.microphone(0));
        // Right after the direct sound the span is shorter than a bin:
        // the first bins keep nearly all of their energy.
        assert!((smoothed[10][0] / original[10][0] - 1.0).abs() < 0.05);
        // Late in the tail the spikes, 15 times the floor, are levelled:
        // the span of 15 bins holds two or three of them wherever it lies.
        let roughness = |cells: &[BandEnergy]| -> f64 {
            cells[150..191]
                .windows(2)
                .map(|pair| (pair[1][0] / pair[0][0]).ln().abs())
                .fold(0.0, f64::max)
        };
        assert!(roughness(original) > 2.0);
        assert!(roughness(smoothed) < 0.5);

        // A fraction of zero changes nothing.
        let mut same = before.clone();
        same.smooth(1, 10.3, 0.0);
        assert_eq!(same, before);
    }

    #[test]
    fn air_absorption_is_applied_per_bin() {
        let mut histogram = EnergyHistogram::new(2, 3);
        histogram.cells.fill([1.0; BAND_COUNT]);
        let mut db_per_m = [0.0; BAND_COUNT];
        db_per_m[7] = 0.1;
        histogram.attenuate(&db_per_m, 340.0, 0.01);
        for microphone in 0..2 {
            for bin in 0..3 {
                let cell = histogram.microphone(microphone)[bin];
                assert_eq!(cell[0], 1.0);
                // 0.1 dB/m over the 3.4 m of a bin, taken at the bin centre.
                let db = 0.1 * 3.4 * (bin as f64 + 0.5);
                assert!((cell[7] - 10f64.powf(-db / 10.0)).abs() < 1e-12);
            }
        }
    }
}
