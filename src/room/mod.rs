//! Room acoustics: impulse responses by image sources and ray tracing, and
//! their application to the instrument's source signals.
//!
//! See DESIGN.md, "Room".
//!
//! The room is a box. The impulse response from a source to a microphone has
//! two parts on one scale, the scale of [`RoomResponse`], in which a free
//! path of length `r` is a pulse of height `1/r` at `r/c`:
//!
//! - **Early part** (`image_source`): every mirror-reflection path off the
//!   walls with at most `image_source_order` bounces becomes a band-limited
//!   pulse at its exact (fractional) arrival time, with gain
//!   `(1/r) · Π √((1−α)(1−s)) · air(r) · microphone pattern` per octave band.
//! - **Late part** (`ray_trace`, `late`): rays carry energy per band, lose
//!   `α` at each surface and are scattered with probability `s`. The energy
//!   reaching each microphone by any path the image sources do not cover is
//!   collected over time and band, and shapes a noise sequence.
//!
//! Octave-band gains are turned into a frequency response by the filters of
//! `bands`, which add up to one. Air absorption follows ISO 9613-1 (`air`).
//!
//! Sources that share a panel share a position; a path that leaves that
//! position in direction `d` belongs to the source whose direction is closest
//! to `d` (largest dot product), in both parts.
//!
//! Known limits: geometric acoustics (no diffraction, no room modes), so the
//! response is least reliable at low frequencies; panels reflect and shadow
//! rays but are not seen by the image sources, so the direct sound and the
//! early wall reflections pass through them; the late part of every impulse
//! response uses its own noise, so the reverberant sound of two microphones
//! is uncorrelated at all frequencies.

mod air;
mod bands;
mod convolve;
mod geometry;
mod image_source;
mod late;
mod random;
mod ray_trace;
#[cfg(test)]
mod testing;
#[cfg(test)]
mod tests;

use rayon::prelude::*;

use crate::config::{BAND_COUNT, Config, RoomMode};
use crate::error::{Error, Result};
use crate::stage::{InstrumentOutput, RoomResponse, SourceDescriptor};

use bands::{BandFilters, PULSE_HALF_WIDTH, PulseKernel};
use geometry::Scene;
use image_source::ImagePath;
use ray_trace::{EnergyHistogram, TraceSettings};

/// Room left around the pulses for the ringing of the band filters, seconds.
/// The narrowest filter edge, between 62.5 and 125 Hz, rings for about 30 ms.
const FILTER_GUARD_S: f64 = 0.1;
/// Length kept after the last bin that counts, seconds, so that the ringing
/// of its pulses is not cut short.
const FILTER_RING_S: f64 = 0.03;
/// Length of the fade at the end of the noise tail, seconds.
const TAIL_FADE_S: f64 = 0.005;

/// Compute the impulse response from every source to every microphone.
///
/// `sources` are positioned in the instrument frame and placed in the room by
/// `config.room.piano`. All impulse responses have the same length: up to
/// where the response has decayed by `room.energy_floor_db`, and at most
/// `room.max_length_s`. The result is a function of the arguments only (the
/// random parts use `room.seed`).
pub fn compute_response(
    config: &Config,
    sources: &[SourceDescriptor],
    sample_rate: u32,
) -> Result<RoomResponse> {
    if sample_rate == 0 {
        return Err(Error::Config(
            "room: the sample rate must be positive".into(),
        ));
    }
    let scene = Scene::new(config, sources)?;
    let room = &config.room;
    let microphones = scene.microphones.len();
    if sources.is_empty() {
        return Ok(RoomResponse {
            sample_rate,
            impulse_responses: vec![Vec::new(); microphones],
        });
    }

    let fs = sample_rate as f64;
    let bin_s = room.histogram_bin_s;
    let samples_per_bin = bin_s * fs;
    if samples_per_bin < 1.0 {
        return Err(Error::Config(format!(
            "room.histogram_bin_s must be at least one sample ({:.2e} s)",
            1.0 / fs
        )));
    }
    let bins = ((room.max_length_s / bin_s).ceil() as usize).max(1);
    let max_len = ((room.max_length_s * fs).ceil() as usize).max(1);
    let floor = 10f64.powf(room.energy_floor_db / 10.0);
    let groups = scene.groups.len();

    // Early part: the paths of every microphone and source position.
    let order = match room.mode {
        RoomMode::FreeField => 0,
        RoomMode::ImageSource | RoomMode::Full => room.image_source_order,
    };
    let pairs: Vec<(usize, usize)> = (0..microphones)
        .flat_map(|m| (0..groups).map(move |g| (m, g)))
        .collect();
    let paths: Vec<Vec<ImagePath>> = pairs
        .par_iter()
        .map(|&(m, g)| {
            image_source::image_paths(
                &scene,
                &scene.groups[g],
                &scene.microphones[m],
                order,
                room.max_length_s,
            )
        })
        .collect();

    // Late part: one energy histogram per source.
    let histograms: Option<Vec<EnergyHistogram>> = (room.mode == RoomMode::Full).then(|| {
        let settings = TraceSettings {
            ray_count: room.ray_count as usize,
            bin_s,
            bins,
            energy_floor: floor,
            covered_order: Some(order),
            receiver_radius: room.receiver_radius_m,
            seed: room.seed,
        };
        let mut by_source: Vec<Option<EnergyHistogram>> = vec![None; sources.len()];
        for (g, group) in scene.groups.iter().enumerate() {
            let traced = ray_trace::trace_group(&scene, g, &settings);
            for (&(index, _), mut histogram) in group.members.iter().zip(traced) {
                histogram.attenuate(&scene.air_db_per_m, scene.sound_speed, bin_s);
                for (m, microphone) in scene.microphones.iter().enumerate() {
                    let direct = image_source::direct_delay_s(&scene, group, microphone);
                    histogram.smooth(m, direct / bin_s, room.tail_smoothing);
                }
                by_source[index] = Some(histogram);
            }
        }
        by_source
            .into_iter()
            .map(|histogram| histogram.expect("every source belongs to one group"))
            .collect()
    });

    // Length: where the energy still to come has fallen below the floor, for
    // every microphone and band.
    let mut needed_bins = 0;
    for m in 0..microphones {
        let mut energy = vec![[0.0; BAND_COUNT]; bins];
        for path in paths[m * groups..(m + 1) * groups].iter().flatten() {
            let bin = (path.delay_s / bin_s) as usize;
            if bin < bins {
                for (sum, gain) in energy[bin].iter_mut().zip(&path.gains) {
                    *sum += gain * gain;
                }
            }
        }
        for histogram in histograms.iter().flatten() {
            for (sums, cell) in energy.iter_mut().zip(histogram.microphone(m)) {
                for (sum, value) in sums.iter_mut().zip(cell) {
                    *sum += value;
                }
            }
        }
        needed_bins = needed_bins.max(bins_above_floor(&energy, floor));
    }
    let ring = PULSE_HALF_WIDTH.max((FILTER_RING_S * fs).ceil() as usize);
    let len = ((needed_bins as f64 * samples_per_bin).ceil() as usize + ring).clamp(1, max_len);

    // Rendering.
    let kernel = PulseKernel::new();
    let guard = (FILTER_GUARD_S * fs).ceil() as usize;
    let last_pulse = paths
        .iter()
        .flatten()
        .map(|path| (path.delay_s * fs) as usize)
        .filter(|&position| position < len + PULSE_HALF_WIDTH)
        .max()
        .unwrap_or(0);
    let early_len = last_pulse + PULSE_HALF_WIDTH + 1;
    let early_filters = BandFilters::new((early_len + 2 * guard).next_power_of_two(), fs);
    let late_filters = histograms
        .as_ref()
        .map(|_| BandFilters::new(len.next_power_of_two().max(2), fs));
    let fade = ((TAIL_FADE_S * fs) as usize).min(len);

    struct Job {
        microphone: usize,
        group: usize,
        member: usize,
        source: usize,
    }
    let jobs: Vec<Job> = (0..microphones)
        .flat_map(|microphone| {
            scene.groups.iter().enumerate().flat_map(move |(group, g)| {
                g.members
                    .iter()
                    .enumerate()
                    .map(move |(member, &(source, _))| Job {
                        microphone,
                        group,
                        member,
                        source,
                    })
            })
        })
        .collect();
    let rendered: Vec<Vec<f32>> = jobs
        .par_iter()
        .map(|job| {
            let mut response = vec![0.0f64; len];
            if let (Some(histograms), Some(filters)) = (&histograms, &late_filters) {
                // Nothing can arrive before the direct sound.
                let direct = image_source::direct_delay_s(
                    &scene,
                    &scene.groups[job.group],
                    &scene.microphones[job.microphone],
                );
                let mut rng =
                    random::stream(room.seed, &[2, job.microphone as u64, job.source as u64]);
                late::add_shaped_noise(
                    histograms[job.source].microphone(job.microphone),
                    samples_per_bin,
                    (direct * fs) as usize,
                    filters,
                    &mut rng,
                    &mut response,
                );
                // Bring the tail to zero at the cut.
                for (i, sample) in response[len - fade..].iter_mut().enumerate() {
                    let remaining = (fade - i) as f64 / fade as f64;
                    *sample *= 0.5 - 0.5 * (std::f64::consts::PI * remaining).cos();
                }
            }
            image_source::render_paths(
                paths[job.microphone * groups + job.group]
                    .iter()
                    .filter(|path| path.member == job.member),
                fs,
                &early_filters,
                guard,
                &kernel,
                &mut response,
            );
            response.iter().map(|&x| x as f32).collect()
        })
        .collect();

    let mut impulse_responses = vec![vec![Vec::new(); sources.len()]; microphones];
    for (job, response) in jobs.iter().zip(rendered) {
        impulse_responses[job.microphone][job.source] = response;
    }
    Ok(RoomResponse {
        sample_rate,
        impulse_responses,
    })
}

/// Number of leading bins to keep so that, in every band, the energy of the
/// bins dropped is below `floor` times the band's total.
fn bins_above_floor(energy: &[[f64; BAND_COUNT]], floor: f64) -> usize {
    let mut needed = 0;
    for band in 0..BAND_COUNT {
        let total: f64 = energy.iter().map(|bin| bin[band]).sum();
        if total <= 0.0 {
            continue;
        }
        let mut remaining = 0.0;
        for (index, bin) in energy.iter().enumerate().rev() {
            remaining += bin[band];
            if remaining >= floor * total {
                needed = needed.max(index + 1);
                break;
            }
        }
    }
    needed
}

/// Convolve the source signals with the room response. Returns one pressure
/// signal in pascals per microphone, all of the same length: the length of
/// the source signals plus that of the longest impulse response minus one, so
/// the reverberant tail is kept.
///
/// It is an error if the sample rates differ or if the number of impulse
/// responses per microphone is not the number of source signals.
pub fn apply(response: &RoomResponse, output: &InstrumentOutput) -> Result<Vec<Vec<f32>>> {
    convolve::convolve(response, output)
}
