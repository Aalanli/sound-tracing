//! Tests of the room response through the public entry points.

use std::f64::consts::PI;
use std::time::Instant;

use rand::RngExt;

use super::bands::{BandFilters, PULSE_HALF_WIDTH, PulseKernel};
use super::geometry::{Scene, norm, sub};
use super::random;
use super::ray_trace::TraceSettings;
use super::testing::{
    box_config, decay_curve, energy, eyring_time, high_pass, octave_band, omni_microphone,
    omni_source, reverberation_time,
};
use super::{apply, compute_response};
use super::{image_source, ray_trace};
use crate::config::{
    BAND_CENTERS_HZ, BAND_COUNT, Config, Material, Microphone, MicrophonePattern, Panel, RoomMode,
};
use crate::stage::{InstrumentOutput, SourceDescriptor};

const SAMPLE_RATE: u32 = 48_000;
const FS: f64 = SAMPLE_RATE as f64;

/// The impulse response of the first source at the first microphone.
fn response(config: &Config) -> Vec<f32> {
    compute_response(config, &[omni_source()], SAMPLE_RATE)
        .unwrap()
        .impulse_responses
        .remove(0)
        .remove(0)
}

/// Area and centroid (in samples) of the pulse around `position`.
fn pulse(response: &[f32], position: f64) -> (f64, f64) {
    let centre = position.round() as usize;
    let range = centre.saturating_sub(PULSE_HALF_WIDTH)..(centre + PULSE_HALF_WIDTH + 1);
    let area: f64 = response[range.clone()].iter().map(|&x| x as f64).sum();
    let moment: f64 = range.map(|n| n as f64 * response[n] as f64).sum();
    (area, moment / area)
}

/// Magnitude of the response's spectrum at one frequency.
fn magnitude_at(response: &[f32], frequency: f64) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for (n, &x) in response.iter().enumerate() {
        let phase = 2.0 * PI * frequency * n as f64 / FS;
        re += x as f64 * phase.cos();
        im -= x as f64 * phase.sin();
    }
    re.hypot(im)
}

fn db(ratio: f64) -> f64 {
    10.0 * ratio.log10()
}

fn uniform(absorption: f64, scattering: f64) -> Material {
    Material {
        absorption: [absorption; BAND_COUNT],
        scattering: [scattering; BAND_COUNT],
    }
}

fn up_and_down() -> [SourceDescriptor; 2] {
    let up = SourceDescriptor {
        panel: 0,
        position: [0.0; 3],
        direction: [0.0, 0.0, 1.0],
    };
    let down = SourceDescriptor {
        direction: [0.0, 0.0, -1.0],
        ..up
    };
    [up, down]
}

// ---------------------------------------------------------------------------
// Free field
// ---------------------------------------------------------------------------

#[test]
fn free_field_is_a_pulse_of_height_one_over_r_at_r_over_c() {
    let mut config = box_config([8.0, 6.0, 4.0], 0.3, 0.2);
    config.room.mode = RoomMode::FreeField;
    let c = config.air.sound_speed();

    // A distance of exactly 400 samples: a single sample of height 1/r.
    let r = 400.0 * c / FS;
    config.room.piano.position_m = [2.0, 3.0, 2.0];
    config.room.microphones = vec![omni_microphone([2.0 + r, 3.0, 2.0])];
    let h = response(&config);
    assert!((h[400] as f64 * r - 1.0).abs() < 1e-6);
    let rest = energy(&h) - (h[400] as f64).powi(2);
    assert!(rest * r * r < 1e-12, "energy beside the pulse: {rest}");

    // Any other distance: a band-limited pulse of area 1/r centred on r/c.
    let mut worst_timing: f64 = 0.0;
    let mut worst_area: f64 = 0.0;
    for mic in [
        [5.3, 4.1, 2.9],
        [6.7, 1.2, 0.8],
        [2.9, 3.4, 2.2],
        [7.5, 5.5, 3.5],
    ] {
        config.room.microphones = vec![omni_microphone(mic)];
        let r = norm(sub(mic, [2.0, 3.0, 2.0]));
        let position = r / c * FS;
        let h = response(&config);
        let (area, centroid) = pulse(&h, position);
        worst_area = worst_area.max((area * r - 1.0).abs());
        worst_timing = worst_timing.max((centroid - position).abs());
        let peak = (0..h.len())
            .max_by(|&a, &b| h[a].abs().total_cmp(&h[b].abs()))
            .unwrap();
        assert!((peak as f64 - position).abs() <= 1.0);
        // The walls are not there: nothing but this pulse.
        let total: f64 = h.iter().map(|&x| x as f64).sum();
        assert!((total * r - 1.0).abs() < 1e-5);
    }
    println!(
        "free field: pulse area within {worst_area:.1e} of 1/r, \
         arrival time within {worst_timing:.1e} samples of r/c"
    );
    assert!(worst_area < 1e-5);
    assert!(worst_timing < 1e-2);
}

#[test]
fn free_field_follows_the_microphone_pattern() {
    let mut config = box_config([8.0, 6.0, 4.0], 0.3, 0.2);
    config.room.mode = RoomMode::FreeField;
    config.room.piano.position_m = [2.0, 3.0, 2.0];
    let c = config.air.sound_speed();
    let r = 3.0;
    let position = r / c * FS;
    // The microphone is 3 m along x from the source; yaw 180° points at it.
    let mut area = |pattern, yaw_deg| {
        config.room.microphones = vec![Microphone {
            position_m: [5.0, 3.0, 2.0],
            pattern,
            yaw_deg,
            pitch_deg: 0.0,
        }];
        pulse(&response(&config), position).0 * r
    };
    assert!((area(MicrophonePattern::Cardioid, 180.0) - 1.0).abs() < 1e-5);
    assert!((area(MicrophonePattern::Cardioid, 90.0) - 0.5).abs() < 1e-5);
    let away = area(MicrophonePattern::Cardioid, 0.0);
    println!("cardioid pointing away from the source: {away:.1e} of the on-axis pulse");
    assert!(away.abs() < 1e-6);
    assert!((area(MicrophonePattern::Subcardioid, 0.0) - 0.4).abs() < 1e-5);
    assert!((area(MicrophonePattern::Supercardioid, 0.0) + 0.268).abs() < 1e-5);
    assert!((area(MicrophonePattern::Figure8, 0.0) + 1.0).abs() < 1e-5);
    assert!(area(MicrophonePattern::Figure8, 90.0).abs() < 1e-6);
    assert!((area(MicrophonePattern::Omni, 0.0) - 1.0).abs() < 1e-5);
}

#[test]
fn air_absorbs_high_frequencies_as_iso_9613_prescribes() {
    // 50 m of air at 20 °C and 50 % humidity. ISO 9613-1 gives 4.66 dB/km at
    // 1 kHz and 105 dB/km at 8 kHz.
    let mut config = box_config([60.0, 8.0, 6.0], 0.3, 0.2);
    config.room.mode = RoomMode::FreeField;
    config.room.air_absorption = true;
    config.room.piano.position_m = [4.0, 4.0, 3.0];
    config.room.microphones = vec![omni_microphone([54.0, 4.0, 3.0])];
    let r = 50.0;
    let h = response(&config);
    let loss: Vec<f64> = BAND_CENTERS_HZ
        .iter()
        .map(|&frequency| -2.0 * db(magnitude_at(&h, frequency) * r))
        .collect();
    println!("loss over 50 m of air per band, dB: {loss:.3?}");
    for pair in loss.windows(2) {
        assert!(pair[1] > pair[0]);
    }
    assert!((loss[4] - 0.233).abs() < 0.01, "1 kHz: {}", loss[4]);
    assert!((loss[7] - 5.25).abs() < 0.06, "8 kHz: {}", loss[7]);
    assert!(loss[0] < 0.01);

    // Without air the response is flat.
    config.room.air_absorption = false;
    let h = response(&config);
    for frequency in BAND_CENTERS_HZ {
        assert!((magnitude_at(&h, frequency) * r - 1.0).abs() < 1e-4);
    }
}

// ---------------------------------------------------------------------------
// Image sources
// ---------------------------------------------------------------------------

#[test]
fn first_order_reflections_have_the_delays_and_gains_of_the_mirror_images() {
    let size = [7.4, 5.0, 4.3];
    let source = [2.1, 1.3, 1.1];
    let mic = [4.7, 3.4, 1.9];
    // 19 % absorbed: a pressure reflection factor of 0.9.
    let mut config = box_config(size, 0.19, 0.0);
    config.room.mode = RoomMode::ImageSource;
    config.room.image_source_order = 1;
    config.room.piano.position_m = source;
    config.room.microphones = vec![omni_microphone(mic)];
    let c = config.air.sound_speed();
    let h = response(&config);

    let mut images = vec![(source, 1.0)];
    for axis in 0..3 {
        for wall in [0.0, size[axis]] {
            let mut image = source;
            image[axis] = 2.0 * wall - source[axis];
            images.push((image, 0.9));
        }
    }
    let mut worst_gain: f64 = 0.0;
    let mut worst_timing: f64 = 0.0;
    let mut accounted = 0.0;
    for (image, factor) in images {
        let r = norm(sub(image, mic));
        let position = r / c * FS;
        let (area, centroid) = pulse(&h, position);
        worst_gain = worst_gain.max((area * r / factor - 1.0).abs());
        worst_timing = worst_timing.max((centroid - position).abs());
        accounted += area;
    }
    println!(
        "first-order reflections: gain within {worst_gain:.1e} of 0.9/r, \
         arrival within {worst_timing:.1e} samples"
    );
    assert!(worst_gain < 1e-5);
    assert!(worst_timing < 1e-2);
    // Nothing else is in the response.
    let total: f64 = h.iter().map(|&x| x as f64).sum();
    assert!((total - accounted).abs() < 1e-6);
}

#[test]
fn band_dependent_walls_shape_the_spectrum_of_a_reflection() {
    // Only the floor reflects, with a different absorption per band. The
    // spectrum of the response at a band centre is then the direct sound
    // plus the floor reflection with that band's factor. Source and
    // microphone are far apart, so that the band filters have time to ring
    // before the first arrival.
    let source = [3.0, 4.0, 1.5];
    let mic = [25.0, 4.6, 2.2];
    let mut config = box_config([30.0, 8.0, 6.0], 1.0, 0.0);
    let absorption = [0.0, 0.19, 0.36, 0.51, 0.64, 0.75, 0.84, 0.91];
    config.room.materials.insert(
        "floor".into(),
        Material {
            absorption,
            scattering: [0.0; BAND_COUNT],
        },
    );
    config.room.surfaces.floor = "floor".into();
    config.room.mode = RoomMode::ImageSource;
    config.room.image_source_order = 3;
    config.room.piano.position_m = source;
    config.room.microphones = vec![omni_microphone(mic)];
    let c = config.air.sound_speed();
    let h = response(&config);
    let r_direct = norm(sub(source, mic));
    let r_floor = norm(sub([source[0], source[1], -source[2]], mic));
    let mut worst: f64 = 0.0;
    for (band, &frequency) in BAND_CENTERS_HZ.iter().enumerate() {
        let factor = (1.0 - absorption[band]).sqrt();
        let phase = 2.0 * PI * frequency * (r_floor - r_direct) / c;
        let expected =
            (1.0 / r_direct + factor / r_floor * phase.cos()).hypot(factor / r_floor * phase.sin());
        let measured = magnitude_at(&h, frequency);
        worst = worst.max((measured / expected - 1.0).abs());
    }
    println!("floor reflection with band-dependent absorption: spectrum within {worst:.1e}");
    assert!(worst < 2e-3);
}

#[test]
fn fully_absorbing_walls_leave_the_direct_sound_only() {
    let mut config = box_config([6.0, 5.0, 4.0], 1.0, 0.3);
    config.room.mode = RoomMode::FreeField;
    let free = response(&config);
    assert!(energy(&free) > 0.0);
    config.room.mode = RoomMode::ImageSource;
    assert_eq!(response(&config), free);
    config.room.mode = RoomMode::Full;
    assert_eq!(response(&config), free);
}

#[test]
fn image_sources_are_reciprocal() {
    // The default room, with its different materials: exchanging source and
    // (omnidirectional) microphone gives the same response.
    let a = [2.3, 1.9, 1.2];
    let b = [6.1, 4.4, 2.7];
    let mut config = Config::default();
    config.room.mode = RoomMode::ImageSource;
    config.room.image_source_order = 6;
    config.room.piano.position_m = a;
    config.room.microphones = vec![omni_microphone(b)];
    let forward = response(&config);
    config.room.piano.position_m = b;
    config.room.microphones = vec![omni_microphone(a)];
    let backward = response(&config);
    assert_eq!(forward.len(), backward.len());
    let peak = forward.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let worst = forward
        .iter()
        .zip(&backward)
        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
    println!(
        "reciprocity: largest difference {:.1e} of the peak",
        worst / peak
    );
    assert!(worst < 1e-5 * peak);
    // There is something to compare: 377 images up to order 6.
    assert!(energy(&forward) > 1.2 * (peak as f64).powi(2));
}

// ---------------------------------------------------------------------------
// Directional sources
// ---------------------------------------------------------------------------

#[test]
fn a_path_belongs_to_the_source_that_faces_its_departure() {
    let source = [3.0, 2.5, 1.5];
    let mic = [3.8, 2.9, 2.6];
    let mut config = box_config([6.0, 5.0, 4.0], 1.0, 0.0);
    config.room.piano.position_m = source;
    config.room.microphones = vec![omni_microphone(mic)];
    let c = config.air.sound_speed();
    let r_direct = norm(sub(source, mic));
    let direct = r_direct / c * FS;

    // Free field, microphone above the board: the direct sound belongs to
    // the upward source alone.
    config.room.mode = RoomMode::FreeField;
    let free = compute_response(&config, &up_and_down(), SAMPLE_RATE).unwrap();
    let (up, down) = (&free.impulse_responses[0][0], &free.impulse_responses[0][1]);
    assert!((pulse(up, direct).0 * r_direct - 1.0).abs() < 1e-5);
    assert!(down.iter().all(|&x| x == 0.0));

    // A reflecting floor: its reflection left the board downwards.
    config
        .room
        .materials
        .insert("floor".into(), uniform(0.19, 0.0));
    config.room.surfaces.floor = "floor".into();
    config.room.mode = RoomMode::ImageSource;
    config.room.image_source_order = 1;
    let reflected = compute_response(&config, &up_and_down(), SAMPLE_RATE).unwrap();
    let (up, down) = (
        &reflected.impulse_responses[0][0],
        &reflected.impulse_responses[0][1],
    );
    let r_floor = norm(sub([source[0], source[1], -source[2]], mic));
    let floor = r_floor / c * FS;
    assert!((pulse(down, floor).0 * r_floor / 0.9 - 1.0).abs() < 1e-5);
    let down_total: f64 = down.iter().map(|&x| x as f64).sum();
    assert!((down_total * r_floor / 0.9 - 1.0).abs() < 1e-5);
    let up_total: f64 = up.iter().map(|&x| x as f64).sum();
    assert!((up_total * r_direct - 1.0).abs() < 1e-5);

    // A single source on a panel receives every path.
    let single = compute_response(&config, &[omni_source()], SAMPLE_RATE).unwrap();
    let total: f64 = single.impulse_responses[0][0]
        .iter()
        .map(|&x| x as f64)
        .sum();
    assert!((total - 1.0 / r_direct - 0.9 / r_floor).abs() < 1e-5);

    // Below the board the roles are exchanged.
    config.room.microphones = vec![omni_microphone([3.8, 2.9, 0.9])];
    config.room.mode = RoomMode::FreeField;
    let below = compute_response(&config, &up_and_down(), SAMPLE_RATE).unwrap();
    assert!(below.impulse_responses[0][0].iter().all(|&x| x == 0.0));
    assert!(energy(&below.impulse_responses[0][1]) > 0.0);
}

#[test]
fn the_reverberant_tail_is_shared_out_by_direction() {
    // Only the ceiling reflects, and scatters: the whole tail belongs to
    // the upward source.
    let mut config = box_config([6.0, 5.0, 4.0], 1.0, 0.0);
    config
        .room
        .materials
        .insert("ceiling".into(), uniform(0.1, 0.6));
    config.room.surfaces.ceiling = "ceiling".into();
    config.room.microphones[0].position_m = [4.1, 3.0, 1.2];
    config.room.piano.position_m = [1.8, 2.1, 1.48];
    let both = compute_response(&config, &up_and_down(), SAMPLE_RATE).unwrap();
    let (up, down) = (&both.impulse_responses[0][0], &both.impulse_responses[0][1]);
    // The microphone is below the board, so the direct sound is the
    // downward source's and everything else the upward one's.
    config.room.mode = RoomMode::FreeField;
    let free = compute_response(&config, &up_and_down(), SAMPLE_RATE).unwrap();
    config.room.mode = RoomMode::Full;
    let direct = &free.impulse_responses[0][1];
    assert!(energy(direct) > 0.1);
    for (n, &x) in down.iter().enumerate() {
        let expected = direct.get(n).copied().unwrap_or(0.0);
        assert!((x - expected).abs() < 1e-9);
    }
    assert!(free.impulse_responses[0][0].iter().all(|&x| x == 0.0));
    assert!(energy(up) > 1e-4);
    let single = compute_response(&config, &[omni_source()], SAMPLE_RATE).unwrap();
    let all = energy(&single.impulse_responses[0][0]);
    println!(
        "ceiling only: upward source {:.5}, downward {:.5}, omnidirectional {:.5}",
        energy(up),
        energy(down),
        all
    );
    assert!(((energy(up) + energy(down)) / all - 1.0).abs() < 0.05);
}

// ---------------------------------------------------------------------------
// Reverberation time
// ---------------------------------------------------------------------------

#[test]
fn reverberation_time_follows_eyring() {
    let size = [6.0, 5.0, 4.0];
    let volume = 120.0;
    let surface = 148.0;
    let mut config = box_config(size, 0.2, 0.5);
    let c = config.air.sound_speed();
    let h = response(&config);
    let measured = reverberation_time(&h, FS, -5.0, -35.0);
    let expected = eyring_time(volume, surface, 0.2, 0.0, c);
    println!(
        "uniform box, α = 0.2, s = 0.5: T30 = {measured:.3} s, Eyring {expected:.3} s ({:+.1} %)",
        100.0 * (measured / expected - 1.0)
    );
    assert!((measured / expected - 1.0).abs() < 0.15);

    // Absorption rising with frequency, and air.
    let absorption = [0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35];
    config.room.materials.insert(
        "wall".into(),
        Material {
            absorption,
            scattering: [0.5; BAND_COUNT],
        },
    );
    config.room.air_absorption = true;
    let air = super::air::band_attenuation_db_per_m(&config.air);
    let h = response(&config);
    let mut times = Vec::new();
    println!("band      T30    Eyring");
    for band in 0..BAND_COUNT {
        let measured = reverberation_time(&octave_band(&h, FS, band), FS, -5.0, -35.0);
        let expected = eyring_time(volume, surface, absorption[band], air[band], c);
        println!(
            "{:>6} Hz  {measured:.3}  {expected:.3}  ({:+.1} %)",
            BAND_CENTERS_HZ[band],
            100.0 * (measured / expected - 1.0)
        );
        assert!(
            (measured / expected - 1.0).abs() < 0.15,
            "band {band}: {measured} against {expected}"
        );
        times.push(measured);
    }
    // More absorption, shorter reverberation.
    for pair in times.windows(2) {
        assert!(pair[1] < pair[0]);
    }
}

// ---------------------------------------------------------------------------
// Level of the late part against the early part and against theory
// ---------------------------------------------------------------------------

/// Largest difference in dB between the decay curves of two responses up to
/// `until_s`, both integrated back from `end_s`.
fn decay_curve_difference(a: &[f32], b: &[f32], until_s: f64, end_s: f64) -> f64 {
    let end = (end_s * FS) as usize;
    let (curve_a, curve_b) = (decay_curve(a, end), decay_curve(b, end));
    (0..(until_s * FS) as usize)
        .step_by(48)
        .map(|n| db(curve_a[n] / curve_b[n]).abs())
        .fold(0.0, f64::max)
}

/// Levels in dB of consecutive windows of `window_s` up to `until_s`.
fn short_time_levels(response: &[f32], window_s: f64, until_s: f64) -> Vec<f64> {
    let window = (window_s * FS) as usize;
    response[..(until_s * FS) as usize]
        .chunks_exact(window)
        .map(|chunk| db(energy(chunk)))
        .collect()
}

/// Energy comparisons between image sources and shaped noise are made above
/// this frequency, see [`high_pass`].
const COMPARISON_CUTOFF_HZ: f64 = 200.0;

#[test]
fn the_late_part_continues_the_image_sources_in_a_mirror_box() {
    // No scattering: every path is a mirror path. Image sources up to order
    // 3 plus rays for the rest must match image sources alone taken to an
    // order that covers the whole time span.
    let mut config = box_config([5.0, 4.0, 3.0], 0.15, 0.0);
    config.room.max_length_s = 0.45;
    config.room.energy_floor_db = -90.0;
    config.room.mode = RoomMode::ImageSource;
    config.room.image_source_order = 80;
    let reference = high_pass(&response(&config), FS, COMPARISON_CUTOFF_HZ);

    config.room.mode = RoomMode::Full;
    config.room.image_source_order = 3;
    config.room.ray_count = 100_000;
    let hybrid = high_pass(&response(&config), FS, COMPARISON_CUTOFF_HZ);

    // The hand-over: order 3 ends between 3 and 4 mean free paths.
    let curve = decay_curve_difference(&hybrid, &reference, 0.3, 0.4);
    let reference_levels = short_time_levels(&reference, 0.02, 0.4);
    let hybrid_levels = short_time_levels(&hybrid, 0.02, 0.4);
    let steps: Vec<f64> = hybrid_levels
        .iter()
        .zip(&reference_levels)
        .map(|(a, b)| a - b)
        .collect();
    println!("mirror box, hybrid (order 3 + rays) against image sources of order 80:");
    println!("  decay curve within {curve:.2} dB over 0.3 s");
    println!("  level in 20 ms windows, hybrid − reference, dB: {steps:.2?}");
    assert!(curve < 1.5);
    let worst = steps.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(worst < 2.0, "largest step {worst} dB");
    // And no jump between neighbouring windows beyond the reference's own.
    for (pair, reference_pair) in hybrid_levels.windows(2).zip(reference_levels.windows(2)) {
        let jump = (pair[1] - pair[0]) - (reference_pair[1] - reference_pair[0]);
        assert!(jump.abs() < 2.0);
    }

    // The same comparison on energies, without rendering: the energy of the
    // image sources above order 3, summed path by path, against what the
    // rays collect. This leaves out the interference between the pulses of
    // the reference, which is what limits the agreement above.
    let scene = Scene::new(&config, &[omni_source()]).unwrap();
    let paths = image_source::image_paths(&scene, &scene.groups[0], &scene.microphones[0], 80, 0.4);
    let settings = TraceSettings {
        ray_count: 100_000,
        bin_s: 0.004,
        bins: 100,
        energy_floor: 1e-9,
        covered_order: Some(3),
        receiver_radius: config.room.receiver_radius_m,
        seed: config.room.seed,
    };
    let traced = ray_trace::trace_group(&scene, 0, &settings);
    let mut worst: f64 = 0.0;
    for window in 1..20 {
        let images: f64 = paths
            .iter()
            .filter(|p| p.order > 3 && (p.delay_s / 0.02) as usize == window)
            .map(|p| p.gains[0] * p.gains[0])
            .sum();
        let rays: f64 = traced[0].microphone(0)[5 * window..5 * window + 5]
            .iter()
            .map(|cell| cell[0])
            .sum();
        worst = worst.max(db(rays / images).abs());
    }
    println!(
        "  energy of the rays against the image sources above order 3, 20 ms windows: within {worst:.2} dB"
    );
    assert!(worst < 0.5);

    // How much of the difference is the reference's own: its level against
    // the energy sum of its pulses, as rendered and with every arrival moved
    // at random by up to 50 µs, which leaves the energies alone and breaks
    // the regular spacing of a box's images.
    let sum_levels: Vec<f64> = (0..20)
        .map(|window| {
            let sum: f64 = paths
                .iter()
                .filter(|p| (p.delay_s / 0.02) as usize == window)
                .map(|p| p.gains[0] * p.gains[0])
                .sum();
            db(sum)
        })
        .collect();
    let mean_offset =
        |levels: &[f64]| -> f64 { (5..20).map(|w| levels[w] - sum_levels[w]).sum::<f64>() / 15.0 };
    let mut rng = random::stream(1, &[]);
    let mut jittered = paths.clone();
    for path in &mut jittered {
        path.delay_s += 1e-4 * (rng.random::<f64>() - 0.5);
    }
    let filters = BandFilters::new(1 << 16, FS);
    let mut rendered = vec![0.0; (0.42 * FS) as usize];
    image_source::render_paths(
        jittered.iter(),
        FS,
        &filters,
        (0.1 * FS) as usize,
        &PulseKernel::new(),
        &mut rendered,
    );
    let rendered: Vec<f32> = rendered.iter().map(|&x| x as f32).collect();
    let jittered_levels =
        short_time_levels(&high_pass(&rendered, FS, COMPARISON_CUTOFF_HZ), 0.02, 0.4);
    let (as_rendered, with_jitter, hybrid_offset) = (
        mean_offset(&reference_levels),
        mean_offset(&jittered_levels),
        mean_offset(&hybrid_levels),
    );
    println!(
        "  level against the energy sum of the pulses, mean over 0.1 to 0.4 s: reference \
         {as_rendered:+.2} dB, reference with jittered arrivals {with_jitter:+.2} dB, \
         hybrid {hybrid_offset:+.2} dB"
    );
    assert!(with_jitter.abs() < 0.4);
    assert!(hybrid_offset.abs() < 0.4);
}

#[test]
fn the_level_does_not_depend_on_where_the_image_sources_hand_over() {
    // With scattering, image sources carry less and rays more, the more so
    // the lower the order. The sum must stay the same.
    let mut config = box_config([5.0, 4.0, 3.0], 0.15, 0.3);
    config.room.max_length_s = 0.6;
    config.room.energy_floor_db = -90.0;
    config.room.ray_count = 50_000;
    let responses: Vec<Vec<f32>> = [0, 2, 5, 12]
        .iter()
        .map(|&order| {
            config.room.image_source_order = order;
            high_pass(&response(&config), FS, COMPARISON_CUTOFF_HZ)
        })
        .collect();
    println!("scattering box, image-source order 0, 2, 5 against 12:");
    for (order, h) in [0, 2, 5].iter().zip(&responses) {
        let curve = decay_curve_difference(h, &responses[3], 0.4, 0.55);
        let steps: Vec<f64> = short_time_levels(h, 0.02, 0.4)
            .iter()
            .zip(short_time_levels(&responses[3], 0.02, 0.4))
            .map(|(a, b)| a - b)
            .collect();
        let worst = steps.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        println!(
            "  order {order}: decay curve within {curve:.2} dB, 20 ms windows within {worst:.2} dB"
        );
        assert!(curve < 1.0);
        assert!(worst < 2.0);
    }
}

#[test]
fn reverberant_level_matches_diffuse_field_theory() {
    // A source of power W gives the reverberant energy density 4W/(c·A') with
    // the room constant A' = S·α/(1 − α). For a unit source, W = 4π/(ρc),
    // and p² = ρc²·w, so the squared response after the direct sound adds
    // up to 16π·(1 − α)/(S·α).
    let alpha = 0.25;
    let surface = 148.0;
    let mut config = box_config([6.0, 5.0, 4.0], alpha, 0.8);
    let positions = [
        [4.1, 3.2, 2.3],
        [1.4, 3.7, 1.2],
        [4.8, 1.1, 2.9],
        [2.9, 2.4, 1.9],
    ];
    config.room.microphones = positions.iter().map(|&p| omni_microphone(p)).collect();
    let expected = 16.0 * PI * (1.0 - alpha) / (surface * alpha);
    config.room.mode = RoomMode::FreeField;
    let direct = compute_response(&config, &[omni_source()], SAMPLE_RATE).unwrap();
    config.room.mode = RoomMode::Full;
    let mut report = Vec::new();
    for order in [0, 6] {
        config.room.image_source_order = order;
        let result = compute_response(&config, &[omni_source()], SAMPLE_RATE).unwrap();
        let mut mean = 0.0;
        for (responses, direct) in result
            .impulse_responses
            .iter()
            .zip(&direct.impulse_responses)
        {
            let reverberant = high_pass(&responses[0], FS, COMPARISON_CUTOFF_HZ);
            let direct = high_pass(&direct[0], FS, COMPARISON_CUTOFF_HZ);
            mean += (energy(&reverberant) - energy(&direct)) / positions.len() as f64;
        }
        report.push(db(mean / expected));
    }
    println!(
        "reverberant energy against 16π(1 − α)/(Sα): {:+.2} dB with image-source order 0, \
         {:+.2} dB with order 6",
        report[0], report[1]
    );
    assert!(report.iter().all(|level| level.abs() < 1.5));
}

#[test]
fn an_absorbing_panel_lowers_the_reverberant_level() {
    // 6 m² of fully absorbing panel, both sides exposed, in a room with
    // 14.8 m² of absorption on its walls. By the argument of the previous
    // test with the panel's faces added to the surfaces (mean free path
    // 4V/S', mean absorption ᾱ'), the reverberant energy falls to 0.51.
    let mut config = box_config([6.0, 5.0, 4.0], 0.1, 0.5);
    config.room.image_source_order = 0;
    config.room.microphones[0].position_m = [4.6, 1.4, 1.5];
    config.room.piano.position_m = [1.5, 1.2, 1.3];
    config.room.mode = RoomMode::FreeField;
    let direct = energy(&response(&config));
    config.room.mode = RoomMode::Full;
    let empty = energy(&response(&config)) - direct;
    config
        .room
        .materials
        .insert("black".into(), uniform(1.0, 0.0));
    config.room.panels = vec![Panel {
        center_m: [3.0, 3.6, 2.2],
        half_u_m: [1.5, 0.0, 0.0],
        half_v_m: [0.0, 0.0, 1.0],
        material: "black".into(),
    }];
    let with_panel = energy(&response(&config)) - direct;
    let (s, s_panel) = (148.0, 160.0);
    let mean_alpha = (0.1 * s + 12.0) / s_panel;
    let expected = ((1.0 - mean_alpha) / (mean_alpha * s_panel)) / (0.9 / (0.1 * s));
    println!(
        "absorbing panel: reverberant energy changes by {:+.2} dB, theory {:+.2} dB",
        db(with_panel / empty),
        db(expected)
    );
    assert!((db(with_panel / empty) - db(expected)).abs() < 1.0);
}

// ---------------------------------------------------------------------------
// Shape, reproducibility, errors
// ---------------------------------------------------------------------------

/// The sources the default instrument hands over: two panels 0.31 m either
/// side of the board centre, ordered by panel, each with six directions above
/// the board followed by their mirror images below.
fn piano_sources() -> Vec<SourceDescriptor> {
    let mut sources = Vec::new();
    for (panel, x) in [-0.31, 0.31].into_iter().enumerate() {
        for side in [1.0, -1.0] {
            // One direction along the normal and five around it at 60°.
            let mut directions = vec![[0.0, 0.0, side]];
            for k in 0..5 {
                let azimuth = 2.0 * PI * k as f64 / 5.0;
                let (sin, cos) = (PI / 3.0).sin_cos();
                directions.push([sin * azimuth.cos(), sin * azimuth.sin(), side * cos]);
            }
            for direction in directions {
                sources.push(SourceDescriptor {
                    panel,
                    position: [x, 0.0, 0.0],
                    direction,
                });
            }
        }
    }
    sources
}

#[test]
fn responses_have_one_shape_and_are_reproducible() {
    let mut config = Config::default();
    config.room.ray_count = 2_000;
    config.room.max_length_s = 0.4;
    let sources = piano_sources();
    let first = compute_response(&config, &sources, SAMPLE_RATE).unwrap();
    assert_eq!(first.sample_rate, SAMPLE_RATE);
    assert_eq!(first.impulse_responses.len(), 2);
    let len = first.impulse_responses[0][0].len();
    assert!(len > 4_800 && len <= (0.4 * FS) as usize);
    for responses in &first.impulse_responses {
        assert_eq!(responses.len(), 24);
        for response in responses {
            assert_eq!(response.len(), len);
            assert!(response.iter().all(|x| x.is_finite()));
            assert!(energy(response) > 0.0);
        }
    }

    // Same seed, same response, whatever the number of threads.
    let again = compute_response(&config, &sources, SAMPLE_RATE).unwrap();
    assert_eq!(first, again);
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| compute_response(&config, &sources, SAMPLE_RATE).unwrap());
    assert_eq!(first, single);

    // Another seed changes the tail and nothing else: with image sources
    // only the response does not depend on the seed.
    config.room.seed += 1;
    let other = compute_response(&config, &sources, SAMPLE_RATE).unwrap();
    assert_ne!(first, other);
    config.room.mode = RoomMode::ImageSource;
    let early = compute_response(&config, &sources, SAMPLE_RATE).unwrap();
    config.room.seed -= 1;
    assert_eq!(
        early,
        compute_response(&config, &sources, SAMPLE_RATE).unwrap()
    );

    // Applying it: one channel per microphone, the tail kept.
    let signals: Vec<Vec<f32>> = (0..24)
        .map(|s| {
            (0..1000)
                .map(|n| ((n * (s + 3)) as f32 * 0.01).sin())
                .collect()
        })
        .collect();
    let output = InstrumentOutput {
        sample_rate: SAMPLE_RATE,
        sources: sources.clone(),
        signals,
    };
    let pressure = apply(&first, &output).unwrap();
    assert_eq!(pressure.len(), 2);
    assert!(
        pressure
            .iter()
            .all(|channel| channel.len() == 1000 + len - 1)
    );
    assert_eq!(pressure, apply(&again, &output).unwrap());
    assert_ne!(pressure[0], pressure[1]);

    // A response computed for other sources or another rate does not fit.
    let fewer = compute_response(&config, &sources[..23], SAMPLE_RATE).unwrap();
    assert!(apply(&fewer, &output).is_err());
    let other_rate = compute_response(&config, &sources, 44_100).unwrap();
    assert!(apply(&other_rate, &output).is_err());
}

#[test]
fn a_source_emitting_a_pulse_gives_the_response_itself() {
    let mut config = box_config([5.0, 4.0, 3.0], 0.3, 0.2);
    config.room.ray_count = 2_000;
    config.room.max_length_s = 0.3;
    let result = compute_response(&config, &[omni_source()], SAMPLE_RATE).unwrap();
    let mut signal = vec![0.0f32; 200];
    signal[10] = 2.0;
    let output = InstrumentOutput {
        sample_rate: SAMPLE_RATE,
        sources: vec![omni_source()],
        signals: vec![signal],
    };
    let pressure = apply(&result, &output).unwrap();
    let h = &result.impulse_responses[0][0];
    let peak = h.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    for (n, &p) in pressure[0].iter().enumerate() {
        let expected = if (10..10 + h.len()).contains(&n) {
            2.0 * h[n - 10]
        } else {
            0.0
        };
        assert!((p - expected).abs() < 1e-5 * peak);
    }
}

#[test]
fn unusual_scenes_and_sample_rates_work() {
    // A turned piano under a tilted lid, a microphone 5 cm from a wall and
    // one right above the board, all five patterns.
    let mut config = Config::default();
    config.room.ray_count = 3_000;
    config.room.max_length_s = 0.5;
    config.room.piano.yaw_deg = 135.0;
    config.room.panels = vec![Panel {
        center_m: [4.0, 3.5, 1.5],
        half_u_m: [0.9, 0.0, 0.0],
        half_v_m: [0.0, 0.6, 0.4],
        material: "lid".into(),
    }];
    let patterns = [
        MicrophonePattern::Omni,
        MicrophonePattern::Subcardioid,
        MicrophonePattern::Cardioid,
        MicrophonePattern::Supercardioid,
        MicrophonePattern::Figure8,
    ];
    config.room.microphones = patterns
        .iter()
        .enumerate()
        .map(|(i, &pattern)| Microphone {
            position_m: [[0.05, 3.0, 1.2], [4.1, 3.4, 0.95], [7.0, 5.0, 3.0]][i % 3],
            pattern,
            yaw_deg: 70.0 * i as f64,
            pitch_deg: 15.0 * i as f64 - 30.0,
        })
        .collect();
    let sources = piano_sources();
    for sample_rate in [8_000, 44_100, 96_000] {
        let result = compute_response(&config, &sources, sample_rate).unwrap();
        assert_eq!(result.sample_rate, sample_rate);
        assert_eq!(result.impulse_responses.len(), 5);
        let len = result.impulse_responses[0][0].len();
        assert!(len > sample_rate as usize / 10 && len <= sample_rate as usize / 2);
        for responses in &result.impulse_responses {
            assert_eq!(responses.len(), 24);
            assert!(responses.iter().all(|h| h.len() == len));
            assert!(responses.iter().flatten().all(|x| x.is_finite()));
            // Every microphone hears the piano.
            assert!(responses.iter().map(|h| energy(h)).sum::<f64>() > 1e-3);
        }
    }
    for mode in [RoomMode::ImageSource, RoomMode::FreeField] {
        config.room.mode = mode;
        let result = compute_response(&config, &sources, SAMPLE_RATE).unwrap();
        assert!(
            result
                .impulse_responses
                .iter()
                .flatten()
                .flatten()
                .all(|x| x.is_finite())
        );
    }
}

#[test]
fn impossible_scenes_are_errors() {
    let config = Config::default();
    assert!(compute_response(&config, &[omni_source()], 0).is_err());
    let outside = SourceDescriptor {
        position: [20.0, 0.0, 0.0],
        ..omni_source()
    };
    assert!(compute_response(&config, &[outside], SAMPLE_RATE).is_err());
    // A histogram bin shorter than a sample.
    let mut fine = Config::default();
    fine.room.histogram_bin_s = 1e-6;
    assert!(compute_response(&fine, &[omni_source()], SAMPLE_RATE).is_err());
    // No sources: no responses, one empty list per microphone.
    let empty = compute_response(&config, &[], SAMPLE_RATE).unwrap();
    assert_eq!(empty.impulse_responses, vec![Vec::<Vec<f32>>::new(); 2]);
}

// ---------------------------------------------------------------------------
// The default room
// ---------------------------------------------------------------------------

#[test]
fn default_room_timing_and_reverberation() {
    let config = Config::default();
    let sources = piano_sources();
    assert_eq!(sources.len(), 24);
    let start = Instant::now();
    let result = compute_response(&config, &sources, SAMPLE_RATE).unwrap();
    let elapsed = start.elapsed().as_secs_f64();
    let len = result.impulse_responses[0][0].len();
    println!(
        "default room, 24 sources at 2 positions, 2 microphones, {} threads: \
         compute_response took {elapsed:.2} s; responses of {:.2} s",
        rayon::current_num_threads(),
        len as f64 / FS
    );

    let signals = vec![vec![0.25f32; 10 * SAMPLE_RATE as usize]; 24];
    let output = InstrumentOutput {
        sample_rate: SAMPLE_RATE,
        sources: sources.clone(),
        signals,
    };
    let start = Instant::now();
    let pressure = apply(&result, &output).unwrap();
    println!(
        "apply on 10 s of 24 source signals took {:.2} s",
        start.elapsed().as_secs_f64()
    );
    assert_eq!(pressure[0].len(), 10 * SAMPLE_RATE as usize + len - 1);

    // Reverberation time per band, from an omnidirectional source and
    // microphone at the default places.
    let mut omni = config.clone();
    omni.room.microphones = vec![omni_microphone(config.room.microphones[0].position_m)];
    let h = response(&omni);
    let size = config.room.dimensions_m;
    let volume = size[0] * size[1] * size[2];
    let areas = [
        (&config.room.surfaces.x_min, size[1] * size[2]),
        (&config.room.surfaces.x_max, size[1] * size[2]),
        (&config.room.surfaces.y_min, size[0] * size[2]),
        (&config.room.surfaces.y_max, size[0] * size[2]),
        (&config.room.surfaces.floor, size[0] * size[1]),
        (&config.room.surfaces.ceiling, size[0] * size[1]),
    ];
    let surface: f64 = areas.iter().map(|a| a.1).sum();
    let air = super::air::band_attenuation_db_per_m(&config.air);
    println!("default room: band, T30, T20, Eyring with the mean absorption");
    let mut mid = Vec::new();
    for band in 0..BAND_COUNT {
        let filtered = octave_band(&h, FS, band);
        let t30 = reverberation_time(&filtered, FS, -5.0, -35.0);
        let t20 = reverberation_time(&filtered, FS, -5.0, -25.0);
        let mean_absorption = areas
            .iter()
            .map(|(name, area)| config.room.materials[*name].absorption[band] * area)
            .sum::<f64>()
            / surface;
        let eyring = eyring_time(
            volume,
            surface,
            mean_absorption,
            air[band],
            config.air.sound_speed(),
        );
        println!(
            "  {:>6} Hz  {t30:.2} s  {t20:.2} s  {eyring:.2} s",
            BAND_CENTERS_HZ[band]
        );
        if band == 3 || band == 4 {
            mid.push(t30);
        }
    }
    // A recital room: about one second at mid frequencies.
    let mid = (mid[0] + mid[1]) / 2.0;
    println!("  mean of 500 Hz and 1 kHz: {mid:.2} s");
    assert!((0.9..1.2).contains(&mid), "mid-frequency T30 {mid} s");
    assert!(elapsed < 60.0);

    // The level over time must not depend on the order at which the image
    // sources hand over to the rays.
    let reference = high_pass(&h, FS, COMPARISON_CUTOFF_HZ);
    let reference_levels = short_time_levels(&reference, 0.02, 0.6);
    for order in [0, 3] {
        omni.room.image_source_order = order;
        let other = high_pass(&response(&omni), FS, COMPARISON_CUTOFF_HZ);
        let worst = short_time_levels(&other, 0.02, 0.6)
            .iter()
            .zip(&reference_levels)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        println!(
            "default room: image-source order {order} against 10, 20 ms windows within {worst:.2} dB"
        );
        assert!(worst < 2.0);
    }
}

/// Timing of the default room without the help of other cores, for
/// reference. Slow in a debug build, hence not run by default.
#[test]
#[ignore]
fn default_room_timing_on_one_thread() {
    let config = Config::default();
    let sources = piano_sources();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for mode in [RoomMode::Full, RoomMode::ImageSource, RoomMode::FreeField] {
        let mut config = config.clone();
        config.room.mode = mode;
        let start = Instant::now();
        let result = pool.install(|| compute_response(&config, &sources, SAMPLE_RATE).unwrap());
        println!(
            "default room, {mode:?}, one thread: compute_response took {:.2} s; responses of {:.2} s",
            start.elapsed().as_secs_f64(),
            result.impulse_responses[0][0].len() as f64 / FS
        );
    }
    let result = compute_response(&config, &sources, SAMPLE_RATE).unwrap();
    let output = InstrumentOutput {
        sample_rate: SAMPLE_RATE,
        sources: sources.clone(),
        signals: vec![vec![0.25f32; 60 * SAMPLE_RATE as usize]; 24],
    };
    for threads in [1, rayon::current_num_threads()] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let start = Instant::now();
        pool.install(|| apply(&result, &output).unwrap());
        println!(
            "apply on 60 s of 24 source signals, {threads} thread(s): {:.2} s",
            start.elapsed().as_secs_f64()
        );
    }
}
