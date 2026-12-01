//! Fixtures and measurement tools shared by the room tests.

use realfft::RealFftPlanner;

use crate::config::{BAND_CENTERS_HZ, BAND_COUNT, Config, Material, Microphone, MicrophonePattern};
use crate::stage::SourceDescriptor;

/// A box whose six walls share one material with the same coefficients in
/// every band, without air absorption, with one omnidirectional microphone.
/// Source and microphone sit at unrelated positions well away from the walls
/// (for rooms of a few metres), so that no two reflections coincide.
pub(crate) fn box_config(dimensions: [f64; 3], absorption: f64, scattering: f64) -> Config {
    let mut config = Config::default();
    let room = &mut config.room;
    room.dimensions_m = dimensions;
    room.materials.insert(
        "wall".into(),
        Material {
            absorption: [absorption; BAND_COUNT],
            scattering: [scattering; BAND_COUNT],
        },
    );
    let s = &mut room.surfaces;
    for name in [
        &mut s.floor,
        &mut s.ceiling,
        &mut s.x_min,
        &mut s.x_max,
        &mut s.y_min,
        &mut s.y_max,
    ] {
        *name = "wall".into();
    }
    room.piano.position_m = [
        0.3 * dimensions[0],
        0.42 * dimensions[1],
        0.37 * dimensions[2],
    ];
    room.piano.yaw_deg = 0.0;
    room.microphones = vec![omni_microphone([
        0.68 * dimensions[0],
        0.61 * dimensions[1],
        0.56 * dimensions[2],
    ])];
    room.air_absorption = false;
    config
}

/// An omnidirectional microphone.
pub(crate) fn omni_microphone(position_m: [f64; 3]) -> Microphone {
    Microphone {
        position_m,
        pattern: MicrophonePattern::Omni,
        yaw_deg: 0.0,
        pitch_deg: 0.0,
    }
}

/// The only source of its panel, hence omnidirectional, at the piano position.
pub(crate) fn omni_source() -> SourceDescriptor {
    SourceDescriptor {
        panel: 0,
        position: [0.0; 3],
        direction: [0.0, 0.0, 1.0],
    }
}

/// Sum of squares.
pub(crate) fn energy(samples: &[f32]) -> f64 {
    samples.iter().map(|&x| (x as f64).powi(2)).sum()
}

/// Filter a response with a real, non-negative frequency response (zero
/// phase).
fn filtered(response: &[f32], sample_rate: f64, gain: impl Fn(f64) -> f64) -> Vec<f32> {
    let len = (response.len() + sample_rate as usize / 2).next_power_of_two();
    let mut planner = RealFftPlanner::<f64>::new();
    let forward = planner.plan_fft_forward(len);
    let inverse = planner.plan_fft_inverse(len);
    let mut time = vec![0.0; len];
    for (slot, &x) in time.iter_mut().zip(response) {
        *slot = x as f64;
    }
    let mut spectrum = forward.make_output_vec();
    forward.process(&mut time, &mut spectrum).unwrap();
    for (bin, value) in spectrum.iter_mut().enumerate() {
        *value *= gain(bin as f64 * sample_rate / len as f64);
    }
    inverse.process(&mut spectrum, &mut time).unwrap();
    time[..response.len()]
        .iter()
        .map(|&x| (x / len as f64) as f32)
        .collect()
}

/// The part of a response inside one octave band: a zero-phase band-pass
/// filter with the magnitude of an eighth-order Butterworth filter and its
/// half-power points at `centre/√2` and `centre·√2`. Its smooth edges keep its
/// own ringing far below the decay being measured.
pub(crate) fn octave_band(response: &[f32], sample_rate: f64, band: usize) -> Vec<f32> {
    let centre = BAND_CENTERS_HZ[band];
    // Centre frequency over bandwidth of an octave.
    let q = std::f64::consts::SQRT_2;
    filtered(response, sample_rate, |frequency| {
        if frequency <= 0.0 {
            return 0.0;
        }
        let detuning = q * (frequency / centre - centre / frequency);
        1.0 / (1.0 + detuning.powi(8)).sqrt()
    })
}

/// The part of a response above `cutoff_hz` (fourth-order Butterworth
/// magnitude, zero phase).
///
/// Mirror reflections all have the same sign, so a dense run of them has a
/// mean value that grows with their density: the image sources of a box add
/// a slowly varying pressure offset (the room acting as a pressure chamber,
/// and below it the lowest room modes). That part carries no information
/// about the energy of the reflections, so comparisons of energy leave it
/// out.
pub(crate) fn high_pass(response: &[f32], sample_rate: f64, cutoff_hz: f64) -> Vec<f32> {
    filtered(response, sample_rate, |frequency| {
        let ratio = frequency / cutoff_hz;
        (ratio.powi(8) / (1.0 + ratio.powi(8))).sqrt()
    })
}

/// Schroeder's backward integration: `curve[n]` is the energy of the response
/// from sample `n` up to (not including) sample `end`.
pub(crate) fn decay_curve(response: &[f32], end: usize) -> Vec<f64> {
    let end = end.min(response.len());
    let mut curve = vec![0.0; end];
    let mut remaining = 0.0;
    for n in (0..end).rev() {
        remaining += (response[n] as f64).powi(2);
        curve[n] = remaining;
    }
    curve
}

/// Reverberation time (the time for a 60 dB decay) from the slope of the
/// decay curve between `from_db` and `to_db` below its start, by a straight
/// line fitted to the level. `(-5, -35)` gives T30.
pub(crate) fn reverberation_time(
    response: &[f32],
    sample_rate: f64,
    from_db: f64,
    to_db: f64,
) -> f64 {
    let curve = decay_curve(response, response.len());
    let total = curve[0];
    let level = |n: usize| 10.0 * (curve[n] / total).log10();
    let first = (0..curve.len())
        .find(|&n| level(n) <= from_db)
        .expect("decays to the upper level");
    let last = (first..curve.len())
        .find(|&n| level(n) <= to_db)
        .expect("decays to the lower level");
    // Least-squares slope of level against time.
    let count = (last - first) as f64;
    let mean_t = (first + last - 1) as f64 / 2.0;
    let mean_l = (first..last).map(level).sum::<f64>() / count;
    let mut covariance = 0.0;
    let mut variance = 0.0;
    for n in first..last {
        let dt = n as f64 - mean_t;
        covariance += dt * (level(n) - mean_l);
        variance += dt * dt;
    }
    let db_per_sample = covariance / variance;
    -60.0 / (db_per_sample * sample_rate)
}

/// Eyring's reverberation time for a room of volume `volume` whose surfaces
/// of total area `surface` have the mean absorption coefficient `absorption`,
/// with air absorption `air_db_per_m`:
/// `T = 24·ln 10 / c · V / (−S·ln(1 − ᾱ) + 4·m·V)`, `m` being the energy
/// attenuation of air in nepers per metre.
pub(crate) fn eyring_time(
    volume: f64,
    surface: f64,
    absorption: f64,
    air_db_per_m: f64,
    sound_speed: f64,
) -> f64 {
    let m = air_db_per_m * std::f64::consts::LN_10 / 10.0;
    24.0 * std::f64::consts::LN_10 / sound_speed * volume
        / (-surface * (1.0 - absorption).ln() + 4.0 * m * volume)
}
