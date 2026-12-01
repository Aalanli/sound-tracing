//! The reverberant tail as noise shaped by the ray-traced energy histogram.
//!
//! Late reverberation is so dense that only its energy over time and
//! frequency matters. One sequence of white Gaussian noise `n` with unit
//! variance is split by the band filters, and each band is multiplied by an
//! envelope taken from that band's histogram:
//!
//! ```text
//! h_late[i] = Σ_b √(E_b(i) / M) · (w_b ∗ n)[i]
//! ```
//!
//! `E_b` is the energy of the bin around sample `i` (interpolated linearly
//! between bin centres) and `M` the number of samples per bin, so `E_b/M` is
//! the energy per sample.
//!
//! Levels: a histogram bin holds, for band `b`, the energy the response
//! would have in that bin if band `b`'s surface and air properties held at
//! all frequencies. When all bands agree on `E`, the band filters add up to
//! one and the bin receives `M` samples of variance `E/M`: energy `E`, as
//! measured. The image sources follow the same convention (a path whose band
//! gains all equal `g` is a pulse of energy `g²`) and use the same filters,
//! so the two parts of the response are on one scale in every band.

use crate::config::BAND_COUNT;

use super::bands::BandFilters;
use super::random::{self, Generator};
use super::ray_trace::BandEnergy;

/// Add shaped noise to `out`.
///
/// `histogram` holds the energy per bin and band in the units of
/// [`super::ray_trace`]; `samples_per_bin` relates bins to samples. No energy
/// is placed before sample `start` (the arrival of the direct sound), which
/// the first bin would otherwise smear ahead of it. `filters` must be at
/// least as long as `out`.
pub(crate) fn add_shaped_noise(
    histogram: &[BandEnergy],
    samples_per_bin: f64,
    start: usize,
    filters: &BandFilters,
    rng: &mut Generator,
    out: &mut [f64],
) {
    assert!(filters.len() >= out.len());
    let bins = histogram.len();
    let active: [bool; BAND_COUNT] =
        std::array::from_fn(|band| histogram.iter().any(|cell| cell[band] > 0.0));
    if bins == 0 || !active.contains(&true) {
        return;
    }

    // Noise over the whole filter length: the circular filtering then sees a
    // periodic signal without edges.
    let mut noise = vec![0.0; filters.len()];
    random::fill_gaussian(rng, &mut noise);

    let last_bin = (bins - 1) as f64;
    filters.split(&mut noise, &active, |band, part| {
        let energy = |bin: usize| histogram[bin][band];
        for (i, (sample, value)) in out.iter_mut().zip(part).enumerate().skip(start) {
            // Position in bins, with bin centres at whole numbers.
            let position = ((i as f64 + 0.5) / samples_per_bin - 0.5).clamp(0.0, last_bin);
            let below = position as usize;
            let above = (below + 1).min(bins - 1);
            let fraction = position - below as f64;
            let per_bin = energy(below) + fraction * (energy(above) - energy(below));
            *sample += (per_bin / samples_per_bin).sqrt() * value;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::room::bands::band_weight;

    fn flat(bins: usize, levels: BandEnergy) -> Vec<BandEnergy> {
        vec![levels; bins]
    }

    #[test]
    fn equal_bands_give_the_energy_of_the_histogram() {
        let sample_rate = 48_000.0;
        let filters = BandFilters::new(1 << 16, sample_rate);
        let samples_per_bin = 0.004 * sample_rate;
        // Energy 2 per bin for half a second, then 0.5.
        let mut histogram = flat(125, [2.0; BAND_COUNT]);
        histogram.extend(flat(125, [0.5; BAND_COUNT]));
        let mut out = vec![0.0; 48_000];
        let mut rng = random::stream(1, &[]);
        add_shaped_noise(&histogram, samples_per_bin, 0, &filters, &mut rng, &mut out);
        let energy = |range: std::ops::Range<usize>| out[range].iter().map(|x| x * x).sum::<f64>();
        // 100 bins well inside each half.
        let first = energy(2_400..21_600) / 100.0;
        let second = energy(26_400..45_600) / 100.0;
        println!("shaped noise: {first:.4} per bin for 2, {second:.4} per bin for 0.5");
        assert!((first / 2.0 - 1.0).abs() < 0.03);
        assert!((second / 0.5 - 1.0).abs() < 0.03);
    }

    #[test]
    fn each_band_follows_its_own_envelope() {
        let sample_rate = 48_000.0;
        let len = 1 << 16;
        let filters = BandFilters::new(len, sample_rate);
        let samples_per_bin = 0.004 * sample_rate;
        // Only the 1 kHz band carries energy.
        let mut levels = [0.0; BAND_COUNT];
        levels[4] = 3.0;
        let histogram = flat(400, levels);
        let mut out = vec![0.0; len];
        let mut rng = random::stream(2, &[]);
        add_shaped_noise(&histogram, samples_per_bin, 0, &filters, &mut rng, &mut out);
        let total: f64 = out.iter().map(|x| x * x).sum();
        // White noise of energy 3 per bin through the band filter keeps the
        // fraction ∫W² of it.
        let bins = len as f64 / samples_per_bin;
        let fraction = (0..=len / 2)
            .map(|k| band_weight(4, k as f64 * sample_rate / len as f64).powi(2))
            .sum::<f64>()
            / (len / 2) as f64;
        let expected = 3.0 * bins * fraction;
        assert!(
            (total / expected - 1.0).abs() < 0.05,
            "{total} against {expected}"
        );

        // And none of it lies outside the band's two octaves.
        let mut parts = [0.0; BAND_COUNT];
        filters.split(&mut out, &[true; BAND_COUNT], |band, part| {
            parts[band] = part.iter().map(|x| x * x).sum::<f64>();
        });
        assert!(parts[4] > 0.5 * total);
        for band in [0, 1, 2, 6, 7] {
            assert!(parts[band] < 1e-3 * total, "band {band}: {}", parts[band]);
        }
    }

    #[test]
    fn nothing_precedes_the_start_sample() {
        let filters = BandFilters::new(4096, 48_000.0);
        let histogram = flat(10, [1.0; BAND_COUNT]);
        let mut out = vec![0.0; 1500];
        let mut rng = random::stream(3, &[]);
        add_shaped_noise(&histogram, 192.0, 700, &filters, &mut rng, &mut out);
        assert!(out[..700].iter().all(|&x| x == 0.0));
        assert!(out[700..].iter().any(|&x| x != 0.0));
    }

    #[test]
    fn an_empty_histogram_adds_nothing() {
        let filters = BandFilters::new(1024, 48_000.0);
        let histogram = flat(10, [0.0; BAND_COUNT]);
        let mut out = vec![0.0; 1000];
        let mut rng = random::stream(4, &[]);
        add_shaped_noise(&histogram, 192.0, 0, &filters, &mut rng, &mut out);
        assert!(out.iter().all(|&x| x == 0.0));
    }
}
