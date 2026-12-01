//! Reproducible random numbers: independent streams derived from one seed.

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// The generator used throughout the room simulation.
pub(crate) type Generator = ChaCha8Rng;

fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A generator for the stream named by `path` under `seed`. Different paths
/// give unrelated sequences, and the sequence of a path does not depend on
/// which other streams are used or on the order of use, so results do not
/// depend on how the work is spread over threads.
pub(crate) fn stream(seed: u64, path: &[u64]) -> Generator {
    let mut state = splitmix64(seed);
    for &step in path {
        state = splitmix64(state ^ splitmix64(step));
    }
    Generator::seed_from_u64(state)
}

/// Fill `out` with independent standard normal samples (Box-Muller).
pub(crate) fn fill_gaussian(rng: &mut Generator, out: &mut [f64]) {
    for pair in out.chunks_mut(2) {
        // 1 − u lies in (0, 1], which keeps the logarithm finite.
        let radius = (-2.0 * (1.0 - rng.random::<f64>()).ln()).sqrt();
        let angle = std::f64::consts::TAU * rng.random::<f64>();
        pair[0] = radius * angle.cos();
        if let Some(second) = pair.get_mut(1) {
            *second = radius * angle.sin();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_are_reproducible_and_distinct() {
        let draw = |seed, path: &[u64]| stream(seed, path).random::<u64>();
        assert_eq!(draw(1, &[2, 3]), draw(1, &[2, 3]));
        assert_ne!(draw(1, &[2, 3]), draw(1, &[3, 2]));
        assert_ne!(draw(1, &[2, 3]), draw(2, &[2, 3]));
        assert_ne!(draw(1, &[2]), draw(1, &[2, 0]));
    }

    #[test]
    fn gaussian_samples_have_unit_variance() {
        let mut samples = vec![0.0; 200_001];
        fill_gaussian(&mut stream(5, &[]), &mut samples);
        let n = samples.len() as f64;
        let mean = samples.iter().sum::<f64>() / n;
        let variance = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
        let fourth = samples.iter().map(|x| (x - mean).powi(4)).sum::<f64>() / n;
        assert!(mean.abs() < 0.01);
        assert!((variance - 1.0).abs() < 0.02);
        // The fourth moment of a normal distribution is 3σ⁴.
        assert!((fourth - 3.0).abs() < 0.1);
    }
}
