//! The stereo image: how alike the two channels are.
//!
//! Everything else is measured on the mono mix, which hides the stereo
//! image. The correlation between the channels and the share of the "side"
//! signal reflect the microphone setup and the diffuseness of the room, so
//! they show whether the room model spreads the sound the way the recording
//! does.

use serde::{Deserialize, Serialize};

use crate::audio::Sound;

use super::stats::power_db;

/// Stereo image of candidate and reference. A value is `None` when the
/// sound it describes has fewer than two channels.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct StereoMetrics {
    /// Correlation coefficient between the first two channels of the reference, −1 to 1 (information; 1 is mono).
    pub reference_correlation: Option<f64>,
    /// Correlation coefficient between the first two channels of the candidate, −1 to 1 (compare with the reference).
    pub candidate_correlation: Option<f64>,
    /// Candidate's inter-channel correlation minus the reference's; 0 is best, positive means the candidate's image is too narrow.
    pub correlation_error: Option<f64>,
    /// Energy of the side signal (L−R) relative to the mid signal (L+R) in the reference, dB (information; lower is narrower).
    pub reference_width_db: Option<f64>,
    /// Energy of the side signal relative to the mid signal in the candidate, dB (compare with the reference).
    pub candidate_width_db: Option<f64>,
    /// Candidate's side-to-mid ratio minus the reference's, dB; 0 is best, positive means the candidate's image is too wide.
    pub width_error_db: Option<f64>,
}

/// `(correlation, side-to-mid ratio in dB)` of the first two channels.
fn image(sound: &Sound) -> Option<(f64, f64)> {
    let (left, right) = (sound.channels.first()?, sound.channels.get(1)?);
    let (mut ll, mut rr, mut lr) = (0.0f64, 0.0f64, 0.0f64);
    for (&l, &r) in left.iter().zip(right) {
        let (l, r) = (l as f64, r as f64);
        ll += l * l;
        rr += r * r;
        lr += l * r;
    }
    if ll <= 0.0 || rr <= 0.0 {
        return None;
    }
    let mid = ll + rr + 2.0 * lr;
    let side = ll + rr - 2.0 * lr;
    // Identical channels have no side signal at all; keep the ratio finite.
    let width_db = (power_db(side.max(0.0)) - power_db(mid.max(0.0))).clamp(-100.0, 100.0);
    Some(((lr / (ll * rr).sqrt()).clamp(-1.0, 1.0), width_db))
}

/// Compare the stereo images. `None` when neither sound is stereo.
pub fn stereo_metrics(reference: &Sound, candidate: &Sound) -> Option<StereoMetrics> {
    let (r, c) = (image(reference), image(candidate));
    if r.is_none() && c.is_none() {
        return None;
    }
    let difference = |c: Option<f64>, r: Option<f64>| Some(c? - r?);
    Some(StereoMetrics {
        reference_correlation: r.map(|v| v.0),
        candidate_correlation: c.map(|v| v.0),
        correlation_error: difference(c.map(|v| v.0), r.map(|v| v.0)),
        reference_width_db: r.map(|v| v.1),
        candidate_width_db: c.map(|v| v.1),
        width_error_db: difference(c.map(|v| v.1), r.map(|v| v.1)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn correlation_and_width_of_simple_images() {
        let a: Vec<f32> = (0..4800).map(|i| (i as f32 * 0.05).sin()).collect();
        let b: Vec<f32> = (0..4800).map(|i| (i as f32 * 0.05).cos()).collect();
        let mono = Sound::mono(48_000, a.clone());
        let dual = Sound::new(48_000, vec![a.clone(), a.clone()]).unwrap();
        let wide = Sound::new(48_000, vec![a.clone(), b]).unwrap();
        assert!(stereo_metrics(&mono, &mono).is_none());
        let metrics = stereo_metrics(&wide, &dual).unwrap();
        assert!(metrics.reference_correlation.unwrap().abs() < 0.02);
        assert!((metrics.candidate_correlation.unwrap() - 1.0).abs() < 1e-9);
        // Uncorrelated channels of equal level: side and mid are equal.
        assert!(metrics.reference_width_db.unwrap().abs() < 0.2);
        assert!(metrics.width_error_db.unwrap() < -50.0);
        // A mono candidate leaves the differences undefined.
        let metrics = stereo_metrics(&wide, &mono).unwrap();
        assert!(metrics.candidate_correlation.is_none() && metrics.correlation_error.is_none());
    }
}
