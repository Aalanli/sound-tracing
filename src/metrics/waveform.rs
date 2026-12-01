//! Sample-by-sample comparison.
//!
//! These numbers are listed for completeness. Between a model and a recording
//! of a different instrument the phases of the partials are unrelated, so the
//! waveforms differ about as much as two unrelated signals of the same level
//! even when the sounds are alike.

use serde::{Deserialize, Serialize};

/// SI-SDR values are clamped to ± this many dB so that identical signals
/// (infinite ratio) and silence stay representable in JSON.
pub const SI_SDR_LIMIT_DB: f64 = 100.0;

/// Sample-by-sample differences between candidate and reference.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct WaveformMetrics {
    /// Mean squared sample difference, squared full-scale units; lower is better, 0 for identical signals. Depends on gain.
    pub mse: f64,
    /// Mean absolute sample difference, full-scale units; lower is better, 0 for identical signals. Depends on gain.
    pub mae: f64,
    /// Scale-invariant signal-to-distortion ratio, dB; higher is better (clamped to ±100). Independent of gain.
    pub si_sdr_db: f64,
    /// Energy of the difference relative to the energy of the reference, dB; lower is better (0 dB for silence, +3 dB for an unrelated signal of equal level). Depends on gain.
    pub error_to_signal_db: f64,
}

/// Compare two signals of equal length sample by sample.
pub fn waveform_metrics(reference: &[f64], candidate: &[f64]) -> WaveformMetrics {
    let n = reference.len().min(candidate.len()).max(1) as f64;
    let (mut squared, mut absolute, mut rr, mut cc, mut rc) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (&r, &c) in reference.iter().zip(candidate) {
        let d = c - r;
        squared += d * d;
        absolute += d.abs();
        rr += r * r;
        cc += c * c;
        rc += r * c;
    }
    // Project the candidate on the reference: the projection is the part
    // that counts as signal, the rest as distortion.
    let si_sdr_db = if rr > 0.0 && cc > 0.0 {
        let target = rc * rc / rr;
        let distortion = cc - target;
        if target <= 0.0 {
            -SI_SDR_LIMIT_DB
        } else if distortion <= 0.0 {
            SI_SDR_LIMIT_DB
        } else {
            (10.0 * (target / distortion).log10()).clamp(-SI_SDR_LIMIT_DB, SI_SDR_LIMIT_DB)
        }
    } else {
        -SI_SDR_LIMIT_DB
    };
    let error_to_signal_db = if rr > 0.0 && squared > 0.0 {
        (10.0 * (squared / rr).log10()).clamp(-SI_SDR_LIMIT_DB, SI_SDR_LIMIT_DB)
    } else {
        -SI_SDR_LIMIT_DB
    };
    WaveformMetrics {
        mse: squared / n,
        mae: absolute / n,
        si_sdr_db,
        error_to_signal_db,
    }
}
