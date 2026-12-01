//! Pitch content: a sanity check that the right notes sound at the right
//! times, from the energy in semitone-wide bands.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

use super::spectral::{FilterBank, Spectrogram};
use super::stats::cosine_similarity;

/// Settings of the pitch-content comparison.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct PitchConfig {
    /// Analysis window, seconds. Semitone bands are narrow, so it is long.
    pub window_s: f64,
    /// Time between frames, seconds.
    pub hop_s: f64,
    /// Lowest semitone band, as a MIDI key number. Below about A2 the bands
    /// are narrower than the analysis can resolve.
    pub min_key: u8,
    /// Highest semitone band, as a MIDI key number.
    pub max_key: u8,
    /// Frequency of A4 that the bands are centred on, Hz.
    pub a4_hz: f64,
}

impl Default for PitchConfig {
    fn default() -> Self {
        PitchConfig {
            window_s: 0.186,
            hop_s: 0.046,
            min_key: 45,
            max_key: 108,
            a4_hz: 440.0,
        }
    }
}

impl PitchConfig {
    pub fn validate(&self) -> Result<()> {
        if !(self.window_s > 0.0 && self.window_s <= 2.0 && self.hop_s > 0.0 && self.hop_s <= 1.0) {
            return Err(Error::Config(
                "metrics.pitch: window_s must lie in (0, 2] and hop_s in (0, 1]".into(),
            ));
        }
        if self.min_key >= self.max_key || self.max_key > 127 {
            return Err(Error::Config(
                "metrics.pitch: need min_key < max_key <= 127".into(),
            ));
        }
        if !(self.a4_hz > 300.0 && self.a4_hz < 600.0) {
            return Err(Error::Config(
                "metrics.pitch.a4_hz is outside 300..600".into(),
            ));
        }
        Ok(())
    }
}

/// Similarity of the pitch content of candidate and reference.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct PitchMetrics {
    /// Cosine similarity of the 12 pitch-class (chroma) energies per frame, averaged over the frames in which the reference is active; higher is better, 1 is perfect. Independent of gain.
    pub chroma_similarity: f64,
    /// Cosine similarity of the semitone-band magnitudes per frame (octaves kept apart), averaged the same way; higher is better, 1 is perfect. Independent of gain.
    pub semitone_similarity: f64,
}

/// Compare the pitch content of two signals of equal length.
pub fn pitch_metrics(
    reference: &[f64],
    candidate: &[f64],
    sample_rate: f64,
    config: &PitchConfig,
) -> PitchMetrics {
    let ref_spec =
        Spectrogram::with_window_s(reference, sample_rate, config.window_s, config.hop_s);
    let cand_spec =
        Spectrogram::with_window_s(candidate, sample_rate, config.window_s, config.hop_s);
    let quarter_tone = 2f64.powf(1.0 / 24.0);
    let limit = 0.49 * sample_rate;
    // (pitch class, band edges) of every semitone band below the limit.
    let keys: Vec<(usize, (f64, f64))> = (config.min_key..=config.max_key)
        .filter_map(|key| {
            let centre = config.a4_hz * 2f64.powf((key as f64 - 69.0) / 12.0);
            let edges = (centre / quarter_tone, centre * quarter_tone);
            (edges.1 <= limit).then_some((key as usize % 12, edges))
        })
        .collect();
    if keys.is_empty() {
        return PitchMetrics::default();
    }
    let edges: Vec<(f64, f64)> = keys.iter().map(|k| k.1).collect();
    let bank = FilterBank::rectangular(ref_spec.bins(), ref_spec.bin_hz(), &edges);
    let count = bank.len();
    let ref_bands = ref_spec.band_powers(&bank);
    let cand_bands = cand_spec.band_powers(&bank);
    let frames = ref_spec.frames().min(cand_spec.frames());

    let frame_total: Vec<f64> = ref_bands
        .chunks(count)
        .map(|row| row.iter().sum::<f64>())
        .collect();
    let threshold = frame_total.iter().fold(0.0, |m: f64, &v| m.max(v)) * 1e-5;
    let fold = |row: &[f64]| -> [f64; 12] {
        let mut chroma = [0.0; 12];
        for (p, (class, _)) in row.iter().zip(&keys) {
            chroma[*class] += p;
        }
        chroma.map(f64::sqrt)
    };
    let (mut chroma_sum, mut semitone_sum, mut used) = (0.0, 0.0, 0usize);
    for i in 0..frames {
        if frame_total[i] <= threshold {
            continue;
        }
        let r = &ref_bands[i * count..(i + 1) * count];
        let c = &cand_bands[i * count..(i + 1) * count];
        chroma_sum += cosine_similarity(&fold(r), &fold(c));
        let r_mag: Vec<f64> = r.iter().map(|p| p.sqrt()).collect();
        let c_mag: Vec<f64> = c.iter().map(|p| p.sqrt()).collect();
        semitone_sum += cosine_similarity(&r_mag, &c_mag);
        used += 1;
    }
    if used == 0 {
        return PitchMetrics::default();
    }
    PitchMetrics {
        chroma_similarity: chroma_sum / used as f64,
        semitone_similarity: semitone_sum / used as f64,
    }
}
