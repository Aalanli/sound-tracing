//! Pairing the note measurements of reference and candidate and summarizing
//! the differences per register.

use serde::{Deserialize, Serialize};

use super::NotesConfig;
use super::measure::{NoteMeasurement, PartialMeasurement};
use super::plan::{NotePlan, PlannedNote};
use crate::metrics::score::key_name;
use crate::metrics::stats::{finite, fit_line_unweighted, least_squares, median};

/// A partial profile is compared when both signals share this many partials.
const MIN_PROFILE_PARTIALS: usize = 3;
/// Decay rates below this are too close to zero to form a ratio, dB/s.
const MIN_DECAY_RATE: f64 = 0.5;
/// A slope against velocity needs this many notes ...
const MIN_SLOPE_NOTES: usize = 10;
/// ... with velocities spread at least this widely (standard deviation).
const MIN_VELOCITY_SPREAD: f64 = 5.0;
/// A partial number enters the fits against velocity when it was found in
/// at least this fraction of the notes that gave a clear view of it.
const MIN_DETECTION_RATE: f64 = 0.9;

/// Note-level comparison of one register (or of the whole keyboard).
///
/// "Reference" and "candidate" values are measured in each signal on its
/// own; errors and ratios compare the two note by note, over the notes and
/// partials that could be measured in both. A value is `None` when too
/// little could be measured.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct RegisterStats {
    /// Name of the register, such as `C4-B4`.
    pub label: String,
    /// Lowest key of the register (MIDI number).
    pub low_key: u8,
    /// Highest key of the register (MIDI number).
    pub high_key: u8,
    /// Number of notes the MIDI has in this register within the excerpt (count).
    pub notes: usize,
    /// Partials of those notes within the analysed frequency range (count).
    pub partials: usize,
    /// Of those, the partials that no other sounding note comes close to, according to the MIDI (count; information on how much the music lets through).
    pub clean_partials: usize,
    /// Notes with at least one trusted partial in the reference (count; more is better).
    pub reference_usable_notes: usize,
    /// Notes with at least one trusted partial in the candidate (count; more is better).
    pub candidate_usable_notes: usize,
    /// Notes with at least one partial trusted in both signals (count; more is better).
    pub paired_notes: usize,
    /// Partials free of interference and clear of the noise in the reference (count).
    pub reference_usable_partials: usize,
    /// Partials free of interference and clear of the noise in the candidate (count).
    pub candidate_usable_partials: usize,
    /// Partials trusted in both signals (count; more is better).
    pub paired_partials: usize,
    /// Fraction of the reference's trusted partials that the candidate also has, 0 to 1; higher is better (low: the candidate lacks partials, for example it is too dull).
    pub partial_recall: Option<f64>,
    /// Fraction of the candidate's trusted partials that the reference also has, 0 to 1; higher is better (low: the candidate has partials the recording lacks, for example it is too bright).
    pub partial_precision: Option<f64>,
    /// Median deviation of the first partial from equal temperament in the reference, cents (information).
    pub reference_tuning_cents: Option<f64>,
    /// Median deviation of the first partial from equal temperament in the candidate, cents (compare with the reference).
    pub candidate_tuning_cents: Option<f64>,
    /// Median over notes of the candidate's tuning deviation minus the reference's, cents; 0 is best, positive means the candidate is sharp.
    pub tuning_error_cents: Option<f64>,
    /// Median over notes of the absolute tuning difference, cents; lower is better.
    pub tuning_abs_error_cents: Option<f64>,
    /// Median fitted inharmonicity coefficient B in the reference, dimensionless (information).
    pub reference_inharmonicity: Option<f64>,
    /// Median fitted inharmonicity coefficient B in the candidate, dimensionless (compare with the reference).
    pub candidate_inharmonicity: Option<f64>,
    /// Median over notes of the candidate's B over the reference's; 1 is best, above 1 means the candidate's strings are too stiff.
    pub inharmonicity_ratio: Option<f64>,
    /// Median over notes of the RMS difference between the partial level profiles just after the onset, after removing the mean level difference, dB; lower is better.
    pub partial_profile_error_db: Option<f64>,
    /// Median over notes of the slope of the partial level difference against partial number, dB per octave; 0 is best, positive means the candidate's upper partials are too strong.
    pub partial_tilt_db_per_octave: Option<f64>,
    /// Median decay rate of the partials in the reference while the note is held, dB/s (information).
    pub reference_decay_db_per_s: Option<f64>,
    /// Median decay rate of the partials in the candidate, dB/s (compare with the reference).
    pub candidate_decay_db_per_s: Option<f64>,
    /// Median over partials of the candidate's decay rate minus the reference's, dB/s; 0 is best, positive means the candidate dies away too fast.
    pub decay_error_db_per_s: Option<f64>,
    /// Median over partials of the candidate's decay rate over the reference's; 1 is best.
    pub decay_ratio: Option<f64>,
    /// Median 10-to-90 % rise time of notes with an undisturbed onset in the reference, ms (information).
    pub reference_attack_ms: Option<f64>,
    /// Median 10-to-90 % rise time in the candidate, ms (compare with the reference).
    pub candidate_attack_ms: Option<f64>,
    /// Median over notes of the candidate's rise time minus the reference's, ms; 0 is best, positive means the candidate's attack is too slow.
    pub attack_error_ms: Option<f64>,
    /// Median spectral centroid of the trusted partials just after the onset in the reference, in multiples of the note's fundamental (information).
    pub reference_centroid: Option<f64>,
    /// Median spectral centroid in the candidate, in multiples of the fundamental (compare with the reference).
    pub candidate_centroid: Option<f64>,
    /// Median over notes of the candidate's spectral centroid over the reference's, both taken over the partials trusted in both; 1 is best, above 1 means the candidate is brighter.
    pub centroid_ratio: Option<f64>,
    /// Rise of the reference's partial levels with MIDI velocity, dB over the full velocity range (information: the dynamic range).
    pub reference_level_slope_db: Option<f64>,
    /// Rise of the candidate's partial levels with velocity, dB over the full velocity range (compare with the reference).
    pub candidate_level_slope_db: Option<f64>,
    /// Candidate's level slope minus the reference's, dB over the full velocity range; 0 is best, positive means the candidate's dynamics are too wide.
    pub level_slope_error_db: Option<f64>,
    /// How much more the reference's upper partials gain with velocity than its lower ones: change of the spectral slope in dB per octave of partial number over the full velocity range (information: the "louder is brighter" law; positive means louder is brighter).
    pub reference_brightness_slope_db_per_octave: Option<f64>,
    /// The same for the candidate, dB per octave over the full velocity range (compare with the reference).
    pub candidate_brightness_slope_db_per_octave: Option<f64>,
    /// Candidate's brightness slope minus the reference's, dB per octave over the full velocity range; 0 is best, positive means the candidate brightens too much with velocity.
    pub brightness_slope_error_db_per_octave: Option<f64>,
}

/// The note-level metrics of a comparison.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct NoteMetrics {
    /// Lag of the note onsets in the reference behind the MIDI that was found and removed, ms (information).
    pub reference_midi_offset_ms: f64,
    /// Lag of the note onsets in the candidate behind the MIDI that was found and removed, ms (information).
    pub candidate_midi_offset_ms: f64,
    /// All registers together.
    pub overall: RegisterStats,
    /// One entry per register, low to high.
    pub registers: Vec<RegisterStats>,
}

struct Pair<'a> {
    note: &'a PlannedNote,
    reference: &'a NoteMeasurement,
    candidate: &'a NoteMeasurement,
    register: usize,
}

/// `(low, high)` keys of the registers defined by `edges`.
fn register_ranges(edges: &[u8]) -> Vec<(u8, u8)> {
    let mut lows = vec![21u8];
    lows.extend(edges.iter().copied().filter(|&e| e > 21 && e <= 108));
    lows.iter()
        .enumerate()
        .map(|(i, &low)| (low, lows.get(i + 1).map_or(108, |&next| next - 1)))
        .collect()
}

/// The level of one partial of one note, for the fit against velocity.
struct LevelObservation {
    /// Observations are only compared within a group: the same partial
    /// number in the same register.
    group: usize,
    velocity: f64,
    /// log2 of the partial number.
    octave: f64,
    key: f64,
    /// Level of the partial; `None` when the note gave a clear view of the
    /// partial but it was not found.
    level_db: Option<f64>,
}

/// Add the partials of a note to the observations; returns 1 if it had any.
fn level_observations(
    pair: &Pair,
    measurement: &NoteMeasurement,
    out: &mut Vec<LevelObservation>,
) -> usize {
    let found = measurement.partials.iter().map(|p| (p.n, Some(p.level_db)));
    let missed = measurement.undetected.iter().map(|&(n, _)| (n, None));
    for (n, level_db) in found.chain(missed) {
        out.push(LevelObservation {
            group: pair.register * 1024 + n,
            velocity: pair.note.velocity as f64,
            octave: (n as f64).log2(),
            key: pair.note.key as f64,
            level_db,
        });
    }
    usize::from(!measurement.partials.is_empty())
}

/// How partial levels grow with velocity: `(level slope, brightness slope)`.
///
/// The model is `level = aₙ + (β + γ·(log2 n − ō))·velocity + κ·key`, with
/// an offset `aₙ` of its own for every partial number in every register and
/// `ō` the mean of `log2 n` over the observations. It is fitted to all
/// trusted partials at once, so that notes of which only some partials
/// could be measured still contribute. `β` is the gain per velocity step of
/// a partial in the middle of those observed (where the data determine it
/// best) and `γ` what each octave of partial number adds to it; both are
/// returned multiplied by the 127 steps of the velocity range.
///
/// A partial that is too weak to be found is missing from soft notes and
/// present in loud ones, which would make its level seem to depend less on
/// velocity than it does. So a partial number only takes part when it was
/// found in nearly all the notes that gave a clear view of it. The slopes
/// need many notes with varied velocities to be more than noise.
fn velocity_law(observations: &[LevelObservation], notes: usize) -> (Option<f64>, Option<f64>) {
    if notes < MIN_SLOPE_NOTES {
        return (None, None);
    }
    // Per group: sums of velocity, key and level over the partials that
    // were found, their number, and the number that were looked for.
    let mut sums: std::collections::HashMap<usize, (f64, f64, f64, usize, usize)> =
        Default::default();
    for o in observations {
        let s = sums.entry(o.group).or_default();
        s.4 += 1;
        if let Some(level) = o.level_db {
            *s = (s.0 + o.velocity, s.1 + o.key, s.2 + level, s.3 + 1, s.4);
        }
    }
    // Centre velocity, key and level within each group. A group with a
    // single observation holds no information, and one whose partial often
    // went unfound would mislead.
    let found: Vec<(&LevelObservation, f64)> = observations
        .iter()
        .filter_map(|o| Some((o, o.level_db?)))
        .filter(|(o, _)| {
            let (.., found, looked_for) = sums[&o.group];
            found >= 2 && found as f64 >= MIN_DETECTION_RATE * looked_for as f64
        })
        .collect();
    let mean_octave = found.iter().map(|(o, _)| o.octave).sum::<f64>() / found.len().max(1) as f64;
    let (mut dv, mut dv_octave, mut dk, mut dy) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut low_octave, mut high_octave) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(o, level) in &found {
        let (sv, sk, sy, count, _) = sums[&o.group];
        let n = count as f64;
        dv.push(o.velocity - sv / n);
        dv_octave.push((o.velocity - sv / n) * (o.octave - mean_octave));
        dk.push(o.key - sk / n);
        dy.push(level - sy / n);
        low_octave = low_octave.min(o.octave);
        high_octave = high_octave.max(o.octave);
    }
    let spread = (dv.iter().map(|v| v * v).sum::<f64>() / dv.len().max(1) as f64).sqrt();
    if dv.len() < MIN_SLOPE_NOTES || spread < MIN_VELOCITY_SPREAD {
        return (None, None);
    }
    let scale = |slope: f64| finite(127.0 * slope);
    // The brightness term needs partials at least an octave apart.
    if high_octave - low_octave >= 1.0 {
        let fit = least_squares(&[&dv, &dv_octave, &dk], &dy)
            .or_else(|| least_squares(&[&dv, &dv_octave], &dy));
        if let Some(fit) = fit {
            return (scale(fit[0]), scale(fit[1]));
        }
    }
    let fit = least_squares(&[&dv, &dk], &dy).or_else(|| least_squares(&[&dv], &dy));
    (fit.and_then(|fit| scale(fit[0])), None)
}

/// Power-weighted mean frequency of some partials, in multiples of the
/// note's nominal frequency.
fn centroid<'a>(
    partials: impl Iterator<Item = &'a PartialMeasurement>,
    nominal_hz: f64,
) -> Option<f64> {
    let (mut weighted, mut total) = (0.0, 0.0);
    for partial in partials {
        let power = 10f64.powf(partial.level_db / 10.0);
        weighted += partial.frequency_hz / nominal_hz * power;
        total += power;
    }
    (total > 0.0).then(|| weighted / total)
}

fn difference(candidate: Option<f64>, reference: Option<f64>) -> Option<f64> {
    Some(candidate? - reference?)
}

fn register_stats(label: String, low_key: u8, high_key: u8, pairs: &[&Pair]) -> RegisterStats {
    let mut stats = RegisterStats {
        label,
        low_key,
        high_key,
        notes: pairs.len(),
        ..Default::default()
    };
    let (mut ref_tuning, mut cand_tuning, mut tuning_diff) = (Vec::new(), Vec::new(), Vec::new());
    let (mut ref_b, mut cand_b, mut b_ratio) = (Vec::new(), Vec::new(), Vec::new());
    let (mut profile, mut tilt) = (Vec::new(), Vec::new());
    let (mut ref_decay, mut cand_decay) = (Vec::new(), Vec::new());
    let (mut decay_diff, mut decay_ratio) = (Vec::new(), Vec::new());
    let (mut ref_attack, mut cand_attack, mut attack_diff) = (Vec::new(), Vec::new(), Vec::new());
    let (mut ref_centroid, mut cand_centroid, mut centroid_ratio) =
        (Vec::new(), Vec::new(), Vec::new());
    let (mut ref_levels, mut cand_levels) = (Vec::new(), Vec::new());
    let (mut ref_level_notes, mut cand_level_notes) = (0, 0);

    for pair in pairs {
        let (r, c) = (pair.reference, pair.candidate);
        stats.partials += pair.note.partials.len();
        stats.clean_partials += pair.note.partials.iter().filter(|p| p.level_clean).count();
        stats.reference_usable_notes += usize::from(!r.partials.is_empty());
        stats.candidate_usable_notes += usize::from(!c.partials.is_empty());
        stats.reference_usable_partials += r.partials.len();
        stats.candidate_usable_partials += c.partials.len();

        // Partials measured in both signals.
        let shared: Vec<_> = r
            .partials
            .iter()
            .filter_map(|rp| c.partials.iter().find(|cp| cp.n == rp.n).map(|cp| (rp, cp)))
            .collect();
        stats.paired_partials += shared.len();
        stats.paired_notes += usize::from(!shared.is_empty());

        ref_tuning.extend(r.tuning_cents);
        cand_tuning.extend(c.tuning_cents);
        tuning_diff.extend(difference(c.tuning_cents, r.tuning_cents));

        ref_b.extend(r.inharmonicity);
        cand_b.extend(c.inharmonicity);
        if let (Some(rb), Some(cb)) = (r.inharmonicity, c.inharmonicity)
            && rb > 0.0
        {
            b_ratio.push(cb / rb);
        }

        ref_centroid.extend(r.centroid);
        cand_centroid.extend(c.centroid);
        if shared.len() >= MIN_PROFILE_PARTIALS {
            let diffs: Vec<f64> = shared
                .iter()
                .map(|(rp, cp)| cp.level_db - rp.level_db)
                .collect();
            let offset = diffs.iter().sum::<f64>() / diffs.len() as f64;
            let squares: f64 = diffs.iter().map(|d| (d - offset).powi(2)).sum();
            profile.push((squares / diffs.len() as f64).sqrt());
            // The tilt needs partials at least an octave apart.
            let (lowest, highest) = (shared[0].0.n, shared[shared.len() - 1].0.n);
            if highest >= 2 * lowest {
                let line = fit_line_unweighted(
                    shared
                        .iter()
                        .zip(&diffs)
                        .map(|((rp, _), &d)| ((rp.n as f64).log2(), d)),
                );
                tilt.extend(line.map(|l| l.slope));
            }
            // Brightness over the same partials in both signals.
            let nominal = pair.note.nominal_hz;
            let reference_centroid = centroid(shared.iter().map(|(rp, _)| *rp), nominal);
            let candidate_centroid = centroid(shared.iter().map(|(_, cp)| *cp), nominal);
            if let (Some(rc), Some(cc)) = (reference_centroid, candidate_centroid) {
                centroid_ratio.push(cc / rc);
            }
        }

        ref_decay.extend(r.partials.iter().filter_map(|p| p.decay_db_per_s));
        cand_decay.extend(c.partials.iter().filter_map(|p| p.decay_db_per_s));
        for (rp, cp) in &shared {
            if let (Some(rd), Some(cd)) = (rp.decay_db_per_s, cp.decay_db_per_s) {
                decay_diff.push(cd - rd);
                if rd > MIN_DECAY_RATE && cd > MIN_DECAY_RATE {
                    decay_ratio.push(cd / rd);
                }
            }
        }

        ref_attack.extend(r.attack_ms);
        cand_attack.extend(c.attack_ms);
        attack_diff.extend(difference(c.attack_ms, r.attack_ms));

        ref_level_notes += level_observations(pair, r, &mut ref_levels);
        cand_level_notes += level_observations(pair, c, &mut cand_levels);
    }

    let fraction = |part: usize, whole: usize| (whole > 0).then(|| part as f64 / whole as f64);
    stats.partial_recall = fraction(stats.paired_partials, stats.reference_usable_partials);
    stats.partial_precision = fraction(stats.paired_partials, stats.candidate_usable_partials);
    stats.reference_tuning_cents = median(&ref_tuning);
    stats.candidate_tuning_cents = median(&cand_tuning);
    stats.tuning_error_cents = median(&tuning_diff);
    stats.tuning_abs_error_cents = median(&tuning_diff.iter().map(|d| d.abs()).collect::<Vec<_>>());
    stats.reference_inharmonicity = median(&ref_b);
    stats.candidate_inharmonicity = median(&cand_b);
    stats.inharmonicity_ratio = median(&b_ratio);
    stats.partial_profile_error_db = median(&profile);
    stats.partial_tilt_db_per_octave = median(&tilt);
    stats.reference_decay_db_per_s = median(&ref_decay);
    stats.candidate_decay_db_per_s = median(&cand_decay);
    stats.decay_error_db_per_s = median(&decay_diff);
    stats.decay_ratio = median(&decay_ratio);
    stats.reference_attack_ms = median(&ref_attack);
    stats.candidate_attack_ms = median(&cand_attack);
    stats.attack_error_ms = median(&attack_diff);
    stats.reference_centroid = median(&ref_centroid);
    stats.candidate_centroid = median(&cand_centroid);
    stats.centroid_ratio = median(&centroid_ratio);
    let (level, brightness) = velocity_law(&ref_levels, ref_level_notes);
    stats.reference_level_slope_db = level;
    stats.reference_brightness_slope_db_per_octave = brightness;
    let (level, brightness) = velocity_law(&cand_levels, cand_level_notes);
    stats.candidate_level_slope_db = level;
    stats.candidate_brightness_slope_db_per_octave = brightness;
    stats.level_slope_error_db = difference(
        stats.candidate_level_slope_db,
        stats.reference_level_slope_db,
    );
    stats.brightness_slope_error_db_per_octave = difference(
        stats.candidate_brightness_slope_db_per_octave,
        stats.reference_brightness_slope_db_per_octave,
    );
    stats
}

/// Pair the measurements of reference and candidate (both from
/// [`super::measure_notes`] with the same plan) and summarize them per
/// register.
pub fn compare_notes(
    plan: &NotePlan,
    reference: &[NoteMeasurement],
    candidate: &[NoteMeasurement],
    reference_midi_offset_s: f64,
    candidate_midi_offset_s: f64,
    config: &NotesConfig,
) -> NoteMetrics {
    let ranges = register_ranges(&config.register_edges);
    let pairs: Vec<Pair> = plan
        .notes
        .iter()
        .zip(reference)
        .zip(candidate)
        .map(|((note, reference), candidate)| Pair {
            note,
            reference,
            candidate,
            register: ranges
                .iter()
                .position(|&(low, high)| (low..=high).contains(&note.key))
                .unwrap_or(0),
        })
        .collect();
    let registers = ranges
        .iter()
        .enumerate()
        .map(|(index, &(low, high))| {
            let members: Vec<&Pair> = pairs.iter().filter(|p| p.register == index).collect();
            register_stats(
                format!("{}-{}", key_name(low), key_name(high)),
                low,
                high,
                &members,
            )
        })
        .collect();
    let everything: Vec<&Pair> = pairs.iter().collect();
    NoteMetrics {
        reference_midi_offset_ms: 1000.0 * reference_midi_offset_s,
        candidate_midi_offset_ms: 1000.0 * candidate_midi_offset_s,
        overall: register_stats("all".into(), 21, 108, &everything),
        registers,
    }
}
