//! The metrics as a list: names, units and which direction is better, for
//! reports, plus a flat view of a [`MetricsReport`] for aggregation.

use serde::Serialize;

use super::MetricsReport;

/// Which values of a metric are good.
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Better {
    /// The lower the better; zero is a perfect match.
    Lower,
    /// The higher the better.
    Higher,
    /// The closer to zero the better (signed error).
    Zero,
    /// The closer to one the better (ratio).
    One,
    /// Not a score: context for the other numbers.
    Info,
}

impl Better {
    /// A short description for table headers.
    pub fn describe(self) -> &'static str {
        match self {
            Better::Lower => "lower",
            Better::Higher => "higher",
            Better::Zero => "near 0",
            Better::One => "near 1",
            Better::Info => "-",
        }
    }

    /// Distance of `value` from the ideal, for ranking renderers: smaller is
    /// better. `None` for metrics that are not scores.
    pub fn badness(self, value: f64) -> Option<f64> {
        match self {
            Better::Lower => Some(value),
            Better::Higher => Some(-value),
            Better::Zero => Some(value.abs()),
            Better::One => Some(if value > 0.0 {
                value.ln().abs()
            } else {
                f64::INFINITY
            }),
            Better::Info => None,
        }
    }
}

/// Description of one scalar metric.
#[derive(Serialize, Clone, Copy, Debug, PartialEq)]
pub struct MetricInfo {
    /// Path of the value in the flattened report (see [`scalars`]).
    pub key: &'static str,
    /// Name for tables.
    pub label: &'static str,
    /// Unit.
    pub unit: &'static str,
    /// Which direction is better.
    pub better: Better,
}

/// A group of metrics that belong in one table.
#[derive(Serialize, Clone, Copy, Debug, PartialEq)]
pub struct MetricGroup {
    /// Heading of the group.
    pub title: &'static str,
    /// What the group can and cannot tell.
    pub about: &'static str,
    /// The metrics, in table order.
    pub metrics: &'static [MetricInfo],
}

const fn info(
    key: &'static str,
    label: &'static str,
    unit: &'static str,
    better: Better,
) -> MetricInfo {
    MetricInfo {
        key,
        label,
        unit,
        better,
    }
}

/// The scalar metrics of a [`MetricsReport`], grouped as in DESIGN.md.
pub const GROUPS: &[MetricGroup] = &[
    MetricGroup {
        title: "Waveform",
        about: "Sample-by-sample differences. Listed for completeness: between a model and a recording the phases are unrelated, so these stay near the values of an unrelated signal of equal level (error-to-signal +3 dB, SI-SDR far below 0 dB) however alike the sounds are.",
        metrics: &[
            info("waveform.mse", "Mean squared error", "FS²", Better::Lower),
            info("waveform.mae", "Mean absolute error", "FS", Better::Lower),
            info("waveform.si_sdr_db", "SI-SDR", "dB", Better::Higher),
            info(
                "waveform.error_to_signal_db",
                "Error-to-signal ratio",
                "dB",
                Better::Lower,
            ),
        ],
    },
    MetricGroup {
        title: "Spectrum",
        about: "Distances between short-time magnitude spectra: overall timbre and its change over time, regardless of phase.",
        metrics: &[
            info(
                "spectrum.log_spectral_distance_db",
                "Log-spectral distance",
                "dB",
                Better::Lower,
            ),
            info(
                "spectrum.spectral_convergence",
                "Spectral convergence",
                "ratio",
                Better::Lower,
            ),
            info(
                "spectrum.multi_resolution_stft",
                "Multi-resolution STFT distance",
                "-",
                Better::Lower,
            ),
            info(
                "spectrum.log_mel_distance_db",
                "Log-mel distance",
                "dB",
                Better::Lower,
            ),
            info(
                "spectrum.mel_cepstral_distortion_db",
                "Mel-cepstral distortion",
                "dB",
                Better::Lower,
            ),
        ],
    },
    MetricGroup {
        title: "Bands",
        about: "Third-octave bands: long-term level differences and the error of each band's level over time. The per-band tables below show where the differences are.",
        metrics: &[
            info(
                "bands.level_error_db",
                "Mean absolute band level difference",
                "dB",
                Better::Lower,
            ),
            info(
                "bands.shape_error_db",
                "Spectral shape error (spread of band differences)",
                "dB",
                Better::Lower,
            ),
            info(
                "bands.tilt_db_per_octave",
                "Spectral tilt (positive: render brighter)",
                "dB/oct",
                Better::Zero,
            ),
            info(
                "bands.envelope_error_db",
                "Band envelope error over time",
                "dB",
                Better::Lower,
            ),
        ],
    },
    MetricGroup {
        title: "Dynamics",
        about: "Whether loudness follows the playing.",
        metrics: &[
            info(
                "dynamics.rms_envelope_correlation",
                "RMS envelope correlation",
                "-",
                Better::Higher,
            ),
            info(
                "dynamics.rms_envelope_error_db",
                "RMS envelope error",
                "dB",
                Better::Lower,
            ),
            info(
                "dynamics.onset_strength_correlation",
                "Onset-strength correlation",
                "-",
                Better::Higher,
            ),
        ],
    },
    MetricGroup {
        title: "Pitch content",
        about: "A sanity check that the right notes sound at the right times.",
        metrics: &[
            info(
                "pitch.chroma_similarity",
                "Chroma similarity",
                "-",
                Better::Higher,
            ),
            info(
                "pitch.semitone_similarity",
                "Semitone-band similarity",
                "-",
                Better::Higher,
            ),
        ],
    },
    MetricGroup {
        title: "Notes",
        about: "Measured per note at the partial frequencies the MIDI predicts, using only partials that no other sounding note shares and that stand clear of the noise; all registers together. These map onto physical parameters: tuning and stretch, string stiffness, hammer felt, losses. The per-register tables follow.",
        metrics: &[
            info(
                "notes.overall.notes",
                "Notes in the excerpt",
                "count",
                Better::Info,
            ),
            info(
                "notes.overall.partials",
                "Partials of those notes in the analysed range",
                "count",
                Better::Info,
            ),
            info(
                "notes.overall.clean_partials",
                "Partials free of interference according to the MIDI",
                "count",
                Better::Info,
            ),
            info(
                "notes.overall.reference_usable_notes",
                "Notes usable in the recording",
                "count",
                Better::Info,
            ),
            info(
                "notes.overall.paired_notes",
                "Notes usable in both",
                "count",
                Better::Higher,
            ),
            info(
                "notes.overall.reference_usable_partials",
                "Partials usable in the recording",
                "count",
                Better::Info,
            ),
            info(
                "notes.overall.paired_partials",
                "Partials usable in both",
                "count",
                Better::Higher,
            ),
            info(
                "notes.overall.partial_recall",
                "Partial recall (recording's partials present in the render)",
                "fraction",
                Better::Higher,
            ),
            info(
                "notes.overall.partial_precision",
                "Partial precision (render's partials present in the recording)",
                "fraction",
                Better::Higher,
            ),
            info(
                "notes.overall.tuning_error_cents",
                "Tuning error of the first partial",
                "cents",
                Better::Zero,
            ),
            info(
                "notes.overall.tuning_abs_error_cents",
                "Absolute tuning error",
                "cents",
                Better::Lower,
            ),
            info(
                "notes.overall.inharmonicity_ratio",
                "Inharmonicity B, render / recording",
                "ratio",
                Better::One,
            ),
            info(
                "notes.overall.partial_profile_error_db",
                "Partial level profile error",
                "dB",
                Better::Lower,
            ),
            info(
                "notes.overall.partial_tilt_db_per_octave",
                "Partial tilt (positive: upper partials too strong)",
                "dB/oct",
                Better::Zero,
            ),
            info(
                "notes.overall.decay_ratio",
                "Partial decay rate, render / recording",
                "ratio",
                Better::One,
            ),
            info(
                "notes.overall.decay_error_db_per_s",
                "Partial decay rate error",
                "dB/s",
                Better::Zero,
            ),
            info(
                "notes.overall.attack_error_ms",
                "Attack time error",
                "ms",
                Better::Zero,
            ),
            info(
                "notes.overall.centroid_ratio",
                "Spectral centroid after onset, render / recording",
                "ratio",
                Better::One,
            ),
            info(
                "notes.overall.level_slope_error_db",
                "Level gain over the velocity range, error",
                "dB",
                Better::Zero,
            ),
            info(
                "notes.overall.brightness_slope_error_db_per_octave",
                "Change of spectral slope over the velocity range, error",
                "dB/oct",
                Better::Zero,
            ),
        ],
    },
    MetricGroup {
        title: "Release",
        about: "The sound in the silences of the MIDI, where every damper is down: mostly the reverberation of the room.",
        metrics: &[
            info("release.gaps", "Silences analysed", "count", Better::Info),
            info(
                "release.reference_decay_db_per_s",
                "Decay rate in the recording",
                "dB/s",
                Better::Info,
            ),
            info(
                "release.candidate_decay_db_per_s",
                "Decay rate in the render",
                "dB/s",
                Better::Info,
            ),
            info(
                "release.decay_ratio",
                "Decay rate, render / recording",
                "ratio",
                Better::One,
            ),
            info(
                "release.reference_drop_db",
                "Level drop after 200 ms in the recording",
                "dB",
                Better::Info,
            ),
            info(
                "release.drop_error_db",
                "Level drop error",
                "dB",
                Better::Zero,
            ),
        ],
    },
    MetricGroup {
        title: "Stereo",
        about: "Correlation and width of the stereo image, which the mono metrics above do not see.",
        metrics: &[
            info(
                "stereo.reference_correlation",
                "Inter-channel correlation of the recording",
                "-",
                Better::Info,
            ),
            info(
                "stereo.candidate_correlation",
                "Inter-channel correlation of the render",
                "-",
                Better::Info,
            ),
            info(
                "stereo.correlation_error",
                "Inter-channel correlation error",
                "-",
                Better::Zero,
            ),
            info(
                "stereo.reference_width_db",
                "Side-to-mid ratio of the recording",
                "dB",
                Better::Info,
            ),
            info(
                "stereo.width_error_db",
                "Side-to-mid ratio error",
                "dB",
                Better::Zero,
            ),
        ],
    },
];

/// A note-level metric that is tabulated per register.
#[derive(Serialize, Clone, Copy, Debug, PartialEq)]
pub struct RegisterMetric {
    /// Heading of the table.
    pub title: &'static str,
    /// Field of [`super::RegisterStats`] with the recording's own value, if any.
    pub reference_field: Option<&'static str>,
    /// Field of [`super::RegisterStats`] that compares render and recording.
    pub field: &'static str,
    /// Unit of the comparison.
    pub unit: &'static str,
    /// Which direction is better for the comparison.
    pub better: Better,
}

const fn register(
    title: &'static str,
    reference_field: Option<&'static str>,
    field: &'static str,
    unit: &'static str,
    better: Better,
) -> RegisterMetric {
    RegisterMetric {
        title,
        reference_field,
        field,
        unit,
        better,
    }
}

/// The per-register tables of the note-level metrics.
pub const REGISTER_METRICS: &[RegisterMetric] = &[
    register(
        "Partial recall",
        Some("reference_usable_partials"),
        "partial_recall",
        "fraction",
        Better::Higher,
    ),
    register(
        "Tuning error of the first partial",
        Some("reference_tuning_cents"),
        "tuning_error_cents",
        "cents",
        Better::Zero,
    ),
    register(
        "Inharmonicity B, render / recording",
        Some("reference_inharmonicity"),
        "inharmonicity_ratio",
        "ratio",
        Better::One,
    ),
    register(
        "Partial level profile error",
        None,
        "partial_profile_error_db",
        "dB",
        Better::Lower,
    ),
    register(
        "Partial tilt (positive: upper partials too strong)",
        None,
        "partial_tilt_db_per_octave",
        "dB/oct",
        Better::Zero,
    ),
    register(
        "Partial decay rate, render / recording",
        Some("reference_decay_db_per_s"),
        "decay_ratio",
        "ratio",
        Better::One,
    ),
    register(
        "Attack time error",
        Some("reference_attack_ms"),
        "attack_error_ms",
        "ms",
        Better::Zero,
    ),
    register(
        "Spectral centroid after onset, render / recording",
        Some("reference_centroid"),
        "centroid_ratio",
        "ratio",
        Better::One,
    ),
    register(
        "Level against velocity: gain of the partials over the velocity range, error",
        Some("reference_level_slope_db"),
        "level_slope_error_db",
        "dB",
        Better::Zero,
    ),
    register(
        "Brightness against velocity: change of the spectral slope over the velocity range, error",
        Some("reference_brightness_slope_db_per_octave"),
        "brightness_slope_error_db_per_octave",
        "dB/oct",
        Better::Zero,
    ),
];

/// Every number in a report as `(path, value)` pairs.
///
/// Paths join field names with dots, such as
/// `spectrum.log_spectral_distance_db`. Entries of lists are named by their
/// `label` field when they have one (`bands.bands.1000.level_diff_db`,
/// `notes.registers.C4-B4.tuning_error_cents`), by their index otherwise.
/// Values that are absent are left out.
pub fn scalars(report: &MetricsReport) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    if let Ok(value) = serde_json::to_value(report) {
        flatten(&value, String::new(), &mut out);
    }
    out
}

/// Flatten the numbers of a JSON value into `(path, value)` pairs.
pub fn flatten(value: &serde_json::Value, prefix: String, out: &mut Vec<(String, f64)>) {
    use serde_json::Value;
    let join = |part: &str| {
        if prefix.is_empty() {
            part.to_string()
        } else {
            format!("{prefix}.{part}")
        }
    };
    match value {
        Value::Number(number) => {
            if let Some(v) = number.as_f64().filter(|v| v.is_finite()) {
                out.push((prefix, v));
            }
        }
        Value::Object(map) => {
            for (key, child) in map {
                flatten(child, join(key), out);
            }
        }
        Value::Array(items) => {
            for (index, child) in items.iter().enumerate() {
                let name = child
                    .get("label")
                    .and_then(Value::as_str)
                    .map_or_else(|| index.to_string(), str::to_string);
                flatten(child, join(&name), out);
            }
        }
        _ => {}
    }
}
