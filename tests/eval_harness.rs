//! The evaluation harness end to end, on datasets generated into temporary
//! directories: MIDI written with `MidiPerformance::to_smf_bytes`,
//! "recordings" made with a piano-like additive synthesizer.

use std::path::{Path, PathBuf};
use std::process::Command;

use sound_tracing::harness::{
    AdditiveConfig, AdditiveRenderer, EvalConfig, EvalReport, Layout, Named, Order, Renderer,
    SilenceRenderer, baseline_renderers, evaluate, run,
};
use sound_tracing::midi::{Note, PedalEvent};
use sound_tracing::{Error, MidiPerformance, Pedal, Sound, WavFormat};

/// The recordings lag their MIDI by this much, as real ones do by the
/// travel time of the sound.
const RECORDING_DELAY_S: f64 = 0.012;

fn note(key: u8, velocity: u8, start: f64, end: f64) -> Note {
    Note {
        key,
        velocity,
        start,
        end,
    }
}

/// About nine seconds of music, different for every `variant`: a line of
/// separate notes, a long bass note under a few more, a pedalled pair and a
/// final note that rings out.
fn piece(variant: u8) -> MidiPerformance {
    let line = [60u8, 63, 65, 68, 70, 73, 75, 78];
    let mut notes = Vec::new();
    for (i, &key) in line.iter().enumerate() {
        let start = 0.4 + 0.45 * i as f64;
        // Wrapping on purpose: any spread of velocities will do.
        let velocity = 45
            + (i as u8)
                .wrapping_mul(37)
                .wrapping_add(variant.wrapping_mul(11))
                % 70;
        notes.push(note(key + variant, velocity, start, start + 0.3));
    }
    // A bass note held from 2.0 s to 6.5 s: it is sounding when an excerpt
    // starts at 3 s.
    notes.push(note(41 + variant, 90, 2.0, 6.5));
    notes.push(note(66 + variant, 70, 4.2, 4.9));
    notes.push(note(71 + variant, 85, 5.0, 5.6));
    notes.push(note(58 + variant, 80, 6.9, 7.2));
    notes.push(note(64 + variant, 75, 7.6, 8.8));
    notes.sort_by(|a, b| a.start.total_cmp(&b.start));
    MidiPerformance {
        notes,
        pedals: vec![
            PedalEvent {
                pedal: Pedal::Sustain,
                time: 7.0,
                value: 127,
            },
            PedalEvent {
                pedal: Pedal::Sustain,
                time: 8.2,
                value: 0,
            },
        ],
    }
}

/// The instrument the recordings are made with: stretched, slightly sharp,
/// brighter when loud.
fn recorded_instrument(rolloff: f64) -> AdditiveConfig {
    AdditiveConfig {
        sample_rate: 44_100,
        partials: 20,
        inharmonicity_scale: 1.0,
        tuning_cents: 4.0,
        rolloff_db_per_octave: rolloff,
        brightness_db_per_octave: 5.0,
        decay_db_per_s: 10.0,
        ..Default::default()
    }
}

/// A 44.1 kHz stereo "recording" of a performance: late by
/// `RECORDING_DELAY_S`, the two channels a little different, with noise.
fn recording(midi: &MidiPerformance) -> Sound {
    let mut delayed = midi.clone();
    for n in &mut delayed.notes {
        n.start += RECORDING_DELAY_S;
        n.end += RECORDING_DELAY_S;
    }
    for e in &mut delayed.pedals {
        e.time += RECORDING_DELAY_S;
    }
    let render = |rolloff: f64| {
        AdditiveRenderer::new(recorded_instrument(rolloff))
            .render(&delayed)
            .unwrap()
    };
    let (left, right) = (render(7.0), render(9.0));
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut noise = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 6e-4
    };
    let channel = |sound: &Sound, noise: &mut dyn FnMut() -> f32| -> Vec<f32> {
        sound.channels[0].iter().map(|&x| x + noise()).collect()
    };
    let l = channel(&left, &mut noise);
    let r = channel(&right, &mut noise);
    Sound::new(44_100, vec![l, r]).unwrap()
}

fn write_pair(midi_path: &Path, midi: &MidiPerformance, with_audio: bool) {
    std::fs::create_dir_all(midi_path.parent().unwrap()).unwrap();
    std::fs::write(midi_path, midi.to_smf_bytes().unwrap()).unwrap();
    if with_audio {
        recording(midi)
            .to_wav_with(midi_path.with_extension("wav"), WavFormat::Pcm16)
            .unwrap();
    }
}

/// A dataset in the MAESTRO layout: four performances, one without audio.
fn maestro_dataset() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let rows = [
        (
            "Johann Sebastian Bach",
            "Prelude in C",
            "train",
            2004,
            "2004/first",
            0u8,
            true,
        ),
        (
            "Frédéric Chopin",
            "Nocturne, Op. 9 No. 2",
            "validation",
            2011,
            "2011/second",
            1,
            true,
        ),
        (
            "Claude Debussy",
            "Clair de lune",
            "test",
            2011,
            "2011/third",
            2,
            false,
        ),
        (
            "Frédéric Chopin",
            "Etude Op. 25, No. 1",
            "train",
            2018,
            "2018/fourth",
            3,
            true,
        ),
    ];
    let mut csv = String::from(
        "canonical_composer,canonical_title,split,year,midi_filename,audio_filename,duration\n",
    );
    for (composer, title, split, year, stem, variant, audio) in rows {
        let midi = piece(variant);
        csv.push_str(&format!(
            "{composer},\"{title}\",{split},{year},{stem}.midi,{stem}.wav,{}\n",
            midi.duration() + 0.5 + variant as f64 * 0.01
        ));
        write_pair(&dir.path().join(format!("{stem}.midi")), &midi, audio);
    }
    std::fs::write(dir.path().join("maestro-v3.0.0.csv"), csv).unwrap();
    dir
}

/// A dataset in the generic layout: same-named files in a directory tree.
fn pairs_dataset() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    write_pair(&dir.path().join("alpha.mid"), &piece(0), true);
    write_pair(&dir.path().join("more/beta.midi"), &piece(2), true);
    write_pair(&dir.path().join("more/gamma.mid"), &piece(4), false);
    dir
}

fn settings(root: &Path, output: &Path) -> EvalConfig {
    let mut config = EvalConfig::default();
    config.dataset.root = root.to_path_buf();
    config.dataset.max_items = 0;
    config.dataset.order = Order::Name;
    config.excerpt.duration_s = 6.0;
    config.output.dir = output.to_path_buf();
    config
}

fn as_refs(renderers: &[Box<dyn Renderer>]) -> Vec<&dyn Renderer> {
    renderers.iter().map(|r| r.as_ref()).collect()
}

/// Every table of a Markdown document has the same number of cells in each
/// of its rows.
fn assert_tables_are_well_formed(markdown: &str) {
    let mut expected: Option<usize> = None;
    let mut tables = 0;
    for line in markdown.lines() {
        if line.starts_with('|') {
            let cells = line.matches('|').count();
            match expected {
                None => {
                    expected = Some(cells);
                    tables += 1;
                }
                Some(n) => assert_eq!(cells, n, "ragged table row: {line}"),
            }
            assert!(line.ends_with('|'), "unterminated table row: {line}");
        } else {
            expected = None;
        }
    }
    assert!(tables >= 15, "only {tables} tables");
}

#[test]
fn maestro_layout_end_to_end() {
    let dataset = maestro_dataset();
    let output = tempfile::tempdir().unwrap();
    let mut config = settings(dataset.path(), output.path());
    config.output.save_audio = true;
    let baselines = baseline_renderers(&config.baselines);
    let (report, json_path, markdown_path) = run(&config, &as_refs(&baselines)).unwrap();

    // Discovery: the pair without audio is skipped and counted.
    assert_eq!(report.dataset.layout, Layout::Maestro);
    assert_eq!(report.dataset.listed, 4);
    assert_eq!(report.dataset.matched, 4);
    assert_eq!(report.dataset.missing_audio, 1);
    assert_eq!(report.dataset.selected, 3);
    let ids: Vec<&str> = report.items.iter().map(|i| i.id.as_str()).collect();
    assert_eq!(
        ids,
        ["2004/first.midi", "2011/second.midi", "2018/fourth.midi"]
    );
    assert_eq!(report.items[1].composer.as_deref(), Some("Frédéric Chopin"));
    assert_eq!(report.items[1].split.as_deref(), Some("validation"));

    // Per pair and renderer: metrics, offset and gain.
    for item in &report.items {
        assert!(item.error.is_none(), "{:?}", item.error);
        assert!((item.excerpt_duration_s - 6.0).abs() < 1e-9);
        // The notes of the piece that start in the first six seconds.
        assert_eq!(item.notes, 11);
        assert_eq!(item.results.len(), 2);
        let (silence, additive) = (&item.results[0], &item.results[1]);
        assert_eq!(
            (silence.renderer.as_str(), additive.renderer.as_str()),
            ("silence", "additive")
        );
        for result in &item.results {
            assert!(result.error.is_none(), "{:?}", result.error);
            let metrics = result.metrics.as_ref().unwrap();
            // A 44.1 kHz stereo recording against a 48 kHz mono render.
            assert_eq!(metrics.sample_rate, 44_100);
            assert!((metrics.duration_s - 6.0).abs() < 1e-9);
            assert!(
                metrics
                    .stereo
                    .as_ref()
                    .unwrap()
                    .reference_correlation
                    .is_some()
            );
            assert!(
                metrics
                    .stereo
                    .as_ref()
                    .unwrap()
                    .candidate_correlation
                    .is_none()
            );
            // Silence lasts as long as the cropped MIDI; the additive render adds a tail.
            assert!(result.render_time_s >= 0.0 && result.rendered_s >= 6.0 - 1e-9);
        }
        // The render is early by the recording's delay.
        assert!(
            (additive.offset_ms + 1000.0 * RECORDING_DELAY_S).abs() < 1.0,
            "offset {} ms",
            additive.offset_ms
        );
        assert!(additive.alignment_correlation > 0.4);
        assert!(additive.gain_db.abs() < 12.0 && additive.gain_db != 0.0);
        assert_eq!((silence.offset_ms, silence.gain_db), (0.0, 0.0));

        let (s, a) = (
            silence.metrics.as_ref().unwrap(),
            additive.metrics.as_ref().unwrap(),
        );
        assert!(a.spectrum.log_spectral_distance_db < s.spectrum.log_spectral_distance_db);
        assert!(a.spectrum.multi_resolution_stft < s.spectrum.multi_resolution_stft);
        assert!(a.pitch.chroma_similarity > 0.9 && s.pitch.chroma_similarity == 0.0);
        let (s_notes, a_notes) = (s.notes.as_ref().unwrap(), a.notes.as_ref().unwrap());
        assert_eq!(a_notes.overall.notes, 11);
        assert!(a_notes.overall.reference_usable_notes >= 8);
        assert!(a_notes.overall.partial_recall.unwrap() > 0.5);
        assert_eq!(s_notes.overall.partial_recall, Some(0.0));
        // The recorded instrument is 4 cents sharp and stretched; the
        // baseline is neither.
        let tuning = a_notes.overall.tuning_error_cents.unwrap();
        assert!((tuning + 4.0).abs() < 1.5, "tuning error {tuning}");
        let reference_tuning = a_notes.overall.reference_tuning_cents.unwrap();
        assert!((reference_tuning - 4.0).abs() < 1.5, "{reference_tuning}");
        // The MIDI offset of the recording is found too.
        assert!((a_notes.reference_midi_offset_ms - 12.0).abs() < 6.0);
    }

    // Aggregates across pairs.
    assert_eq!(report.renderers.len(), 2);
    for renderer in &report.renderers {
        assert_eq!((renderer.items, renderer.failures), (3, 0));
        assert!(renderer.real_time_factor.unwrap() > 0.0);
        assert!(renderer.rendered_s >= 18.0 - 1e-6);
        let stats = renderer.aggregates["spectrum.log_spectral_distance_db"];
        assert_eq!(stats.count, 3);
        assert!(stats.min <= stats.median && stats.median <= stats.max);
        assert!(stats.min <= stats.mean && stats.mean <= stats.max);
        for key in [
            "waveform.mse",
            "waveform.mae",
            "bands.bands.1000.level_diff_db",
            "bands.bands.31.5.envelope_error_db",
            "dynamics.rms_envelope_correlation",
            "notes.overall.partial_recall",
            "notes.registers.C4-B4.paired_notes",
            "alignment.offset_ms",
            "alignment.gain_db",
            "timing.real_time_factor",
        ] {
            assert!(
                renderer.aggregates.contains_key(key),
                "{}: no {key}",
                renderer.name
            );
        }
    }
    let additive = &report.renderers[1];
    assert!(
        additive
            .aggregates
            .contains_key("notes.registers.C4-B4.tuning_error_cents")
    );
    let offsets = additive.aggregates["alignment.offset_ms"];
    assert!((offsets.mean + 12.0).abs() < 1.0 && (offsets.median + 12.0).abs() < 1.0);

    // JSON: written, parseable generically and back into the report type.
    assert_eq!(json_path, output.path().join("report.json"));
    let json = std::fs::read_to_string(&json_path).unwrap();
    let value: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(value["dataset"]["missing_audio"], 1);
    assert_eq!(value["items"].as_array().unwrap().len(), 3);
    assert_eq!(value["items"][0]["results"][1]["renderer"], "additive");
    assert!(value["items"][0]["results"][1]["metrics"]["waveform"]["mse"].is_number());
    assert!(
        value["renderers"][1]["aggregates"]["spectrum.log_mel_distance_db"]["median"].is_number()
    );
    let back = EvalReport::from_json(&json).unwrap();
    assert_eq!(back.config, report.config);
    assert_eq!(back.dataset, report.dataset);
    assert_eq!(back.items.len(), 3);
    assert_eq!(
        back.renderers[1].aggregates.len(),
        additive.aggregates.len()
    );

    // Markdown: one table per metric group comparing the renderers.
    let markdown = std::fs::read_to_string(&markdown_path).unwrap();
    assert_eq!(markdown, report.to_markdown());
    for heading in [
        "# Evaluation report",
        "## Renderers",
        "## Waveform",
        "## Spectrum",
        "## Bands",
        "### Level difference per third-octave band",
        "## Dynamics",
        "## Pitch content",
        "## Notes",
        "### Tuning error of the first partial",
        "### Inharmonicity B",
        "### Partial decay rate",
        "## Release",
        "## Stereo",
        "## Pairs",
    ] {
        assert!(
            markdown.contains(heading),
            "no \"{heading}\" in the summary"
        );
    }
    assert!(markdown.contains("| Metric | Unit | Better | silence | additive |"));
    assert!(markdown.contains("| Log-spectral distance | dB | lower |"));
    assert!(markdown.contains("| Mean squared error | FS² | lower |"));
    assert!(markdown.contains("1 skipped for missing audio"));
    assert!(markdown.contains("Frédéric Chopin: Nocturne, Op. 9 No. 2"));
    assert!(!markdown.contains("## Errors"));
    assert_tables_are_well_formed(&markdown);

    // The excerpts were saved for listening, aligned and at one rate.
    let audio = output.path().join("audio/2011_second.midi");
    let reference = Sound::from_wav(audio.join("reference.wav")).unwrap();
    let rendered = Sound::from_wav(audio.join("additive.wav")).unwrap();
    assert!(audio.join("silence.wav").is_file());
    assert_eq!(
        (reference.sample_rate, reference.num_channels()),
        (44_100, 2)
    );
    assert_eq!((rendered.sample_rate, rendered.num_channels()), (44_100, 1));
    assert_eq!(reference.frames(), rendered.frames());
    assert_eq!(reference.frames(), 6 * 44_100);
    let level = |s: &Sound| {
        let mono = s.to_mono();
        (mono.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / mono.len() as f64).sqrt()
    };
    assert!((level(&reference) / level(&rendered) - 1.0).abs() < 1e-3);
}

/// Fails on every render.
struct Broken;

impl Renderer for Broken {
    fn name(&self) -> &str {
        "broken"
    }
    fn render(&self, _: &MidiPerformance) -> sound_tracing::Result<Sound> {
        Err(Error::Simulation("the solver went unstable".into()))
    }
}

/// Renders correctly but returns only the first part, in stereo at an odd
/// sample rate.
struct Truncated(AdditiveRenderer);

impl Renderer for Truncated {
    fn name(&self) -> &str {
        "truncated"
    }
    fn render(&self, midi: &MidiPerformance) -> sound_tracing::Result<Sound> {
        let full = self.0.render(midi)?.slice(0.0, 3.5);
        let channel = full.resampled(32_000).channels.remove(0);
        Sound::new(32_000, vec![channel.clone(), channel])
    }
}

#[test]
fn pairs_layout_with_an_excerpt_from_the_middle() {
    let dataset = pairs_dataset();
    let output = tempfile::tempdir().unwrap();
    let mut config = settings(dataset.path(), output.path());
    config.excerpt.start_s = 3.0;
    config.excerpt.duration_s = 4.0;
    config.excerpt.pre_roll_s = 2.0;
    config.analysis.jobs = 1;

    let additive = AdditiveRenderer::default();
    let silence = SilenceRenderer::default();
    let truncated = Truncated(AdditiveRenderer::default());
    let renamed = Named::new(
        "additive-8",
        AdditiveRenderer::new(AdditiveConfig {
            partials: 8,
            ..Default::default()
        }),
    );
    let renderers: [&dyn Renderer; 5] = [&silence, &additive, &renamed, &truncated, &Broken];
    let report = evaluate(&config, &renderers).unwrap();

    assert_eq!(report.dataset.layout, Layout::Pairs);
    assert_eq!(report.dataset.listed, 3);
    assert_eq!(report.dataset.missing_audio, 1);
    let ids: Vec<&str> = report.items.iter().map(|i| i.id.as_str()).collect();
    assert_eq!(ids, ["alpha.mid", "more/beta.midi"]);
    // Nothing was written: `evaluate` leaves that to the caller.
    assert!(!output.path().join("report.json").exists());

    for item in &report.items {
        assert_eq!(item.excerpt_start_s, 3.0);
        assert!((item.excerpt_duration_s - 4.0).abs() < 1e-9);
        // Notes of the piece that start between 3 s and 7 s.
        assert_eq!(item.notes, 5);
        let by_name = |name: &str| item.results.iter().find(|r| r.renderer == name).unwrap();

        // The render covers the pre-roll, the excerpt and the tail.
        let full = by_name("additive");
        assert!(
            full.rendered_s > 6.0 && full.rendered_s < 7.0,
            "{}",
            full.rendered_s
        );
        assert!(
            (full.offset_ms + 12.0).abs() < 1.0,
            "offset {} ms",
            full.offset_ms
        );
        let metrics = full.metrics.as_ref().unwrap();
        assert!((metrics.duration_s - 4.0).abs() < 1e-9);
        assert!(metrics.pitch.chroma_similarity > 0.9);
        assert_eq!(metrics.notes.as_ref().unwrap().overall.notes, 5);

        // A render that stops early is scored against the whole excerpt:
        // it has the first 1.5 s of it and then nothing.
        let short = by_name("truncated");
        assert!(short.error.is_none(), "{:?}", short.error);
        assert!((short.rendered_s - 3.5).abs() < 0.01);
        let short_metrics = short.metrics.as_ref().unwrap();
        assert!((short_metrics.duration_s - 4.0).abs() < 1e-9);
        assert!(
            short_metrics.dynamics.rms_envelope_error_db
                > metrics.dynamics.rms_envelope_error_db + 10.0
        );
        assert!(
            short_metrics
                .stereo
                .as_ref()
                .unwrap()
                .candidate_correlation
                .unwrap()
                > 0.999
        );

        // A failing renderer is recorded and does not stop the others.
        let broken = by_name("broken");
        assert!(broken.metrics.is_none());
        assert!(broken.error.as_ref().unwrap().contains("unstable"));
        assert!(by_name("additive-8").metrics.is_some());
    }
    let summary = |name: &str| report.renderers.iter().find(|r| r.name == name).unwrap();
    assert_eq!(
        (summary("broken").items, summary("broken").failures),
        (0, 2)
    );
    assert!(summary("broken").aggregates.is_empty());
    assert_eq!(
        (summary("truncated").items, summary("truncated").failures),
        (2, 0)
    );
    let markdown = report.to_markdown();
    assert!(markdown.contains("## Errors"));
    assert!(markdown.contains("`alpha.mid`, broken: simulation error: the solver went unstable"));
    assert!(markdown.contains("| failed |"));
    assert_tables_are_well_formed(&markdown);

    // Without the pre-roll the bass note that started at 2 s is missing
    // from the render, and the low bands show it.
    config.excerpt.pre_roll_s = 0.0;
    let without = evaluate(&config, &[&additive]).unwrap();
    for (with, without) in report.items.iter().zip(&without.items) {
        let with = with.results[1].metrics.as_ref().unwrap();
        let without_result = &without.results[0];
        assert!(without_result.rendered_s < 5.0);
        let without = without_result.metrics.as_ref().unwrap();
        assert!(
            with.spectrum.spectral_convergence + 0.05 < without.spectrum.spectral_convergence,
            "{} against {}",
            with.spectrum.spectral_convergence,
            without.spectrum.spectral_convergence
        );
        assert!(with.pitch.semitone_similarity > without.pitch.semitone_similarity);
    }
}

#[test]
fn filters_limits_and_failures() {
    let dataset = maestro_dataset();
    let output = tempfile::tempdir().unwrap();
    let base = settings(dataset.path(), output.path());
    let additive = AdditiveRenderer::default();
    let renderers: [&dyn Renderer; 1] = [&additive];

    // Split and substring filters, then the limit.
    let mut config = base.clone();
    config.dataset.splits = vec!["train".into()];
    config.excerpt.duration_s = 2.0;
    let report = evaluate(&config, &renderers).unwrap();
    assert_eq!(report.dataset.matched, 2);
    assert_eq!(report.items.len(), 2);
    config.dataset.splits.clear();
    config.dataset.contains = vec!["chopin".into()];
    config.dataset.order = Order::ShortestFirst;
    config.dataset.max_items = 1;
    let report = evaluate(&config, &renderers).unwrap();
    assert_eq!(report.dataset.matched, 2);
    assert_eq!(report.dataset.selected, 1);
    assert_eq!(report.items[0].id, "2011/second.midi");

    // The test split holds only the pair without audio.
    config = base.clone();
    config.dataset.splits = vec!["test".into()];
    let message = evaluate(&config, &renderers).unwrap_err().to_string();
    assert!(message.contains("1 without audio"), "{message}");

    // Problems with the set-up are errors before anything is rendered.
    assert!(matches!(evaluate(&base, &[]), Err(Error::Config(_))));
    assert!(matches!(
        evaluate(&base, &[&additive, &AdditiveRenderer::default()]),
        Err(Error::Config(_))
    ));
    config = base.clone();
    config.analysis.sample_rate = 0;
    assert!(matches!(
        evaluate(&config, &renderers),
        Err(Error::Config(_))
    ));
    config = base.clone();
    config.dataset.root = dataset.path().join("missing");
    assert!(matches!(
        evaluate(&config, &renderers),
        Err(Error::Dataset(_))
    ));

    // Problems with one pair are recorded with the pair.
    config = base.clone();
    config.excerpt.start_s = 60.0;
    let report = evaluate(&config, &renderers).unwrap();
    assert_eq!(report.items.len(), 3);
    for item in &report.items {
        assert!(
            item.error
                .as_ref()
                .unwrap()
                .contains("end of the recording")
        );
        assert!(item.results.is_empty());
    }
    assert_eq!(report.renderers[0].items, 0);
    std::fs::write(dataset.path().join("2004/first.midi"), b"not a midi file").unwrap();
    let report = evaluate(&base, &renderers).unwrap();
    assert!(report.items[0].error.as_ref().unwrap().contains("MIDI"));
    assert!(report.items[1].error.is_none());
    assert_eq!(report.renderers[0].items, 2);
    assert!(report.to_markdown().contains("## Errors"));

    // The whole recording when no duration is set: it runs past the MIDI.
    config = base.clone();
    config.excerpt.duration_s = 0.0;
    config.dataset.contains = vec!["second".into()];
    let report = evaluate(&config, &renderers).unwrap();
    let expected = piece(1).duration() + 0.5 + RECORDING_DELAY_S;
    assert!((report.items[0].excerpt_duration_s - expected).abs() < 0.01);
    assert_eq!(report.items[0].notes, 13);
}

fn st_eval() -> Command {
    Command::new(env!("CARGO_BIN_EXE_st-eval"))
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn command_line_smoke_test() {
    let dataset = maestro_dataset();
    let work = tempfile::tempdir().unwrap();
    let output: PathBuf = work.path().join("out");
    let config_path = work.path().join("eval.toml");
    std::fs::write(
        &config_path,
        "[dataset]\norder = \"name\"\n\n[excerpt]\nduration_s = 5.0\n\n[baselines.additive_settings]\npartials = 10\n",
    )
    .unwrap();

    let run = st_eval()
        .arg("--config")
        .arg(&config_path)
        .arg("--no-synth")
        .arg("--dataset-root")
        .arg(dataset.path())
        .arg("--output-dir")
        .arg(&output)
        .args([
            "--max-items",
            "2",
            "--duration",
            "4",
            "--save-audio",
            "--jobs",
            "2",
        ])
        .output()
        .unwrap();
    let (stdout, stderr) = (text(&run.stdout), text(&run.stderr));
    assert!(run.status.success(), "st-eval failed:\n{stdout}\n{stderr}");
    assert!(
        stdout.contains("silence") && stdout.contains("additive"),
        "{stdout}"
    );
    assert!(stderr.contains("1 skipped for missing audio"), "{stderr}");
    assert!(stderr.contains("report.md"), "{stderr}");

    let report =
        EvalReport::from_json(&std::fs::read_to_string(output.join("report.json")).unwrap())
            .unwrap();
    assert_eq!(report.items.len(), 2);
    assert_eq!(report.config.excerpt.duration_s, 4.0);
    assert_eq!(report.config.dataset.max_items, 2);
    assert_eq!(report.config.baselines.additive_settings.partials, 10);
    assert!(report.config.output.save_audio);
    assert_eq!(report.renderers.len(), 2);
    assert!(
        report
            .renderers
            .iter()
            .all(|r| r.items == 2 && r.failures == 0)
    );
    let markdown = std::fs::read_to_string(output.join("report.md")).unwrap();
    assert!(markdown.contains("| Metric | Unit | Better | silence | additive |"));
    assert!(output.join("audio/2004_first.midi/additive.wav").is_file());

    // The printed defaults are a complete, valid settings file.
    let printed = st_eval().arg("--print-default-config").output().unwrap();
    assert!(printed.status.success());
    let defaults = EvalConfig::from_toml_str(&text(&printed.stdout)).unwrap();
    assert_eq!(defaults, EvalConfig::default());

    // Listing the pairs renders nothing.
    let listed = st_eval()
        .arg("--list")
        .arg("--dataset-root")
        .arg(dataset.path())
        .output()
        .unwrap();
    assert!(listed.status.success());
    assert_eq!(text(&listed.stdout).lines().count(), 3);
    assert!(text(&listed.stderr).contains("4 listed"));

    // Clear errors.
    let failures: [(&[&str], &str); 5] = [
        (&["--no-synth", "--no-baselines"], "nothing to evaluate"),
        (
            &["--no-synth", "--config", "/nonexistent/eval.toml"],
            "/nonexistent/eval.toml",
        ),
        (
            &["--no-synth", "--dataset-root", "/nonexistent/data"],
            "not a directory",
        ),
        (&["--no-synth", "--duration=-3"], "excerpt"),
        (
            &["--no-synth", "--synth-config", "piano.toml"],
            "cannot be used with",
        ),
    ];
    for (arguments, expected) in failures {
        let failed = st_eval().args(arguments).output().unwrap();
        let stderr = text(&failed.stderr);
        assert!(!failed.status.success(), "{arguments:?} succeeded");
        assert!(stderr.contains(expected), "{arguments:?}: {stderr}");
    }
    let bad_config = work.path().join("bad.toml");
    std::fs::write(&bad_config, "[dataset]\nmax_item = 3\n").unwrap();
    let failed = st_eval()
        .arg("--no-synth")
        .arg("--config")
        .arg(&bad_config)
        .output()
        .unwrap();
    assert!(!failed.status.success());
    assert!(
        text(&failed.stderr).contains("max_item"),
        "{}",
        text(&failed.stderr)
    );
}
