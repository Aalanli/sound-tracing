//! Finding the pairs of MIDI and audio files of a dataset.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::config::{DatasetConfig, Layout, Order};
use crate::error::{Error, Result};

/// A MIDI file and the recording of its performance.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Pair {
    /// Path of the MIDI file relative to the dataset root, with forward
    /// slashes: the name of the pair in reports.
    pub id: String,
    /// The MIDI file.
    pub midi: PathBuf,
    /// The recording.
    pub audio: PathBuf,
    /// Composer, when the dataset index gives one.
    pub composer: Option<String>,
    /// Title, when the dataset index gives one.
    pub title: Option<String>,
    /// Dataset split (`train`, `validation` or `test`), when indexed.
    pub split: Option<String>,
    /// Year of the performance, when indexed.
    pub year: Option<u32>,
    /// Length of the recording, seconds, when known.
    pub duration_s: Option<f64>,
}

/// What was found in a dataset and what was selected from it.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct DatasetSummary {
    /// Directory of the dataset.
    pub root: PathBuf,
    /// The layout that was used (never `auto`).
    pub layout: Layout,
    /// The index file, for MAESTRO.
    pub index: Option<PathBuf>,
    /// MIDI files listed by the index or found in the tree.
    pub listed: usize,
    /// Of those, how many passed the split and substring filters.
    pub matched: usize,
    /// Matched entries skipped because their recording is not on disk.
    pub missing_audio: usize,
    /// Matched index entries skipped because their MIDI file is not on disk.
    pub missing_midi: usize,
    /// Pairs selected for evaluation, after `max_items`.
    pub selected: usize,
}

/// The selected pairs of a dataset.
#[derive(Clone, Debug, PartialEq)]
pub struct Dataset {
    /// Counts of what was found and skipped.
    pub summary: DatasetSummary,
    /// The pairs to evaluate, in order.
    pub pairs: Vec<Pair>,
}

/// One row of the MAESTRO index.
#[derive(Deserialize)]
struct MaestroRow {
    canonical_composer: String,
    canonical_title: String,
    split: String,
    year: u32,
    midi_filename: String,
    audio_filename: String,
    duration: f64,
}

/// The `maestro-*.csv` file in `root`, if there is one (the last by name if
/// there are several).
fn find_index(root: &Path) -> Result<Option<PathBuf>> {
    let entries = std::fs::read_dir(root).map_err(|e| Error::file(root, e))?;
    let mut found: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            path.is_file() && name.starts_with("maestro-") && name.ends_with(".csv")
        })
        .collect();
    found.sort();
    Ok(found.pop())
}

fn has_extension(path: &Path, extensions: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| extensions.iter().any(|x| e.eq_ignore_ascii_case(x)))
}

/// Path relative to the root with forward slashes.
fn relative_id(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Every pair the MAESTRO index lists. Missing files are found out later.
fn list_maestro(root: &Path, index: &Path) -> Result<Vec<Pair>> {
    let describe = |e: csv::Error| Error::Dataset(format!("{}: {e}", index.display()));
    let mut reader = csv::Reader::from_path(index).map_err(describe)?;
    let mut pairs = Vec::new();
    for row in reader.deserialize::<MaestroRow>() {
        let row = row.map_err(describe)?;
        pairs.push(Pair {
            id: row.midi_filename.replace('\\', "/"),
            midi: root.join(&row.midi_filename),
            audio: root.join(&row.audio_filename),
            composer: Some(row.canonical_composer),
            title: Some(row.canonical_title),
            split: Some(row.split),
            year: Some(row.year),
            duration_s: Some(row.duration),
        });
    }
    Ok(pairs)
}

/// Every MIDI file under `root`, each with the WAV file of the same name
/// that should be beside it.
fn list_pairs(root: &Path) -> Result<Vec<Pair>> {
    let mut midi_files = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).map_err(|e| Error::file(&dir, e))? {
            let path = entry.map_err(|e| Error::file(&dir, e))?.path();
            if path.is_dir() {
                pending.push(path);
            } else if has_extension(&path, &["mid", "midi"]) {
                midi_files.push(path);
            }
        }
    }
    midi_files.sort();
    Ok(midi_files
        .into_iter()
        .map(|midi| {
            let audio = ["wav", "WAV", "wave"]
                .iter()
                .map(|extension| midi.with_extension(extension))
                .find(|candidate| candidate.is_file())
                .unwrap_or_else(|| midi.with_extension("wav"));
            Pair {
                id: relative_id(root, &midi),
                midi,
                audio,
                composer: None,
                title: None,
                split: None,
                year: None,
                duration_s: None,
            }
        })
        .collect())
}

/// Length of a WAV file from its header, seconds.
fn wav_duration_s(path: &Path) -> Option<f64> {
    let reader = hound::WavReader::open(path).ok()?;
    let rate = reader.spec().sample_rate;
    (rate > 0).then(|| reader.duration() as f64 / rate as f64)
}

/// A well-mixed number from a seed and a string, for the shuffled order.
fn shuffle_key(seed: u64, text: &str) -> u64 {
    // FNV-1a over the text, then the SplitMix64 finalizer.
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for byte in text.bytes() {
        hash = (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    hash ^ (hash >> 31)
}

/// Find the pairs of a dataset, apply the filters, skip (and count) entries
/// whose files are missing, order the rest and keep the first `max_items`.
pub fn discover(config: &DatasetConfig) -> Result<Dataset> {
    let root = &config.root;
    if !root.is_dir() {
        return Err(Error::Dataset(format!(
            "dataset root {} is not a directory",
            root.display()
        )));
    }
    let index = match config.layout {
        Layout::Pairs => None,
        Layout::Auto => find_index(root)?,
        Layout::Maestro => Some(find_index(root)?.ok_or_else(|| {
            Error::Dataset(format!("no maestro-*.csv index in {}", root.display()))
        })?),
    };
    let listed = match &index {
        Some(index) => list_maestro(root, index)?,
        None => list_pairs(root)?,
    };
    let mut summary = DatasetSummary {
        root: root.clone(),
        layout: if index.is_some() {
            Layout::Maestro
        } else {
            Layout::Pairs
        },
        index,
        listed: listed.len(),
        matched: 0,
        missing_audio: 0,
        missing_midi: 0,
        selected: 0,
    };

    let needles: Vec<String> = config.contains.iter().map(|s| s.to_lowercase()).collect();
    let matches = |pair: &Pair| -> bool {
        let split_ok = config.splits.is_empty()
            || pair
                .split
                .as_ref()
                .is_none_or(|split| config.splits.iter().any(|s| s.eq_ignore_ascii_case(split)));
        let text_ok = needles.is_empty() || {
            let haystack = format!(
                "{}\n{}\n{}",
                pair.id,
                pair.composer.as_deref().unwrap_or(""),
                pair.title.as_deref().unwrap_or("")
            )
            .to_lowercase();
            needles.iter().any(|needle| haystack.contains(needle))
        };
        split_ok && text_ok
    };

    let mut pairs = Vec::new();
    for mut pair in listed.into_iter().filter(matches) {
        summary.matched += 1;
        if !pair.midi.is_file() {
            summary.missing_midi += 1;
        } else if !pair.audio.is_file() {
            summary.missing_audio += 1;
        } else {
            if pair.duration_s.is_none() {
                pair.duration_s = wav_duration_s(&pair.audio);
            }
            pairs.push(pair);
        }
    }

    // Unknown lengths go last in either direction.
    let length = |pair: &Pair, unknown: f64| pair.duration_s.unwrap_or(unknown);
    match config.order {
        Order::AsListed => {}
        Order::Name => pairs.sort_by(|a, b| a.id.cmp(&b.id)),
        Order::ShortestFirst => {
            pairs.sort_by(|a, b| length(a, f64::INFINITY).total_cmp(&length(b, f64::INFINITY)))
        }
        Order::LongestFirst => pairs
            .sort_by(|a, b| length(b, f64::NEG_INFINITY).total_cmp(&length(a, f64::NEG_INFINITY))),
        Order::Shuffled => pairs.sort_by_key(|pair| shuffle_key(config.seed, &pair.id)),
    }
    if config.max_items > 0 {
        pairs.truncate(config.max_items);
    }
    summary.selected = pairs.len();
    Ok(Dataset { summary, pairs })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A WAV file of the given length holding silence.
    fn write_wav(path: &Path, seconds: f64) {
        crate::audio::Sound::silence(8_000, 1, (8_000.0 * seconds) as usize)
            .to_wav_with(path, crate::audio::WavFormat::Pcm16)
            .unwrap();
    }

    fn maestro_fixture() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("2004")).unwrap();
        std::fs::create_dir_all(root.join("2018")).unwrap();
        let rows = [
            // composer, title, split, year, stem, duration, has midi, has audio
            (
                "Frédéric Chopin",
                "Etude Op. 10, No. 1",
                "train",
                2004,
                "2004/a",
                3.0,
                true,
                true,
            ),
            (
                "Franz Liszt",
                "\"La Campanella\", S. 141",
                "validation",
                2004,
                "2004/b",
                1.0,
                true,
                true,
            ),
            (
                "Claude Debussy",
                "Images, Book 1",
                "test",
                2018,
                "2018/c",
                2.0,
                true,
                false,
            ),
            (
                "Frédéric Chopin",
                "Ballade No. 1",
                "test",
                2018,
                "2018/d",
                2.5,
                true,
                true,
            ),
            (
                "Franz Schubert",
                "Impromptu",
                "train",
                2018,
                "2018/e",
                9.0,
                false,
                true,
            ),
        ];
        let mut csv = String::from(
            "canonical_composer,canonical_title,split,year,midi_filename,audio_filename,duration\n",
        );
        for (composer, title, split, year, stem, duration, midi, audio) in rows {
            let quoted = format!("\"{}\"", title.replace('"', "\"\""));
            csv.push_str(&format!(
                "{composer},{quoted},{split},{year},{stem}.midi,{stem}.wav,{duration}\n"
            ));
            if midi {
                std::fs::write(root.join(format!("{stem}.midi")), b"MThd").unwrap();
            }
            if audio {
                write_wav(&root.join(format!("{stem}.wav")), duration);
            }
        }
        std::fs::write(root.join("maestro-v9.9.9.csv"), csv).unwrap();
        dir
    }

    fn config(root: &Path) -> DatasetConfig {
        DatasetConfig {
            root: root.to_path_buf(),
            max_items: 0,
            ..Default::default()
        }
    }

    fn ids(dataset: &Dataset) -> Vec<&str> {
        dataset.pairs.iter().map(|p| p.id.as_str()).collect()
    }

    #[test]
    fn maestro_index_is_read_and_missing_files_are_counted() {
        let dir = maestro_fixture();
        let dataset = discover(&config(dir.path())).unwrap();
        assert_eq!(dataset.summary.layout, Layout::Maestro);
        assert!(
            dataset
                .summary
                .index
                .as_ref()
                .unwrap()
                .ends_with("maestro-v9.9.9.csv")
        );
        assert_eq!(dataset.summary.listed, 5);
        assert_eq!(dataset.summary.matched, 5);
        assert_eq!(dataset.summary.missing_audio, 1);
        assert_eq!(dataset.summary.missing_midi, 1);
        assert_eq!(dataset.summary.selected, 3);
        // Shortest first by default.
        assert_eq!(ids(&dataset), ["2004/b.midi", "2018/d.midi", "2004/a.midi"]);
        let liszt = &dataset.pairs[0];
        assert_eq!(liszt.title.as_deref(), Some("\"La Campanella\", S. 141"));
        assert_eq!(liszt.split.as_deref(), Some("validation"));
        assert_eq!(liszt.year, Some(2004));
        assert_eq!(liszt.duration_s, Some(1.0));
        assert!(liszt.audio.ends_with("2004/b.wav"));
    }

    #[test]
    fn filters_orders_and_limits_apply() {
        let dir = maestro_fixture();
        let base = config(dir.path());

        let by_split = discover(&DatasetConfig {
            splits: vec!["test".into()],
            ..base.clone()
        })
        .unwrap();
        assert_eq!(by_split.summary.matched, 2);
        assert_eq!(by_split.summary.missing_audio, 1);
        assert_eq!(ids(&by_split), ["2018/d.midi"]);

        let by_text = discover(&DatasetConfig {
            contains: vec!["chopin".into(), "campanella".into()],
            order: Order::Name,
            ..base.clone()
        })
        .unwrap();
        assert_eq!(ids(&by_text), ["2004/a.midi", "2004/b.midi", "2018/d.midi"]);

        let by_path = discover(&DatasetConfig {
            contains: vec!["2018/".into()],
            ..base.clone()
        })
        .unwrap();
        assert_eq!(by_path.summary.matched, 3);
        assert_eq!(ids(&by_path), ["2018/d.midi"]);

        let longest = discover(&DatasetConfig {
            order: Order::LongestFirst,
            max_items: 2,
            ..base.clone()
        })
        .unwrap();
        assert_eq!(ids(&longest), ["2004/a.midi", "2018/d.midi"]);
        assert_eq!(longest.summary.selected, 2);

        let listed = discover(&DatasetConfig {
            order: Order::AsListed,
            ..base.clone()
        })
        .unwrap();
        assert_eq!(ids(&listed), ["2004/a.midi", "2004/b.midi", "2018/d.midi"]);

        // A shuffle is a permutation that only depends on the seed.
        let shuffled = |seed| {
            let dataset = discover(&DatasetConfig {
                order: Order::Shuffled,
                seed,
                ..base.clone()
            })
            .unwrap();
            dataset.pairs.into_iter().map(|p| p.id).collect::<Vec<_>>()
        };
        assert_eq!(shuffled(1), shuffled(1));
        let mut sorted = shuffled(1);
        sorted.sort();
        assert_eq!(sorted, ["2004/a.midi", "2004/b.midi", "2018/d.midi"]);
        assert!((0..20).any(|seed| shuffled(seed) != shuffled(1)));
    }

    #[test]
    fn pairs_layout_matches_files_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("set/deep")).unwrap();
        for (stem, extension, audio) in [
            ("one", "mid", Some(2.0)),
            ("set/two", "midi", Some(1.0)),
            ("set/deep/three", "MID", None),
            ("set/four", "mid", Some(4.0)),
        ] {
            std::fs::write(root.join(format!("{stem}.{extension}")), b"MThd").unwrap();
            if let Some(seconds) = audio {
                write_wav(&root.join(format!("{stem}.wav")), seconds);
            }
        }
        // A recording without MIDI and an unrelated file are not pairs.
        write_wav(&root.join("set/orphan.wav"), 1.0);
        std::fs::write(root.join("notes.txt"), b"hello").unwrap();

        let dataset = discover(&config(root)).unwrap();
        assert_eq!(dataset.summary.layout, Layout::Pairs);
        assert_eq!(dataset.summary.index, None);
        assert_eq!(dataset.summary.listed, 4);
        assert_eq!(dataset.summary.missing_audio, 1);
        assert_eq!(ids(&dataset), ["set/two.midi", "one.mid", "set/four.mid"]);
        assert_eq!(dataset.pairs[0].duration_s, Some(1.0));
        assert!(dataset.pairs[0].composer.is_none());

        // Splits do not exist here and are ignored; substrings still apply.
        let filtered = discover(&DatasetConfig {
            splits: vec!["train".into()],
            contains: vec!["set/".into()],
            order: Order::Name,
            ..config(root)
        })
        .unwrap();
        assert_eq!(ids(&filtered), ["set/four.mid", "set/two.midi"]);
    }

    #[test]
    fn problems_with_the_dataset_are_reported() {
        let dir = tempfile::tempdir().unwrap();
        let missing = discover(&config(&dir.path().join("nowhere")));
        assert!(matches!(missing, Err(Error::Dataset(_))));
        // MAESTRO demanded but no index present.
        let no_index = discover(&DatasetConfig {
            layout: Layout::Maestro,
            ..config(dir.path())
        });
        assert!(matches!(no_index, Err(Error::Dataset(_))));
        // A malformed index names the file.
        std::fs::write(dir.path().join("maestro-x.csv"), "a,b\n1,2\n").unwrap();
        let message = discover(&config(dir.path())).unwrap_err().to_string();
        assert!(message.contains("maestro-x.csv"), "{message}");
        // An empty directory is an empty dataset, not an error.
        let empty = tempfile::tempdir().unwrap();
        assert_eq!(discover(&config(empty.path())).unwrap().summary.listed, 0);
    }

    /// The real MAESTRO index, when the dataset is present (in
    /// `data/maestro-v3.0.0` or wherever `MAESTRO_ROOT` points).
    #[test]
    #[ignore = "needs the MAESTRO dataset on disk"]
    fn the_real_maestro_index_parses() {
        let root = std::env::var("MAESTRO_ROOT")
            .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/data/maestro-v3.0.0").into());
        let dataset = discover(&DatasetConfig {
            layout: Layout::Maestro,
            ..config(Path::new(&root))
        })
        .unwrap();
        assert_eq!(dataset.summary.listed, 1276);
        assert_eq!(dataset.summary.missing_midi, 0);
        assert_eq!(
            dataset.summary.selected + dataset.summary.missing_audio,
            1276
        );
    }
}
