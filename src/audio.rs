//! The output of a render: sampled sound, with WAV reading and writing.

use std::io::{Read, Seek, Write};
use std::path::Path;

use crate::error::{Error, Result};

/// Sample encoding of a WAV file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WavFormat {
    /// 16-bit integer PCM, the most widely readable.
    Pcm16,
    /// 24-bit integer PCM.
    Pcm24,
    /// 32-bit float, which keeps the samples exactly.
    #[default]
    Float32,
}

/// Multi-channel sampled audio. One channel per microphone.
#[derive(Clone, Debug, PartialEq)]
pub struct Sound {
    /// Samples per second.
    pub sample_rate: u32,
    /// `channels[c][n]` is sample `n` of channel `c`. All channels have the same length.
    pub channels: Vec<Vec<f32>>,
}

impl Sound {
    /// Build a sound, checking that every channel has the same length.
    pub fn new(sample_rate: u32, channels: Vec<Vec<f32>>) -> Result<Self> {
        if sample_rate == 0 {
            return Err(Error::Audio("sample rate must be positive".into()));
        }
        if let Some(first) = channels.first()
            && channels.iter().any(|c| c.len() != first.len())
        {
            return Err(Error::Audio("channels differ in length".into()));
        }
        Ok(Sound {
            sample_rate,
            channels,
        })
    }

    /// A single-channel sound.
    pub fn mono(sample_rate: u32, samples: Vec<f32>) -> Self {
        Sound {
            sample_rate,
            channels: vec![samples],
        }
    }

    /// Silence of the given shape.
    pub fn silence(sample_rate: u32, channels: usize, frames: usize) -> Self {
        Sound {
            sample_rate,
            channels: vec![vec![0.0; frames]; channels],
        }
    }

    /// Number of samples per channel.
    pub fn frames(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// Number of channels.
    pub fn num_channels(&self) -> usize {
        self.channels.len()
    }

    /// Length in seconds.
    pub fn duration_s(&self) -> f64 {
        self.frames() as f64 / self.sample_rate as f64
    }

    /// Largest absolute sample value over all channels.
    pub fn peak(&self) -> f32 {
        self.channels
            .iter()
            .flatten()
            .fold(0.0f32, |m, &x| m.max(x.abs()))
    }

    /// Root-mean-square over all channels.
    pub fn rms(&self) -> f32 {
        let n = self.frames() * self.num_channels();
        if n == 0 {
            return 0.0;
        }
        let sum: f64 = self
            .channels
            .iter()
            .flatten()
            .map(|&x| (x as f64) * (x as f64))
            .sum();
        (sum / n as f64).sqrt() as f32
    }

    /// Multiply every sample by `gain`.
    pub fn scale(&mut self, gain: f32) {
        for x in self.channels.iter_mut().flatten() {
            *x *= gain;
        }
    }

    /// Scale so the largest absolute sample equals `peak`. Silence is left alone.
    pub fn normalize_peak(&mut self, peak: f32) {
        let current = self.peak();
        if current > 0.0 {
            self.scale(peak / current);
        }
    }

    /// Average of all channels.
    pub fn to_mono(&self) -> Vec<f32> {
        let n = self.num_channels();
        if n == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; self.frames()];
        for channel in &self.channels {
            for (o, &x) in out.iter_mut().zip(channel) {
                *o += x;
            }
        }
        let inv = 1.0 / n as f32;
        out.iter_mut().for_each(|o| *o *= inv);
        out
    }

    /// The part from `start_s` lasting `duration_s`, clipped to the sound.
    pub fn slice(&self, start_s: f64, duration_s: f64) -> Sound {
        let frames = self.frames();
        let rate = self.sample_rate as f64;
        let start = ((start_s.max(0.0) * rate).round() as usize).min(frames);
        let end = (((start_s + duration_s).max(0.0) * rate).round() as usize).clamp(start, frames);
        Sound {
            sample_rate: self.sample_rate,
            channels: self
                .channels
                .iter()
                .map(|c| c[start..end].to_vec())
                .collect(),
        }
    }

    /// Convert to another sample rate with a windowed-sinc filter.
    pub fn resampled(&self, sample_rate: u32) -> Sound {
        Sound {
            sample_rate,
            channels: self
                .channels
                .iter()
                .map(|c| resample(c, self.sample_rate, sample_rate))
                .collect(),
        }
    }

    /// Write a 32-bit float WAV file.
    pub fn to_wav(&self, path: impl AsRef<Path>) -> Result<()> {
        self.to_wav_with(path, WavFormat::Float32)
    }

    /// Write a WAV file in the given sample format. Integer formats clip at full scale.
    pub fn to_wav_with(&self, path: impl AsRef<Path>, format: WavFormat) -> Result<()> {
        let path = path.as_ref();
        let file = std::fs::File::create(path).map_err(|e| Error::file(path, e))?;
        self.write_wav(std::io::BufWriter::new(file), format)
    }

    /// Encode as WAV into memory.
    pub fn to_wav_bytes(&self, format: WavFormat) -> Result<Vec<u8>> {
        let mut cursor = std::io::Cursor::new(Vec::new());
        self.write_wav(&mut cursor, format)?;
        Ok(cursor.into_inner())
    }

    /// Encode as WAV into any seekable writer.
    pub fn write_wav<W: Write + Seek>(&self, writer: W, format: WavFormat) -> Result<()> {
        if self.channels.is_empty() {
            return Err(Error::Audio("cannot write a sound with no channels".into()));
        }
        let (bits_per_sample, sample_format) = match format {
            WavFormat::Pcm16 => (16, hound::SampleFormat::Int),
            WavFormat::Pcm24 => (24, hound::SampleFormat::Int),
            WavFormat::Float32 => (32, hound::SampleFormat::Float),
        };
        let spec = hound::WavSpec {
            channels: self.num_channels() as u16,
            sample_rate: self.sample_rate,
            bits_per_sample,
            sample_format,
        };
        let mut wav = hound::WavWriter::new(writer, spec).map_err(audio_err)?;
        for frame in 0..self.frames() {
            for channel in &self.channels {
                let x = channel[frame];
                match format {
                    WavFormat::Float32 => wav.write_sample(x),
                    WavFormat::Pcm16 => {
                        wav.write_sample((x.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                    }
                    WavFormat::Pcm24 => {
                        wav.write_sample((x.clamp(-1.0, 1.0) * 8_388_607.0).round() as i32)
                    }
                }
                .map_err(audio_err)?;
            }
        }
        wav.finalize().map_err(audio_err)
    }

    /// Read a whole WAV file. Integer samples are scaled to [-1, 1].
    pub fn from_wav(path: impl AsRef<Path>) -> Result<Sound> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|e| Error::file(path, e))?;
        Self::read_wav(std::io::BufReader::new(file), 0.0, f64::INFINITY)
    }

    /// Read part of a WAV file without loading the rest.
    pub fn from_wav_range(path: impl AsRef<Path>, start_s: f64, duration_s: f64) -> Result<Sound> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|e| Error::file(path, e))?;
        Self::read_wav(std::io::BufReader::new(file), start_s, duration_s)
    }

    /// Decode a WAV held in memory.
    pub fn from_wav_bytes(bytes: &[u8]) -> Result<Sound> {
        Self::read_wav(std::io::Cursor::new(bytes), 0.0, f64::INFINITY)
    }

    /// Decode `duration_s` seconds of WAV starting at `start_s` from a seekable reader.
    pub fn read_wav<R: Read + Seek>(reader: R, start_s: f64, duration_s: f64) -> Result<Sound> {
        let mut wav = hound::WavReader::new(reader).map_err(audio_err)?;
        let spec = wav.spec();
        let n_channels = spec.channels as usize;
        if n_channels == 0 {
            return Err(Error::Audio("WAV file has no channels".into()));
        }
        let total_frames = wav.duration() as usize;
        let rate = spec.sample_rate as f64;
        let start = ((start_s.max(0.0) * rate).round() as usize).min(total_frames);
        let wanted = if duration_s.is_finite() {
            (duration_s.max(0.0) * rate).round() as usize
        } else {
            usize::MAX
        };
        let frames = wanted.min(total_frames - start);
        if start > 0 {
            wav.seek(start as u32)?;
        }
        let mut channels = vec![Vec::with_capacity(frames); n_channels];
        let total = frames * n_channels;
        match spec.sample_format {
            hound::SampleFormat::Float => {
                for (i, sample) in wav.samples::<f32>().take(total).enumerate() {
                    channels[i % n_channels].push(sample.map_err(audio_err)?);
                }
            }
            hound::SampleFormat::Int => {
                let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
                for (i, sample) in wav.samples::<i32>().take(total).enumerate() {
                    channels[i % n_channels].push(sample.map_err(audio_err)? as f32 * scale);
                }
            }
        }
        Sound::new(spec.sample_rate, channels)
    }
}

fn audio_err(e: hound::Error) -> Error {
    Error::Audio(e.to_string())
}

/// Resample one channel from `from_rate` to `to_rate` with a Kaiser-windowed
/// sinc filter. The cutoff sits just below the lower of the two Nyquist
/// frequencies, so downsampling does not alias.
pub fn resample(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == to_rate || input.is_empty() {
        return input.to_vec();
    }
    let ratio = to_rate as f64 / from_rate as f64;
    let out_len = (input.len() as f64 * ratio).round() as usize;

    // Cutoff in cycles per input sample, with a guard band below Nyquist.
    let cutoff = 0.5 * ratio.min(1.0) * 0.96;
    const ZERO_CROSSINGS: f64 = 32.0;
    const KAISER_BETA: f64 = 9.0;
    // The sinc has zero crossings every 1 / (2 cutoff) input samples.
    let half_width = ZERO_CROSSINGS / (2.0 * cutoff);

    // Tabulate the kernel on a fine grid and interpolate linearly at run time.
    const TABLE_RESOLUTION: f64 = 512.0; // table points per input sample
    let table_len = (half_width * TABLE_RESOLUTION).ceil() as usize + 2;
    let i0_beta = bessel_i0(KAISER_BETA);
    let table: Vec<f64> = (0..table_len)
        .map(|i| {
            let x = i as f64 / TABLE_RESOLUTION;
            if x >= half_width {
                return 0.0;
            }
            let u = x / half_width;
            let window = bessel_i0(KAISER_BETA * (1.0 - u * u).sqrt()) / i0_beta;
            window * sinc(2.0 * cutoff * x)
        })
        .collect();
    let kernel = |x: f64| -> f64 {
        let pos = x.abs() * TABLE_RESOLUTION;
        let i = pos as usize;
        if i + 1 >= table.len() {
            return 0.0;
        }
        let frac = pos - i as f64;
        table[i] + (table[i + 1] - table[i]) * frac
    };

    let last = input.len() as isize - 1;
    (0..out_len)
        .map(|n| {
            let center = n as f64 / ratio;
            let lo = (center - half_width).ceil() as isize;
            let hi = (center + half_width).floor() as isize;
            let mut acc = 0.0;
            let mut norm = 0.0;
            for k in lo..=hi {
                let w = kernel(k as f64 - center);
                norm += w;
                if k >= 0 && k <= last {
                    acc += w * input[k as usize] as f64;
                }
            }
            (acc / norm) as f32
        })
        .collect()
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// Modified Bessel function of the first kind, order zero.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half = x / 2.0;
    for k in 1..64 {
        term *= (half / k as f64) * (half / k as f64);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, freq: f64, seconds: f64) -> Vec<f32> {
        let n = (rate as f64 * seconds) as usize;
        (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / rate as f64).sin() as f32)
            .collect()
    }

    #[test]
    fn wav_round_trip_float_is_exact() {
        let sound = Sound::new(
            48_000,
            vec![tone(48_000, 440.0, 0.1), tone(48_000, 660.0, 0.1)],
        )
        .unwrap();
        let bytes = sound.to_wav_bytes(WavFormat::Float32).unwrap();
        assert_eq!(Sound::from_wav_bytes(&bytes).unwrap(), sound);
    }

    #[test]
    fn wav_round_trip_pcm_is_close() {
        let sound = Sound::mono(44_100, tone(44_100, 440.0, 0.05));
        for (format, tolerance) in [(WavFormat::Pcm16, 1e-4), (WavFormat::Pcm24, 1e-6)] {
            let back = Sound::from_wav_bytes(&sound.to_wav_bytes(format).unwrap()).unwrap();
            assert_eq!(back.frames(), sound.frames());
            for (a, b) in back.channels[0].iter().zip(&sound.channels[0]) {
                assert!((a - b).abs() < tolerance);
            }
        }
    }

    #[test]
    fn wav_file_and_range_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tone.wav");
        let sound = Sound::mono(8_000, tone(8_000, 100.0, 1.0));
        sound.to_wav(&path).unwrap();
        assert_eq!(Sound::from_wav(&path).unwrap(), sound);
        let part = Sound::from_wav_range(&path, 0.25, 0.5).unwrap();
        assert_eq!(part.frames(), 4_000);
        assert_eq!(part.channels[0][..], sound.channels[0][2_000..6_000]);
    }

    #[test]
    fn mismatched_channels_are_rejected() {
        assert!(Sound::new(48_000, vec![vec![0.0; 3], vec![0.0; 4]]).is_err());
    }

    #[test]
    fn resampling_preserves_a_tone() {
        for (from, to) in [(44_100, 48_000), (96_000, 48_000), (48_000, 16_000)] {
            let input = tone(from, 1_000.0, 0.5);
            let output = resample(&input, from, to);
            let expected = tone(to, 1_000.0, 0.5);
            assert!((output.len() as i64 - expected.len() as i64).abs() <= 1);
            // Compare away from the edges, where the filter runs off the signal.
            let margin = to as usize / 50;
            let n = output.len().min(expected.len());
            let worst = (margin..n - margin)
                .map(|i| (output[i] - expected[i]).abs())
                .fold(0.0f32, f32::max);
            assert!(worst < 2e-3, "{from} -> {to}: worst error {worst}");
        }
    }

    #[test]
    fn downsampling_removes_content_above_the_new_nyquist() {
        let input = tone(48_000, 15_000.0, 0.25);
        let output = resample(&input, 48_000, 16_000);
        let margin = 400;
        let worst = output[margin..output.len() - margin]
            .iter()
            .fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(worst < 1e-3, "aliased level {worst}");
    }

    #[test]
    fn slicing_and_statistics() {
        let mut sound = Sound::mono(10, (0..20).map(|i| i as f32).collect());
        let part = sound.slice(0.5, 1.0);
        assert_eq!(
            part.channels[0],
            (5..15).map(|i| i as f32).collect::<Vec<_>>()
        );
        assert_eq!(sound.peak(), 19.0);
        sound.normalize_peak(1.0);
        assert!((sound.peak() - 1.0).abs() < 1e-6);
        assert!((sound.duration_s() - 2.0).abs() < 1e-12);
    }
}
