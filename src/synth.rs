//! The pipeline wired together.

use crate::audio::Sound;
use crate::config::{Config, Normalize};
use crate::error::{Error, Result};
use crate::harness::Renderer;
use crate::input::Performance;
use crate::midi::MidiPerformance;
use crate::stage::{ActionOutput, InstrumentOutput, PianoModel, RoomResponse};
use crate::{action, instrument, room, touch};

/// A piano in a room, ready to play.
///
/// Building one does the work that depends only on the configuration: the
/// instrument model (tuning, modes) and the room's impulse responses. It can
/// then render any number of performances.
pub struct Synthesizer {
    config: Config,
    model: PianoModel,
    room: RoomResponse,
}

impl Synthesizer {
    /// Validate the configuration and precompute the instrument and the room.
    pub fn new(config: Config) -> Result<Self> {
        config.validate()?;
        let model = instrument::build::build_model(&config)?;
        let room =
            room::compute_response(&config, &model.radiation.sources, config.render.sample_rate)?;
        Ok(Synthesizer {
            config,
            model,
            room,
        })
    }

    /// The configuration this synthesizer was built from.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The numerical model of the instrument.
    pub fn model(&self) -> &PianoModel {
        &self.model
    }

    /// The room's impulse responses.
    pub fn room_response(&self) -> &RoomResponse {
        &self.room
    }

    /// Stage 1: forces to hammer strikes and damper movements.
    pub fn run_action(&self, performance: &Performance) -> Result<ActionOutput> {
        performance.validate()?;
        action::simulate(performance, &self.config)
    }

    /// Stage 2: hammer strikes to the signals of the instrument's sound sources.
    pub fn run_instrument(&self, action: &ActionOutput) -> Result<InstrumentOutput> {
        instrument::solver::simulate(&self.model, action, &self.config)
    }

    /// Stage 3: source signals to pressure at the microphones, in pascals.
    pub fn run_room(&self, output: &InstrumentOutput) -> Result<Vec<Vec<f32>>> {
        room::apply(&self.room, output)
    }

    /// Render a performance given as forces. Sample 0 is performance time zero.
    pub fn render(&self, performance: &Performance) -> Result<Sound> {
        let pressure = self.render_pressure(performance)?;
        self.finish(pressure, 0.0)
    }

    /// Render MIDI. Sample 0 is MIDI time zero.
    pub fn render_midi(&self, midi: &MidiPerformance) -> Result<Sound> {
        let touch = touch::performance_from_midi(midi, &self.config)?;
        let pressure = self.render_pressure(&touch.performance)?;
        self.finish(pressure, touch.lead_in_s)
    }

    fn render_pressure(&self, performance: &Performance) -> Result<Vec<Vec<f32>>> {
        let action = self.run_action(performance)?;
        let instrument = self.run_instrument(&action)?;
        self.run_room(&instrument)
    }

    /// Drop the lead-in and set the output level.
    fn finish(&self, mut pressure: Vec<Vec<f32>>, lead_in_s: f64) -> Result<Sound> {
        let render = &self.config.render;
        let skip = (lead_in_s * render.sample_rate as f64).round() as usize;
        for channel in &mut pressure {
            let skip = skip.min(channel.len());
            channel.drain(..skip);
        }
        let mut sound = Sound::new(render.sample_rate, pressure)?;
        if sound
            .channels
            .iter()
            .flatten()
            .any(|sample| !sample.is_finite())
        {
            return Err(Error::Simulation(
                "the render produced non-finite samples".into(),
            ));
        }
        match render.normalize {
            Normalize::Peak => sound.normalize_peak(10f32.powf(render.peak_dbfs as f32 / 20.0)),
            Normalize::None => sound.scale(1.0 / render.pascals_full_scale as f32),
        }
        Ok(sound)
    }
}

impl Renderer for Synthesizer {
    fn name(&self) -> &str {
        "sound-tracing"
    }

    fn render(&self, midi: &MidiPerformance) -> Result<Sound> {
        self.render_midi(midi)
    }
}

/// Render a performance given as forces with a freshly built synthesizer.
pub fn render(performance: &Performance, config: &Config) -> Result<Sound> {
    Synthesizer::new(config.clone())?.render(performance)
}

/// Render the bytes of a MIDI file. The `[touch]` section of the
/// configuration defines the force profile each note is played with.
pub fn midi_to_sound(midi_bytes: &[u8], config: &Config) -> Result<Sound> {
    let midi = MidiPerformance::parse(midi_bytes)?;
    Synthesizer::new(config.clone())?.render_midi(&midi)
}
