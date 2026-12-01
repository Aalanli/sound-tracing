//! Reading MIDI files into a plain list of notes and pedal movements.
//!
//! This module only parses. Turning notes into key forces is the job of
//! [`crate::touch`].

use midly::{MetaMessage, MidiMessage, Smf, Timing, TrackEventKind};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::input::Pedal;

/// MIDI controller number of the sustain pedal.
pub const CC_SUSTAIN: u8 = 64;
/// MIDI controller number of the sostenuto pedal.
pub const CC_SOSTENUTO: u8 = 66;
/// MIDI controller number of the soft (una corda) pedal.
pub const CC_UNA_CORDA: u8 = 67;

/// One played note.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Note {
    /// MIDI key number (middle C = 60).
    pub key: u8,
    /// MIDI velocity, 1 to 127.
    pub velocity: u8,
    /// Note-on time in seconds.
    pub start: f64,
    /// Note-off time in seconds.
    pub end: f64,
}

/// A change of pedal position.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct PedalEvent {
    pub pedal: Pedal,
    /// Time in seconds.
    pub time: f64,
    /// Controller value, 0 (up) to 127 (fully down).
    pub value: u8,
}

/// The content of a MIDI file that matters for a piano.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct MidiPerformance {
    /// Notes sorted by start time.
    pub notes: Vec<Note>,
    /// Pedal events sorted by time.
    pub pedals: Vec<PedalEvent>,
}

enum RawKind {
    Tempo(u32),
    NoteOn { channel: u8, key: u8, velocity: u8 },
    NoteOff { channel: u8, key: u8 },
    Control { controller: u8, value: u8 },
}

impl MidiPerformance {
    /// Parse a Standard MIDI File. All tracks and channels are merged.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let smf = Smf::parse(bytes).map_err(|e| Error::Midi(e.to_string()))?;

        // Collect every event with its absolute tick. `order` keeps the file
        // order among events that share a tick.
        let mut raw: Vec<(u64, usize, RawKind)> = Vec::new();
        for track in &smf.tracks {
            let mut tick = 0u64;
            for event in track {
                tick += event.delta.as_int() as u64;
                let kind = match event.kind {
                    TrackEventKind::Meta(MetaMessage::Tempo(us)) => RawKind::Tempo(us.as_int()),
                    TrackEventKind::Midi { channel, message } => {
                        let channel = channel.as_int();
                        match message {
                            MidiMessage::NoteOn { key, vel } if vel.as_int() > 0 => {
                                RawKind::NoteOn {
                                    channel,
                                    key: key.as_int(),
                                    velocity: vel.as_int(),
                                }
                            }
                            MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. } => {
                                RawKind::NoteOff {
                                    channel,
                                    key: key.as_int(),
                                }
                            }
                            MidiMessage::Controller { controller, value } => RawKind::Control {
                                controller: controller.as_int(),
                                value: value.as_int(),
                            },
                            _ => continue,
                        }
                    }
                    _ => continue,
                };
                raw.push((tick, raw.len(), kind));
            }
        }
        raw.sort_by_key(|&(tick, order, _)| (tick, order));

        // Seconds per tick: fixed for timecode files, tempo-dependent otherwise.
        let (ticks_per_beat, fixed_seconds_per_tick) = match smf.header.timing {
            Timing::Metrical(tpb) => (tpb.as_int() as f64, None),
            Timing::Timecode(fps, subframe) => {
                (1.0, Some(1.0 / (fps.as_f32() as f64 * subframe as f64)))
            }
        };
        let mut us_per_beat = 500_000.0; // the MIDI default, 120 beats per minute
        let mut last_tick = 0u64;
        let mut time = 0.0f64;

        let mut notes: Vec<Note> = Vec::new();
        let mut pedals: Vec<PedalEvent> = Vec::new();
        // Index into `notes` of the note currently sounding on (channel, key).
        let mut open: std::collections::HashMap<(u8, u8), usize> = Default::default();

        for (tick, _, kind) in raw {
            let delta = (tick - last_tick) as f64;
            time += match fixed_seconds_per_tick {
                Some(spt) => delta * spt,
                None => delta * us_per_beat / ticks_per_beat * 1e-6,
            };
            last_tick = tick;
            match kind {
                RawKind::Tempo(us) => us_per_beat = us as f64,
                RawKind::NoteOn {
                    channel,
                    key,
                    velocity,
                } => {
                    // A second note-on for a sounding key restarts the note.
                    if let Some(index) = open.remove(&(channel, key)) {
                        notes[index].end = time;
                    }
                    open.insert((channel, key), notes.len());
                    notes.push(Note {
                        key,
                        velocity,
                        start: time,
                        end: f64::NAN,
                    });
                }
                RawKind::NoteOff { channel, key } => {
                    if let Some(index) = open.remove(&(channel, key)) {
                        notes[index].end = time;
                    }
                }
                RawKind::Control { controller, value } => {
                    let pedal = match controller {
                        CC_SUSTAIN => Pedal::Sustain,
                        CC_SOSTENUTO => Pedal::Sostenuto,
                        CC_UNA_CORDA => Pedal::UnaCorda,
                        _ => continue,
                    };
                    pedals.push(PedalEvent { pedal, time, value });
                }
            }
        }
        // Notes never switched off end with the file.
        for index in open.into_values() {
            notes[index].end = time;
        }
        // Zero-length notes carry no information for a piano.
        notes.retain(|n| n.end > n.start);
        notes.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.key.cmp(&b.key)));
        Ok(MidiPerformance { notes, pedals })
    }

    /// Read and parse a MIDI file.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| Error::file(path, e))?;
        Self::parse(&bytes)
    }

    /// Time of the last note-off or pedal event.
    pub fn duration(&self) -> f64 {
        let notes = self.notes.iter().map(|n| n.end).fold(0.0, f64::max);
        let pedals = self.pedals.iter().map(|p| p.time).fold(0.0, f64::max);
        notes.max(pedals)
    }

    /// Pedal value (0 to 127) in effect at time `t`.
    pub fn pedal_value_at(&self, pedal: Pedal, t: f64) -> u8 {
        self.pedals
            .iter()
            .take_while(|e| e.time <= t)
            .filter(|e| e.pedal == pedal)
            .last()
            .map_or(0, |e| e.value)
    }

    /// The part between `start` and `end` seconds, with times shifted so that
    /// `start` becomes zero.
    ///
    /// Notes that begin inside the range are kept and cut off at `end`. Notes
    /// that began earlier are dropped, because their attack is not in the
    /// range. Pedals start from the position they had at `start`.
    pub fn crop(&self, start: f64, end: f64) -> MidiPerformance {
        let notes = self
            .notes
            .iter()
            .filter(|n| n.start >= start && n.start < end)
            .map(|n| Note {
                start: n.start - start,
                end: n.end.min(end) - start,
                ..*n
            })
            .collect();
        let mut pedals = Vec::new();
        for pedal in Pedal::ALL {
            let value = self.pedal_value_at(pedal, start);
            if value > 0 {
                pedals.push(PedalEvent {
                    pedal,
                    time: 0.0,
                    value,
                });
            }
        }
        pedals.extend(
            self.pedals
                .iter()
                .filter(|e| e.time > start && e.time < end)
                .map(|e| PedalEvent {
                    time: e.time - start,
                    ..*e
                }),
        );
        MidiPerformance { notes, pedals }
    }

    /// Encode as a single-track Standard MIDI File with millisecond-accurate
    /// timing (2000 ticks per second). Used for tests and for writing excerpts.
    pub fn to_smf_bytes(&self) -> Result<Vec<u8>> {
        use midly::num::{u4, u7, u15, u24, u28};
        use midly::{Format, Header, TrackEvent};

        const TICKS_PER_BEAT: u16 = 1000;
        const US_PER_BEAT: u32 = 500_000;
        let to_tick = |t: f64| (t.max(0.0) * 2000.0).round() as u64;

        // (tick, priority, message): at equal ticks, note-offs go first so a
        // repeated key is released before it is struck again.
        let mut events: Vec<(u64, u8, MidiMessage)> = Vec::new();
        for n in &self.notes {
            let on = to_tick(n.start);
            let off = to_tick(n.end).max(on + 1);
            events.push((
                on,
                2,
                MidiMessage::NoteOn {
                    key: u7::new(n.key),
                    vel: u7::new(n.velocity.clamp(1, 127)),
                },
            ));
            events.push((
                off,
                0,
                MidiMessage::NoteOff {
                    key: u7::new(n.key),
                    vel: u7::new(0),
                },
            ));
        }
        for e in &self.pedals {
            let controller = match e.pedal {
                Pedal::Sustain => CC_SUSTAIN,
                Pedal::Sostenuto => CC_SOSTENUTO,
                Pedal::UnaCorda => CC_UNA_CORDA,
            };
            events.push((
                to_tick(e.time),
                1,
                MidiMessage::Controller {
                    controller: u7::new(controller),
                    value: u7::new(e.value.min(127)),
                },
            ));
        }
        events.sort_by_key(|&(tick, priority, _)| (tick, priority));

        let mut track = vec![TrackEvent {
            delta: u28::new(0),
            kind: TrackEventKind::Meta(MetaMessage::Tempo(u24::new(US_PER_BEAT))),
        }];
        let mut last = 0u64;
        for (tick, _, message) in events {
            track.push(TrackEvent {
                delta: u28::new((tick - last) as u32),
                kind: TrackEventKind::Midi {
                    channel: u4::new(0),
                    message,
                },
            });
            last = tick;
        }
        track.push(TrackEvent {
            delta: u28::new(0),
            kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
        });

        let mut smf = Smf::new(Header::new(
            Format::SingleTrack,
            Timing::Metrical(u15::new(TICKS_PER_BEAT)),
        ));
        smf.tracks.push(track);
        let mut bytes = Vec::new();
        smf.write_std(&mut bytes)
            .map_err(|e| Error::Midi(e.to_string()))?;
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> MidiPerformance {
        MidiPerformance {
            notes: vec![
                Note {
                    key: 60,
                    velocity: 80,
                    start: 0.5,
                    end: 1.5,
                },
                Note {
                    key: 64,
                    velocity: 50,
                    start: 1.0,
                    end: 3.0,
                },
                Note {
                    key: 60,
                    velocity: 100,
                    start: 2.0,
                    end: 2.25,
                },
            ],
            pedals: vec![
                PedalEvent {
                    pedal: Pedal::Sustain,
                    time: 0.75,
                    value: 127,
                },
                PedalEvent {
                    pedal: Pedal::Sustain,
                    time: 2.5,
                    value: 0,
                },
                PedalEvent {
                    pedal: Pedal::UnaCorda,
                    time: 2.75,
                    value: 90,
                },
            ],
        }
    }

    #[test]
    fn smf_round_trip() {
        let original = sample();
        let parsed = MidiPerformance::parse(&original.to_smf_bytes().unwrap()).unwrap();
        assert_eq!(parsed, original);
        assert!((parsed.duration() - 3.0).abs() < 1e-9);
    }

    #[test]
    fn tempo_changes_are_applied() {
        use midly::num::{u4, u7, u15, u24, u28};
        use midly::{Format, Header, TrackEvent};
        let midi = |delta: u32, message| TrackEvent {
            delta: u28::new(delta),
            kind: TrackEventKind::Midi {
                channel: u4::new(0),
                message,
            },
        };
        let tempo = |delta: u32, us: u32| TrackEvent {
            delta: u28::new(delta),
            kind: TrackEventKind::Meta(MetaMessage::Tempo(u24::new(us))),
        };
        let on = MidiMessage::NoteOn {
            key: u7::new(69),
            vel: u7::new(64),
        };
        // Note-on with velocity zero is a note-off.
        let off = MidiMessage::NoteOn {
            key: u7::new(69),
            vel: u7::new(0),
        };
        let mut smf = Smf::new(Header::new(
            Format::SingleTrack,
            Timing::Metrical(u15::new(480)),
        ));
        smf.tracks.push(vec![
            tempo(0, 1_000_000), // one beat per second
            midi(480, on),       // t = 1.0
            tempo(480, 250_000), // t = 2.0, now four beats per second
            midi(480, off),      // t = 2.25
        ]);
        let mut bytes = Vec::new();
        smf.write_std(&mut bytes).unwrap();
        let parsed = MidiPerformance::parse(&bytes).unwrap();
        assert_eq!(parsed.notes.len(), 1);
        assert!((parsed.notes[0].start - 1.0).abs() < 1e-9);
        assert!((parsed.notes[0].end - 2.25).abs() < 1e-9);
    }

    #[test]
    fn crop_shifts_times_and_carries_pedal_state() {
        let cropped = sample().crop(0.9, 2.1);
        assert_eq!(cropped.notes.len(), 2);
        assert!((cropped.notes[0].start - 0.1).abs() < 1e-9);
        assert_eq!(cropped.notes[0].key, 64);
        assert!((cropped.notes[0].end - 1.2).abs() < 1e-9); // cut at the range end
        assert_eq!(cropped.notes[1].key, 60);
        // The sustain pedal was already down at 0.9 s.
        assert_eq!(cropped.pedals.len(), 1);
        assert_eq!(cropped.pedals[0].time, 0.0);
        assert_eq!(cropped.pedals[0].value, 127);
    }

    #[test]
    fn garbage_is_an_error() {
        assert!(MidiPerformance::parse(b"not a midi file").is_err());
    }
}
