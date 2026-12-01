//! MIDI to forces: gives every note a key force profile and every pedal
//! controller a foot force, following `[touch]` in the configuration.
//!
//! See DESIGN.md, "Touch". The pieces:
//!
//! - [`attack`]: the force shape of an attack and the search for the force
//!   that throws the hammer at a wanted speed, run on the action model.
//! - [`keys`]: the notes of one key as windows, including repeated notes.
//! - [`pedals`]: pedal controllers as foot forces.
//!
//! What a note becomes: an attack that lasts until the key is on the keybed,
//! a settle to the hold force, and a release. With `onset_reference =
//! "hammer_strike"` the attack begins early by the travel time of the
//! action, so that the hammer strikes at the note-on. With
//! `release_reference = "damper_down"` the release begins early by the time
//! the key takes to rise to where its damper is back on the strings, so that
//! this happens at the note-off. A note too short for that is let go as soon
//! as its key has landed: the strike comes first, the damper is then late.
//!
//! A note keeps its hammer speed whatever state its key is in. When a key
//! is played again before it is back at rest, the earlier note is let go
//! just early enough for the key to rise past the repetition point, and the
//! new attack is solved from the position and speed the key then has. When
//! even that is too late, the note sounds late; when it could only sound
//! after the next note of the same key is due, it is left out.

pub mod attack;
pub mod keys;
pub mod pedals;

#[cfg(test)]
mod tests;

use crate::config::{Config, OnsetReference};
use crate::error::Result;
use crate::input::{FIRST_KEY, KEY_COUNT, Pedal, Performance, PressWindow, key_index};
use crate::midi::MidiPerformance;

pub use attack::Attack;
pub use keys::{Calibration, Calibrator, KeyNote, KeyWriter};

/// A performance generated from MIDI.
#[derive(Clone, Debug, PartialEq)]
pub struct TouchOutput {
    /// The force traces. Performance time is MIDI time plus `lead_in_s`.
    pub performance: Performance,
    /// Offset between MIDI time and performance time, seconds. This is
    /// `touch.lead_in_s`, or more when the first notes need a longer run-up
    /// for their hammers to strike on time.
    pub lead_in_s: f64,
}

/// Turn MIDI notes and pedal controllers into key and pedal forces.
///
/// Notes outside the 88 keys and notes without duration are left out.
pub fn performance_from_midi(midi: &MidiPerformance, config: &Config) -> Result<TouchOutput> {
    let touch = &config.touch;
    touch.validate()?;
    config.piano.action.validate()?;
    let mut calibrator = Calibrator::new(config);

    // The notes of every key in time order.
    let mut by_key: Vec<Vec<KeyNote>> = vec![Vec::new(); KEY_COUNT];
    for note in &midi.notes {
        let Some(index) = key_index(note.key) else {
            continue;
        };
        if note.start.is_finite() && note.end > note.start && note.velocity > 0 {
            by_key[index].push(KeyNote {
                velocity: note.velocity.min(127),
                on: note.start,
                off: note.end,
            });
        }
    }
    for notes in &mut by_key {
        notes.sort_by(|a, b| a.on.total_cmp(&b.on));
        // A key cannot be down twice: a note ends where the next one begins.
        for i in 1..notes.len() {
            notes[i - 1].off = notes[i - 1].off.min(notes[i].on);
        }
        notes.retain(|note| note.off > note.on);
    }

    // The lead-in must cover the earliest start of any force.
    let by_strike = touch.onset_reference == OnsetReference::HammerStrike;
    let mut earliest = 0.0f64;
    for (index, notes) in by_key.iter().enumerate() {
        let key = FIRST_KEY + index as u8;
        for note in notes {
            let travel = if by_strike {
                calibrator
                    .calibrate(key, note.velocity)
                    .strike_delay
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            earliest = earliest.min(note.on - travel);
        }
    }
    for event in &midi.pedals {
        if event.time.is_finite() {
            earliest = earliest.min(event.time);
        }
    }
    let lead_in = touch.lead_in_s.max(-earliest);

    let mut windows: Vec<PressWindow> = Vec::new();
    for (index, notes) in by_key.iter_mut().enumerate() {
        if notes.is_empty() {
            continue;
        }
        for note in notes.iter_mut() {
            note.on += lead_in;
            note.off += lead_in;
        }
        let key = FIRST_KEY + index as u8;
        KeyWriter::new(&mut calibrator, key).write(notes, &mut windows);
    }

    // A pedal that is still down when the MIDI ends is let go there.
    let end = midi.duration().max(0.0) + lead_in;
    for pedal in Pedal::ALL {
        windows.extend(pedals::pedal_windows(
            pedal,
            &midi.pedals,
            &touch.pedals,
            lead_in,
            end,
        ));
    }

    Ok(TouchOutput {
        performance: Performance::new(windows)?,
        lead_in_s: lead_in,
    })
}
