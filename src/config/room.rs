//! `[room]`: the room, where the piano stands in it and the microphones.
//!
//! Room coordinates: the room is the box `[0, x] × [0, y] × [0, z]` with z up.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Number of octave bands in which surface properties are given.
pub const BAND_COUNT: usize = 8;
/// Centre frequencies of the octave bands, Hz.
pub const BAND_CENTERS_HZ: [f64; BAND_COUNT] =
    [62.5, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];

/// How much of the room is simulated.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum RoomMode {
    /// Early reflections by image sources plus a ray-traced reverberant tail.
    #[default]
    Full,
    /// Image-source reflections only.
    ImageSource,
    /// No room at all: only the direct sound, as in an anechoic chamber.
    FreeField,
}

/// Acoustic properties of a surface, per octave band (62.5 Hz to 8 kHz).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Material {
    /// Fraction of incident energy absorbed, per band.
    pub absorption: [f64; BAND_COUNT],
    /// Fraction of reflected energy scattered diffusely instead of mirrored,
    /// per band.
    pub scattering: [f64; BAND_COUNT],
}

/// Which material covers each of the six surfaces of the room.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct SurfaceAssignment {
    pub floor: String,
    pub ceiling: String,
    /// The wall at x = 0.
    pub x_min: String,
    /// The wall at x = size.
    pub x_max: String,
    /// The wall at y = 0.
    pub y_min: String,
    /// The wall at y = size.
    pub y_max: String,
}

impl Default for SurfaceAssignment {
    fn default() -> Self {
        SurfaceAssignment {
            floor: "wood_floor".into(),
            ceiling: "plaster".into(),
            x_min: "plaster".into(),
            x_max: "curtain".into(),
            y_min: "plaster".into(),
            y_max: "plaster".into(),
        }
    }
}

/// A flat rectangular reflector inside the room, such as the piano lid.
/// Panels are seen by the ray tracer only, not by the image-source method.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Panel {
    /// Centre of the rectangle, room coordinates, m.
    pub center_m: [f64; 3],
    /// Half-extent along the first edge, m.
    pub half_u_m: [f64; 3],
    /// Half-extent along the second edge, m. Should be perpendicular to `half_u_m`.
    pub half_v_m: [f64; 3],
    /// Name of the material.
    pub material: String,
}

/// Where the piano stands.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct PianoPlacement {
    /// Centre of the soundboard in room coordinates, m.
    pub position_m: [f64; 3],
    /// Rotation about the vertical axis, degrees. At 0 the instrument's x
    /// axis (bass to treble) is the room's x axis.
    pub yaw_deg: f64,
}

impl Default for PianoPlacement {
    fn default() -> Self {
        PianoPlacement {
            position_m: [4.0, 3.5, 0.75],
            yaw_deg: 0.0,
        }
    }
}

/// Directional sensitivity of a microphone.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum MicrophonePattern {
    #[default]
    Omni,
    Subcardioid,
    Cardioid,
    Supercardioid,
    Figure8,
}

/// One microphone. Each microphone becomes one channel of the output, in order.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Microphone {
    /// Position in room coordinates, m.
    pub position_m: [f64; 3],
    /// Directional pattern.
    #[serde(default)]
    pub pattern: MicrophonePattern,
    /// Direction the microphone points in, as a rotation about the vertical
    /// axis from the room's x axis, degrees.
    #[serde(default)]
    pub yaw_deg: f64,
    /// Elevation of the pointing direction above the horizontal, degrees.
    #[serde(default)]
    pub pitch_deg: f64,
}

/// The room.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct RoomConfig {
    /// How much of the room is simulated.
    pub mode: RoomMode,
    /// Room size along x, y and z (height), m.
    pub dimensions_m: [f64; 3],
    /// Material of each surface.
    pub surfaces: SurfaceAssignment,
    /// Materials by name.
    pub materials: BTreeMap<String, Material>,
    /// Extra reflectors inside the room.
    pub panels: Vec<Panel>,
    /// Where the piano stands.
    pub piano: PianoPlacement,
    /// The microphones, one output channel each.
    pub microphones: Vec<Microphone>,
    /// Highest reflection order handled by the image-source method.
    pub image_source_order: u32,
    /// Number of rays traced per source position (per soundboard panel).
    /// Bands whose scattering coefficients differ on some surface need rays
    /// of their own, so this many rays are traced for each set of bands in
    /// which every surface has one scattering coefficient: once if the
    /// scattering does not depend on the band, up to eight times otherwise.
    pub ray_count: u32,
    /// Radius of the sphere around each microphone that collects the rays
    /// arriving by a mirror reflection, m. A larger sphere catches more rays
    /// and gives a smoother reverberant tail, but averages the sound field
    /// over its volume and blurs arrival times by its radius divided by the
    /// speed of sound. It is reduced for a microphone closer than this to a
    /// wall.
    pub receiver_radius_m: f64,
    /// Width of the time bins of the ray-traced energy histogram, seconds.
    pub histogram_bin_s: f64,
    /// Smoothing of the ray-traced energy histogram: the energy arriving a
    /// time `t` after the direct sound is spread over `±tail_smoothing·t`.
    /// This evens out the sampling noise of the rays late in the tail, where
    /// the true envelope is smooth, and leaves the early part alone. 0 turns
    /// it off.
    pub tail_smoothing: f64,
    /// Longest impulse response computed, seconds.
    pub max_length_s: f64,
    /// Rays are dropped and the response is cut once the energy has fallen
    /// this far, dB (negative). For a ray this is relative to the energy it
    /// started with; for the response, to its total energy, in every octave
    /// band.
    pub energy_floor_db: f64,
    /// Whether sound is absorbed by the air it travels through (ISO 9613-1,
    /// from the temperature, humidity and pressure of `[air]`). Turning it
    /// off leaves spreading and the surfaces as the only losses.
    pub air_absorption: bool,
    /// Seed for the ray directions and the reverberation noise.
    pub seed: u64,
}

impl Default for RoomConfig {
    fn default() -> Self {
        let mut materials = BTreeMap::new();
        materials.insert(
            "wood_floor".to_string(),
            Material {
                absorption: [0.15, 0.15, 0.11, 0.10, 0.07, 0.06, 0.07, 0.07],
                scattering: [0.10, 0.10, 0.10, 0.10, 0.10, 0.15, 0.20, 0.20],
            },
        );
        // Plaster on battens, taken a little more absorbent than a bare
        // wall to stand for the furnishing of a room in use. With the floor
        // and the curtain this gives a reverberation time of about 1.2 s at
        // 125 and 250 Hz, 1.1 s at 500 Hz and 1.0 s at 1 and 2 kHz.
        materials.insert(
            "plaster".to_string(),
            Material {
                absorption: [0.14, 0.12, 0.10, 0.08, 0.07, 0.07, 0.08, 0.09],
                scattering: [0.10, 0.10, 0.10, 0.15, 0.20, 0.25, 0.30, 0.30],
            },
        );
        materials.insert(
            "curtain".to_string(),
            Material {
                absorption: [0.05, 0.07, 0.31, 0.49, 0.75, 0.70, 0.60, 0.55],
                scattering: [0.20, 0.30, 0.40, 0.50, 0.60, 0.60, 0.60, 0.60],
            },
        );
        materials.insert(
            "lid".to_string(),
            Material {
                absorption: [0.10, 0.08, 0.06, 0.05, 0.05, 0.05, 0.05, 0.05],
                scattering: [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.10, 0.10],
            },
        );
        RoomConfig {
            mode: RoomMode::Full,
            dimensions_m: [9.0, 7.0, 4.0],
            surfaces: SurfaceAssignment::default(),
            materials,
            panels: Vec::new(),
            piano: PianoPlacement::default(),
            // A spaced pair on the treble (audience) side, pointing at the piano.
            microphones: vec![
                Microphone {
                    position_m: [5.8, 3.3, 1.6],
                    pattern: MicrophonePattern::Cardioid,
                    yaw_deg: 180.0,
                    pitch_deg: -20.0,
                },
                Microphone {
                    position_m: [5.8, 3.7, 1.6],
                    pattern: MicrophonePattern::Cardioid,
                    yaw_deg: 180.0,
                    pitch_deg: -20.0,
                },
            ],
            image_source_order: 10,
            ray_count: 50_000,
            receiver_radius_m: 0.5,
            histogram_bin_s: 0.004,
            tail_smoothing: 0.05,
            max_length_s: 3.0,
            energy_floor_db: -70.0,
            air_absorption: true,
            seed: 3,
        }
    }
}

impl RoomConfig {
    /// Look up a material by name.
    pub fn material(&self, name: &str) -> Result<&Material> {
        self.materials
            .get(name)
            .ok_or_else(|| Error::Config(format!("room: unknown material \"{name}\"")))
    }

    /// Check that the room can be simulated.
    pub fn validate(&self) -> Result<()> {
        let positive = |x: f64| x > 0.0 && x.is_finite();
        if !self.dimensions_m.iter().all(|&d| positive(d)) {
            return Err(Error::Config("room.dimensions_m must be positive".into()));
        }
        for (name, material) in &self.materials {
            let in_range = |values: &[f64]| values.iter().all(|v| (0.0..=1.0).contains(v));
            if !in_range(&material.absorption) || !in_range(&material.scattering) {
                return Err(Error::Config(format!(
                    "room.materials.{name}: coefficients must be between 0 and 1"
                )));
            }
        }
        let s = &self.surfaces;
        for name in [&s.floor, &s.ceiling, &s.x_min, &s.x_max, &s.y_min, &s.y_max] {
            self.material(name)?;
        }
        for (i, panel) in self.panels.iter().enumerate() {
            self.material(&panel.material)?;
            let length = |v: &[f64; 3]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
            let (u, v) = (length(&panel.half_u_m), length(&panel.half_v_m));
            let along: f64 = (0..3).map(|k| panel.half_u_m[k] * panel.half_v_m[k]).sum();
            // The edges must have a length and be within about 6° of
            // perpendicular.
            let perpendicular = along.abs() <= 0.1 * u * v;
            if !positive(u) || !positive(v) || !perpendicular {
                return Err(Error::Config(format!(
                    "room.panels[{i}]: half_u_m and half_v_m must be perpendicular edges \
                     of non-zero length"
                )));
            }
        }
        let inside = |p: &[f64; 3]| (0..3).all(|i| p[i] > 0.0 && p[i] < self.dimensions_m[i]);
        if !inside(&self.piano.position_m) {
            return Err(Error::Config(
                "room.piano.position_m must be inside the room".into(),
            ));
        }
        if self.microphones.is_empty() {
            return Err(Error::Config(
                "room.microphones must list at least one microphone".into(),
            ));
        }
        for (i, mic) in self.microphones.iter().enumerate() {
            if !inside(&mic.position_m) {
                return Err(Error::Config(format!(
                    "room.microphones[{i}].position_m must be inside the room"
                )));
            }
        }
        if !positive(self.histogram_bin_s) || !positive(self.max_length_s) {
            return Err(Error::Config(
                "room: histogram_bin_s and max_length_s must be positive".into(),
            ));
        }
        if !(0.0..=0.5).contains(&self.tail_smoothing) {
            return Err(Error::Config(
                "room.tail_smoothing must be between 0 and 0.5".into(),
            ));
        }
        if !positive(-self.energy_floor_db) {
            return Err(Error::Config(
                "room.energy_floor_db must be negative".into(),
            ));
        }
        if self.mode == RoomMode::Full && self.ray_count == 0 {
            return Err(Error::Config(
                "room.ray_count must be at least 1 for mode = \"full\"".into(),
            ));
        }
        if !positive(self.receiver_radius_m) {
            return Err(Error::Config(
                "room.receiver_radius_m must be positive".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rejected(change: impl FnOnce(&mut RoomConfig)) -> bool {
        let mut room = RoomConfig::default();
        change(&mut room);
        room.validate().is_err()
    }

    #[test]
    fn default_room_is_valid() {
        RoomConfig::default().validate().unwrap();
    }

    #[test]
    fn panels_must_be_rectangles_of_a_known_material() {
        let panel = |half_u_m, half_v_m, material: &str| Panel {
            center_m: [4.0, 3.0, 2.0],
            half_u_m,
            half_v_m,
            material: material.into(),
        };
        let x = [1.0, 0.0, 0.0];
        assert!(!rejected(|room| room.panels.push(panel(
            x,
            [0.0, 0.5, 0.2],
            "lid"
        ))));
        // Slightly off perpendicular is accepted and squared up later.
        assert!(!rejected(|room| room.panels.push(panel(
            x,
            [0.02, 0.5, 0.0],
            "lid"
        ))));
        assert!(rejected(|room| room.panels.push(panel(
            x,
            [0.5, 0.5, 0.0],
            "lid"
        ))));
        assert!(rejected(|room| room.panels.push(panel(x, [0.0; 3], "lid"))));
        assert!(rejected(|room| room.panels.push(panel([0.0; 3], x, "lid"))));
        assert!(rejected(|room| room.panels.push(panel(
            x,
            [0.0, 0.5, 0.0],
            "glass"
        ))));
    }

    #[test]
    fn numerical_settings_are_checked() {
        assert!(rejected(|room| room.ray_count = 0));
        assert!(!rejected(|room| {
            room.ray_count = 0;
            room.mode = RoomMode::ImageSource;
        }));
        assert!(rejected(|room| room.receiver_radius_m = 0.0));
        assert!(rejected(|room| room.receiver_radius_m = f64::NAN));
        assert!(rejected(|room| room.tail_smoothing = -0.1));
        assert!(rejected(|room| room.tail_smoothing = 0.6));
        assert!(!rejected(|room| room.tail_smoothing = 0.0));
        assert!(rejected(|room| room.histogram_bin_s = 0.0));
        assert!(rejected(|room| room.max_length_s = f64::INFINITY));
        assert!(rejected(|room| room.energy_floor_db = 0.0));
        assert!(rejected(|room| room.energy_floor_db = f64::NAN));
        assert!(rejected(|room| room.dimensions_m[1] = 0.0));
        assert!(rejected(|room| room.microphones.clear()));
        assert!(rejected(|room| room.microphones[0].position_m[2] = 4.5));
        assert!(rejected(|room| room.surfaces.floor = "marble".into()));
        assert!(rejected(|room| {
            room.materials.get_mut("lid").unwrap().absorption[3] = 1.2;
        }));
    }

    #[test]
    fn new_fields_are_read_from_toml() {
        let config = crate::Config::from_toml_str(
            r#"
            [room]
            receiver_radius_m = 0.3
            tail_smoothing = 0.0
            air_absorption = false

            [[room.panels]]
            center_m = [4.0, 3.5, 1.6]
            half_u_m = [0.8, 0.0, 0.0]
            half_v_m = [0.0, 0.6, 0.3]
            material = "lid"
            "#,
        )
        .unwrap();
        assert_eq!(config.room.receiver_radius_m, 0.3);
        assert_eq!(config.room.tail_smoothing, 0.0);
        assert!(!config.room.air_absorption);
        assert_eq!(config.room.panels.len(), 1);
        assert_eq!(config.room.ray_count, RoomConfig::default().ray_count);
    }
}
