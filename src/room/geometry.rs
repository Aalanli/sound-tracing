//! The scene in room coordinates: the box and its surfaces, reflector panels,
//! microphones and the sources grouped by position.
//!
//! The room is the box `[0, x] × [0, y] × [0, z]`. Its six walls are numbered
//! `2·axis + side` with side 0 at coordinate 0 and side 1 at the far end, so
//! 0 and 1 are the walls at x = 0 and x = size, 2 and 3 the walls at y = 0 and
//! y = size, 4 the floor and 5 the ceiling.

use crate::config::{BAND_COUNT, Config, Material, MicrophonePattern};
use crate::error::{Error, Result};
use crate::stage::SourceDescriptor;

use super::air;

/// A point or direction in room coordinates.
pub(crate) type Vec3 = [f64; 3];

#[inline]
pub(crate) fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn scale(a: Vec3, factor: f64) -> Vec3 {
    [a[0] * factor, a[1] * factor, a[2] * factor]
}

#[inline]
pub(crate) fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

/// The unit vector along `a`, or `None` for a vector without a direction.
pub(crate) fn normalized(a: Vec3) -> Option<Vec3> {
    let length = norm(a);
    (length.is_finite() && length > 1e-12).then(|| scale(a, 1.0 / length))
}

/// Acoustic properties of one surface per octave band.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Surface {
    /// Fraction of incident energy absorbed.
    pub absorption: [f64; BAND_COUNT],
    /// Fraction of reflected energy scattered diffusely.
    pub scattering: [f64; BAND_COUNT],
}

impl From<&Material> for Surface {
    fn from(material: &Material) -> Self {
        Surface {
            absorption: material.absorption,
            scattering: material.scattering,
        }
    }
}

/// A two-sided rectangular reflector.
#[derive(Clone, Debug)]
pub(crate) struct PanelGeometry {
    pub center: Vec3,
    /// Unit vector along the first edge.
    pub u: Vec3,
    /// Unit vector along the second edge, perpendicular to `u`.
    pub v: Vec3,
    /// Unit normal `u × v`.
    pub normal: Vec3,
    /// Half-lengths of the two edges, m.
    pub half_u: f64,
    pub half_v: f64,
    pub surface: Surface,
}

impl PanelGeometry {
    /// Distance along the ray `origin + t·direction` at which it meets the
    /// panel, if that happens for `MIN_PANEL_DISTANCE < t < limit`.
    #[inline]
    pub fn hit(&self, origin: Vec3, direction: Vec3, limit: f64) -> Option<f64> {
        let approach = dot(direction, self.normal);
        if approach.abs() < 1e-12 {
            return None;
        }
        let t = dot(sub(self.center, origin), self.normal) / approach;
        if !(t > MIN_PANEL_DISTANCE && t < limit) {
            return None;
        }
        let local = sub(add(origin, scale(direction, t)), self.center);
        (dot(local, self.u).abs() <= self.half_u && dot(local, self.v).abs() <= self.half_v)
            .then_some(t)
    }
}

/// Hits closer than this to the ray origin are ignored, m, so that a ray
/// leaving a panel does not meet the same panel again through rounding.
const MIN_PANEL_DISTANCE: f64 = 1e-7;

/// A microphone with a first-order pattern `a + (1 − a)·cos θ`.
#[derive(Clone, Debug)]
pub(crate) struct MicrophoneGeometry {
    pub position: Vec3,
    /// Unit vector the microphone points along.
    pub axis: Vec3,
    /// The omnidirectional share `a` of the pattern.
    pub omni_share: f64,
}

impl MicrophoneGeometry {
    /// Pressure sensitivity for sound arriving from the direction
    /// `toward_source` (unit vector from the microphone to where the sound
    /// comes from). Negative in the rear lobe of the tighter patterns.
    #[inline]
    pub fn gain(&self, toward_source: Vec3) -> f64 {
        self.omni_share + (1.0 - self.omni_share) * dot(self.axis, toward_source)
    }
}

/// The omnidirectional share `a` of each pattern `a + (1 − a)·cos θ`.
pub(crate) fn omni_share(pattern: MicrophonePattern) -> f64 {
    match pattern {
        MicrophonePattern::Omni => 1.0,
        MicrophonePattern::Subcardioid => 0.7,
        MicrophonePattern::Cardioid => 0.5,
        // (√3 − 1)/2: the first-order pattern with the highest front-to-back
        // energy ratio.
        MicrophonePattern::Supercardioid => 0.366,
        MicrophonePattern::Figure8 => 0.0,
    }
}

/// The sources of one soundboard panel: one position, several directions.
#[derive(Clone, Debug)]
pub(crate) struct SourceGroup {
    /// The panel number the sources carry.
    pub panel: usize,
    /// Common position in room coordinates.
    pub position: Vec3,
    /// `(index into the source list, unit direction in room coordinates)`.
    pub members: Vec<(usize, Vec3)>,
}

impl SourceGroup {
    /// Which member a sound path leaving in `direction` belongs to: the one
    /// whose own direction has the largest dot product with it. Returns the
    /// position in `members`; ties go to the earlier member.
    #[inline]
    pub fn select(&self, direction: Vec3) -> usize {
        let mut best = 0;
        let mut best_cos = f64::NEG_INFINITY;
        for (i, (_, member_direction)) in self.members.iter().enumerate() {
            let cos = dot(*member_direction, direction);
            if cos > best_cos {
                best_cos = cos;
                best = i;
            }
        }
        best
    }
}

/// Everything the acoustic simulation needs, in room coordinates.
#[derive(Clone, Debug)]
pub(crate) struct Scene {
    /// Room size along x, y and z, m.
    pub size: Vec3,
    /// The six walls, see the module documentation for the numbering.
    pub walls: [Surface; 6],
    pub panels: Vec<PanelGeometry>,
    pub microphones: Vec<MicrophoneGeometry>,
    pub groups: Vec<SourceGroup>,
    /// Speed of sound, m/s.
    pub sound_speed: f64,
    /// Attenuation of sound in air per band, dB per metre.
    pub air_db_per_m: [f64; BAND_COUNT],
}

/// Sources of one panel must coincide to within this distance, m.
const SAME_POSITION_TOLERANCE: f64 = 1e-6;
/// A microphone must be at least this far from every source, m.
const MIN_SOURCE_DISTANCE: f64 = 1e-3;

impl Scene {
    /// Place the sources in the room and collect surfaces and microphones.
    pub fn new(config: &Config, sources: &[SourceDescriptor]) -> Result<Scene> {
        let room = &config.room;
        room.validate()?;
        config.air.validate()?;
        let size = room.dimensions_m;

        let surface = |name: &str| room.material(name).map(Surface::from);
        let names = &room.surfaces;
        let walls = [
            surface(&names.x_min)?,
            surface(&names.x_max)?,
            surface(&names.y_min)?,
            surface(&names.y_max)?,
            surface(&names.floor)?,
            surface(&names.ceiling)?,
        ];

        let mut panels = Vec::with_capacity(room.panels.len());
        for (i, panel) in room.panels.iter().enumerate() {
            let degenerate = || {
                Error::Config(format!(
                    "room.panels[{i}]: the two edges must span a rectangle"
                ))
            };
            let half_u = norm(panel.half_u_m);
            let u = normalized(panel.half_u_m).ok_or_else(degenerate)?;
            // Keep the part of the second edge that is perpendicular to the
            // first, so that the panel is a true rectangle.
            let v_raw = sub(panel.half_v_m, scale(u, dot(panel.half_v_m, u)));
            let half_v = norm(v_raw);
            let v = normalized(v_raw).ok_or_else(degenerate)?;
            panels.push(PanelGeometry {
                center: panel.center_m,
                u,
                v,
                normal: cross(u, v),
                half_u,
                half_v,
                surface: surface(&panel.material)?,
            });
        }

        let microphones: Vec<MicrophoneGeometry> = room
            .microphones
            .iter()
            .map(|mic| {
                let yaw = mic.yaw_deg.to_radians();
                let pitch = mic.pitch_deg.to_radians();
                MicrophoneGeometry {
                    position: mic.position_m,
                    axis: [
                        pitch.cos() * yaw.cos(),
                        pitch.cos() * yaw.sin(),
                        pitch.sin(),
                    ],
                    omni_share: omni_share(mic.pattern),
                }
            })
            .collect();

        // Instrument frame to room frame: rotate about the vertical axis,
        // then translate.
        let yaw = room.piano.yaw_deg.to_radians();
        let (sin, cos) = yaw.sin_cos();
        let rotate = |p: [f64; 3]| [cos * p[0] - sin * p[1], sin * p[0] + cos * p[1], p[2]];

        let mut groups: Vec<SourceGroup> = Vec::new();
        for (index, source) in sources.iter().enumerate() {
            let position = add(rotate(source.position), room.piano.position_m);
            if position.iter().any(|x| !x.is_finite()) {
                return Err(Error::Simulation(format!(
                    "room: source {index} has a non-finite position"
                )));
            }
            let direction = normalized(rotate(source.direction)).ok_or_else(|| {
                Error::Simulation(format!("room: source {index} has no direction"))
            })?;
            match groups.iter_mut().find(|g| g.panel == source.panel) {
                Some(group) => {
                    if norm(sub(group.position, position)) > SAME_POSITION_TOLERANCE {
                        return Err(Error::Simulation(format!(
                            "room: the sources of panel {} do not share one position",
                            source.panel
                        )));
                    }
                    group.members.push((index, direction));
                }
                None => {
                    if (0..3).any(|i| !(position[i] > 0.0 && position[i] < size[i])) {
                        return Err(Error::Config(format!(
                            "room: with room.piano as given, the sources of panel {} at \
                             ({:.3}, {:.3}, {:.3}) m lie outside the room",
                            source.panel, position[0], position[1], position[2]
                        )));
                    }
                    groups.push(SourceGroup {
                        panel: source.panel,
                        position,
                        members: vec![(index, direction)],
                    });
                }
            }
        }

        for (m, mic) in microphones.iter().enumerate() {
            for group in &groups {
                if norm(sub(mic.position, group.position)) < MIN_SOURCE_DISTANCE {
                    return Err(Error::Config(format!(
                        "room.microphones[{m}] coincides with the sources of panel {}",
                        group.panel
                    )));
                }
            }
        }

        let air_db_per_m = if room.air_absorption {
            air::band_attenuation_db_per_m(&config.air)
        } else {
            [0.0; BAND_COUNT]
        };

        Ok(Scene {
            size,
            walls,
            panels,
            microphones,
            groups,
            sound_speed: config.air.sound_speed(),
            air_db_per_m,
        })
    }

    /// The wall through which a ray starting inside the room leaves it:
    /// distance along the ray and wall number.
    #[inline]
    pub fn exit_wall(&self, origin: Vec3, direction: Vec3) -> (f64, usize) {
        let mut nearest = f64::INFINITY;
        let mut wall = 0;
        for axis in 0..3 {
            let d = direction[axis];
            let (t, candidate) = if d > 0.0 {
                ((self.size[axis] - origin[axis]) / d, 2 * axis + 1)
            } else if d < 0.0 {
                (-origin[axis] / d, 2 * axis)
            } else {
                continue;
            };
            if t < nearest {
                nearest = t;
                wall = candidate;
            }
        }
        (nearest.max(0.0), wall)
    }

    /// Unit normal of a wall, pointing into the room.
    #[inline]
    pub fn wall_normal(wall: usize) -> Vec3 {
        let mut normal = [0.0; 3];
        normal[wall / 2] = if wall.is_multiple_of(2) { 1.0 } else { -1.0 };
        normal
    }

    /// Whether a panel other than `skip` blocks the straight line from
    /// `from` to `to`.
    #[inline]
    pub fn occluded(&self, from: Vec3, to: Vec3, skip: Option<usize>) -> bool {
        if self.panels.is_empty() {
            return false;
        }
        let delta = sub(to, from);
        let distance = norm(delta);
        if distance < 1e-9 {
            return false;
        }
        let direction = scale(delta, 1.0 / distance);
        self.panels
            .iter()
            .enumerate()
            .any(|(i, panel)| Some(i) != skip && panel.hit(from, direction, distance).is_some())
    }

    /// Volume of the room, m³.
    #[cfg(test)]
    pub fn volume(&self) -> f64 {
        self.size[0] * self.size[1] * self.size[2]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Panel;

    fn source(panel: usize, position: [f64; 3], direction: [f64; 3]) -> SourceDescriptor {
        SourceDescriptor {
            panel,
            position,
            direction,
        }
    }

    #[test]
    fn sources_are_rotated_then_translated() {
        let mut config = Config::default();
        config.room.piano.position_m = [4.0, 3.0, 1.0];
        config.room.piano.yaw_deg = 90.0;
        let scene = Scene::new(
            &config,
            &[
                source(0, [0.5, 0.0, 0.1], [1.0, 0.0, 0.0]),
                source(0, [0.5, 0.0, 0.1], [0.0, 0.0, 2.0]),
            ],
        )
        .unwrap();
        assert_eq!(scene.groups.len(), 1);
        let group = &scene.groups[0];
        // The instrument's x axis points along the room's y axis after a
        // quarter turn about the vertical.
        for (got, want) in group.position.iter().zip([4.0, 3.5, 1.1]) {
            assert!((got - want).abs() < 1e-12);
        }
        for (got, want) in group.members[0].1.iter().zip([0.0, 1.0, 0.0]) {
            assert!((got - want).abs() < 1e-12);
        }
        // Directions are normalized; the vertical is unchanged by the yaw.
        for (got, want) in group.members[1].1.iter().zip([0.0, 0.0, 1.0]) {
            assert!((got - want).abs() < 1e-12);
        }
    }

    #[test]
    fn sources_are_grouped_by_panel() {
        let config = Config::default();
        let scene = Scene::new(
            &config,
            &[
                source(7, [0.3, 0.0, 0.0], [0.0, 0.0, 1.0]),
                source(2, [-0.3, 0.0, 0.0], [0.0, 0.0, 1.0]),
                source(7, [0.3, 0.0, 0.0], [0.0, 0.0, -1.0]),
            ],
        )
        .unwrap();
        assert_eq!(scene.groups.len(), 2);
        assert_eq!(scene.groups[0].panel, 7);
        let members: Vec<usize> = scene.groups[0].members.iter().map(|m| m.0).collect();
        assert_eq!(members, vec![0, 2]);
        assert_eq!(scene.groups[1].members[0].0, 1);
        assert_eq!(scene.groups[0].select([0.1, 0.2, -0.5]), 1);
        assert_eq!(scene.groups[0].select([0.1, 0.2, 0.5]), 0);
    }

    #[test]
    fn malformed_sources_are_rejected() {
        let config = Config::default();
        let up = [0.0, 0.0, 1.0];
        // One panel, two positions.
        assert!(
            Scene::new(
                &config,
                &[source(0, [0.0; 3], up), source(0, [0.1, 0.0, 0.0], up)]
            )
            .is_err()
        );
        // No direction.
        assert!(Scene::new(&config, &[source(0, [0.0; 3], [0.0; 3])]).is_err());
        // Outside the room.
        assert!(Scene::new(&config, &[source(0, [50.0, 0.0, 0.0], up)]).is_err());
        // On top of a microphone.
        let mut config = Config::default();
        config.room.microphones[0].position_m = config.room.piano.position_m;
        assert!(Scene::new(&config, &[source(0, [0.0; 3], up)]).is_err());
    }

    #[test]
    fn microphone_patterns() {
        let mut config = Config::default();
        config.room.microphones[0].yaw_deg = 90.0;
        config.room.microphones[0].pitch_deg = 0.0;
        config.room.microphones[0].pattern = MicrophonePattern::Cardioid;
        config.room.microphones[1].pattern = MicrophonePattern::Figure8;
        config.room.microphones[1].yaw_deg = 0.0;
        config.room.microphones[1].pitch_deg = 90.0;
        let scene = Scene::new(&config, &[]).unwrap();
        let cardioid = &scene.microphones[0];
        assert!((cardioid.gain([0.0, 1.0, 0.0]) - 1.0).abs() < 1e-12);
        assert!((cardioid.gain([1.0, 0.0, 0.0]) - 0.5).abs() < 1e-12);
        assert!(cardioid.gain([0.0, -1.0, 0.0]).abs() < 1e-12);
        let figure8 = &scene.microphones[1];
        assert!((figure8.gain([0.0, 0.0, 1.0]) - 1.0).abs() < 1e-12);
        assert!((figure8.gain([0.0, 0.0, -1.0]) + 1.0).abs() < 1e-12);
        assert!(figure8.gain([1.0, 0.0, 0.0]).abs() < 1e-12);
    }

    #[test]
    fn rays_leave_through_the_right_wall() {
        let mut config = Config::default();
        config.room.dimensions_m = [4.0, 3.0, 2.0];
        config.room.piano.position_m = [1.0, 1.0, 1.0];
        config.room.microphones.truncate(1);
        config.room.microphones[0].position_m = [2.0, 2.0, 1.0];
        let scene = Scene::new(&config, &[]).unwrap();
        let origin = [1.0, 1.0, 0.5];
        let (t, wall) = scene.exit_wall(origin, [1.0, 0.0, 0.0]);
        assert!((t - 3.0).abs() < 1e-12);
        assert_eq!(wall, 1);
        let (t, wall) = scene.exit_wall(origin, [0.0, 0.0, -1.0]);
        assert!((t - 0.5).abs() < 1e-12);
        assert_eq!(wall, 4);
        let diagonal = normalized([-1.0, -1.0, 0.0]).unwrap();
        let (t, _) = scene.exit_wall(origin, diagonal);
        assert!((t - 2f64.sqrt()).abs() < 1e-12);
        assert_eq!(Scene::wall_normal(4), [0.0, 0.0, 1.0]);
        assert_eq!(Scene::wall_normal(1), [-1.0, 0.0, 0.0]);
    }

    #[test]
    fn panels_are_hit_inside_their_outline_only() {
        let mut config = Config::default();
        config.room.panels.push(Panel {
            center_m: [3.0, 3.0, 2.0],
            half_u_m: [0.0, 1.0, 0.0],
            // Not quite perpendicular: the component along the first edge is
            // dropped.
            half_v_m: [0.0, 0.02, 0.5],
            material: "lid".into(),
        });
        let scene = Scene::new(&config, &[]).unwrap();
        let panel = &scene.panels[0];
        assert!((panel.half_v - 0.5).abs() < 1e-12);
        assert!((panel.normal[0].abs() - 1.0).abs() < 1e-12);
        let x = [1.0, 0.0, 0.0];
        let t = panel.hit([1.0, 3.5, 2.2], x, 100.0).unwrap();
        assert!((t - 2.0).abs() < 1e-12);
        // From the other side.
        assert!(
            panel
                .hit([5.0, 3.5, 2.2], [-1.0, 0.0, 0.0], 100.0)
                .is_some()
        );
        // Past the edge, beyond the limit, and moving away.
        assert!(panel.hit([1.0, 4.5, 2.2], x, 100.0).is_none());
        assert!(panel.hit([1.0, 3.5, 2.2], x, 1.5).is_none());
        assert!(panel.hit([4.0, 3.5, 2.2], x, 100.0).is_none());
        assert!(scene.occluded([1.0, 3.0, 2.0], [5.0, 3.0, 2.0], None));
        assert!(!scene.occluded([1.0, 3.0, 2.0], [5.0, 3.0, 2.0], Some(0)));
        assert!(!scene.occluded([1.0, 3.0, 3.0], [5.0, 3.0, 3.0], None));
    }
}
