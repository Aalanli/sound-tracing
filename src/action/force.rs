//! The force on one channel as a function of time.
//!
//! A channel's windows are runs of samples. Inside a run the force is
//! interpolated linearly, between runs it is zero. [`ForceTrack`] evaluates
//! that function with a cursor, so that the simulation loops, which ask for
//! non-decreasing times, pay a constant cost per query.

use crate::input::ForceSample;

/// The windows of one channel in time order.
#[derive(Clone, Debug)]
pub struct ForceTrack<'a> {
    /// Non-empty runs of samples, sorted by time, not overlapping.
    runs: Vec<&'a [ForceSample]>,
    /// Index of the first run that does not end before the last query.
    run: usize,
    /// Index of the segment of that run the last query fell into.
    segment: usize,
}

impl<'a> ForceTrack<'a> {
    /// A track over the given runs, which must be sorted by start time and
    /// must not overlap. Empty runs are dropped.
    pub fn new(runs: impl IntoIterator<Item = &'a [ForceSample]>) -> Self {
        ForceTrack {
            runs: runs.into_iter().filter(|run| !run.is_empty()).collect(),
            run: 0,
            segment: 0,
        }
    }

    /// A track over a single run of samples.
    pub fn single(samples: &'a [ForceSample]) -> Self {
        Self::new([samples])
    }

    /// Time of the first sample, if there is one.
    pub fn start(&self) -> Option<f64> {
        self.runs.first().map(|run| run[0].t)
    }

    /// Time of the last sample, if there is one.
    pub fn end(&self) -> Option<f64> {
        self.runs.last().map(|run| run[run.len() - 1].t)
    }

    /// Move the cursor back to the beginning.
    pub fn rewind(&mut self) {
        self.run = 0;
        self.segment = 0;
    }

    /// Force at time `t`. Queries must come in non-decreasing order of time
    /// (call [`rewind`](Self::rewind) to start over).
    pub fn force_at(&mut self, t: f64) -> f64 {
        while let Some(run) = self.runs.get(self.run) {
            if t > run[run.len() - 1].t {
                self.run += 1;
                self.segment = 0;
            } else {
                break;
            }
        }
        let Some(run) = self.runs.get(self.run) else {
            return 0.0;
        };
        if t < run[0].t {
            return 0.0;
        }
        while self.segment + 1 < run.len() && run[self.segment + 1].t <= t {
            self.segment += 1;
        }
        let a = run[self.segment];
        let Some(b) = run.get(self.segment + 1) else {
            return a.force as f64;
        };
        let (fa, fb) = (a.force as f64, b.force as f64);
        fa + (fb - fa) * (t - a.t) / (b.t - a.t)
    }

    /// The earliest time at or after `t` from which the force may lie outside
    /// `[lo, hi]`, or `None` when it stays inside for good.
    ///
    /// The answer is conservative: the force is guaranteed to be inside the
    /// band at every time in `[t, answer)`, and the answer is the start of a
    /// linear segment that has an end outside the band (or the end of a run,
    /// when zero lies outside the band). A body that cannot move while the
    /// force is inside the band can therefore skip straight to the answer.
    pub fn next_exit(&mut self, t: f64, lo: f64, hi: f64) -> Option<f64> {
        // Synchronize the cursor with `t`.
        self.force_at(t);
        let inside = |force: f32| {
            let force = force as f64;
            force >= lo && force <= hi
        };
        let zero_inside = lo <= 0.0 && hi >= 0.0;
        let mut time = t;
        let mut segment = self.segment;
        for run in &self.runs[self.run.min(self.runs.len())..] {
            if time < run[0].t {
                // In the gap before this run the force is zero.
                if !zero_inside {
                    return Some(time);
                }
                time = run[0].t;
            }
            if run.len() == 1 {
                if !inside(run[0].force) {
                    return Some(time);
                }
            } else {
                for pair in run[segment..].windows(2) {
                    if !inside(pair[0].force) || !inside(pair[1].force) {
                        return Some(time.max(pair[0].t));
                    }
                }
            }
            time = time.max(run[run.len() - 1].t);
            segment = 0;
        }
        // After the last run the force is zero for good.
        if zero_inside { None } else { Some(time) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{Channel, PressWindow};

    fn window(samples: &[(f64, f32)]) -> PressWindow {
        PressWindow::new(Channel::Key(60), samples)
    }

    #[test]
    fn matches_the_window_definition() {
        let a = window(&[(1.0, 0.0), (1.004, 6.0), (1.035, 6.0), (1.045, 1.0)]);
        let b = window(&[(1.045, 1.0), (2.5, 1.0), (2.52, 0.0)]);
        let c = window(&[(3.0, 2.0), (3.5, 4.0)]);
        let mut track = ForceTrack::new([&a.samples[..], &b.samples[..], &c.samples[..]]);
        for i in 0..4000 {
            let t = 0.9 + i as f64 * 0.001;
            let expected = [&a, &b, &c]
                .iter()
                .find(|w| t >= w.start() && t <= w.end())
                .map_or(0.0, |w| w.force_at(t));
            assert_eq!(track.force_at(t), expected, "t = {t}");
        }
        assert_eq!(track.start(), Some(1.0));
        assert_eq!(track.end(), Some(3.5));
    }

    #[test]
    fn next_exit_finds_the_segment_that_leaves_the_band() {
        let a = window(&[(1.0, 0.0), (1.1, 1.0), (2.0, 1.0), (2.1, 0.0)]);
        let b = window(&[(3.0, 0.3), (4.0, 0.3)]);
        let mut track = ForceTrack::new([&a.samples[..], &b.samples[..]]);
        // Resting key: nothing happens until the force may exceed 0.5 N,
        // which is the segment starting at 1.0.
        assert_eq!(track.next_exit(0.0, f64::NEG_INFINITY, 0.5), Some(1.0));
        // Held key (band around 1 N): the release segment starts at 2.0.
        assert_eq!(track.next_exit(1.5, 0.8, 1.2), Some(2.0));
        // Asking from inside the offending segment returns the query time.
        assert_eq!(track.next_exit(2.05, 0.8, 1.2), Some(2.05));
        // A band that excludes zero is left when the run ends.
        track.rewind();
        let mut held = ForceTrack::single(&b.samples);
        assert_eq!(held.next_exit(3.5, 0.2, 0.4), Some(4.0));
        // A band that contains everything that follows is never left.
        assert_eq!(track.next_exit(2.2, f64::NEG_INFINITY, 0.5), None);
    }
}
