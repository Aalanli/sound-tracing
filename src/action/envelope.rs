//! Sparse envelopes: thinning a densely sampled control signal to a few
//! breakpoints, and combining envelopes.

use crate::curve::Envelope;

/// Thins a stream of samples to the breakpoints of a piecewise-linear
/// envelope that stays close to every sample ("swinging door" compression).
///
/// From the last breakpoint a cone of slopes is kept that passes within the
/// tolerance of every sample seen since. When a new sample empties the cone,
/// the sample before it becomes a breakpoint. The envelope then deviates
/// from the samples by at most twice the tolerance, and a straight ramp
/// costs two breakpoints.
///
/// Holds are kept exactly: where consecutive samples are equal, the hold
/// starts and ends with a breakpoint of that value. A damper that is fully
/// up or down, or a pedal against a stop, is therefore reported as exactly
/// 1 or 0 and not as a value within the tolerance of it.
#[derive(Clone, Debug)]
pub struct SparseEncoder {
    tolerance: f64,
    envelope: Envelope,
    /// The last breakpoint.
    anchor: (f64, f64),
    /// The latest sample, when it is not a breakpoint.
    pending: Option<(f64, f64)>,
    /// Slopes from the anchor that fit every sample since.
    slopes: (f64, f64),
}

impl SparseEncoder {
    /// An encoder whose output stays within `2 · tolerance` of its input.
    pub fn new(tolerance: f64) -> Self {
        SparseEncoder {
            tolerance,
            envelope: Envelope::default(),
            anchor: (0.0, 0.0),
            pending: None,
            slopes: (f64::NEG_INFINITY, f64::INFINITY),
        }
    }

    /// Slopes from the anchor that pass within the tolerance of a sample.
    fn cone(&self, time: f64, value: f64) -> (f64, f64) {
        let span = time - self.anchor.0;
        (
            (value - self.tolerance - self.anchor.1) / span,
            (value + self.tolerance - self.anchor.1) / span,
        )
    }

    /// Make the pending sample a breakpoint.
    fn commit(&mut self, sample: (f64, f64)) {
        self.envelope.push(sample.0, sample.1);
        self.anchor = sample;
        self.pending = None;
        self.slopes = (f64::NEG_INFINITY, f64::INFINITY);
    }

    /// Add a sample. Times must not decrease; a sample at the time of the
    /// last breakpoint is ignored.
    pub fn push(&mut self, time: f64, value: f64) {
        if self.envelope.is_empty() {
            self.commit((time, value));
            return;
        }
        if time <= self.anchor.0 {
            return;
        }
        if let Some(previous) = self.pending.filter(|previous| previous.0 < time) {
            let hold_begins = previous.1 == value && previous.1 != self.anchor.1;
            let hold_ends = previous.1 == self.anchor.1 && previous.1 != value;
            if hold_begins || hold_ends {
                self.commit(previous);
            }
        }
        let (lo, hi) = self.cone(time, value);
        let slopes = (self.slopes.0.max(lo), self.slopes.1.min(hi));
        match self.pending {
            Some(previous) if slopes.0 > slopes.1 && previous.0 < time => {
                self.commit(previous);
                self.slopes = self.cone(time, value);
            }
            _ => self.slopes = slopes,
        }
        self.pending = Some((time, value));
    }

    /// The envelope of everything pushed so far.
    pub fn finish(mut self) -> Envelope {
        if let Some((time, value)) = self.pending {
            // A trailing hold needs no breakpoint: the envelope keeps its
            // last value.
            if value != self.anchor.1 {
                self.envelope.push(time, value);
            }
        }
        self.envelope
    }
}

/// Remove breakpoints that lie on the straight line between their
/// neighbours, and a constant head or tail.
pub fn simplify(envelope: &Envelope) -> Envelope {
    const FLAT: f64 = 1.0e-12;
    let mut out = Envelope::default();
    let n = envelope.len();
    for i in 0..n {
        let (t, v) = (envelope.times[i], envelope.values[i]);
        if let (Some(&t0), Some(&v0), true) = (out.times.last(), out.values.last(), i + 1 < n) {
            let (t1, v1) = (envelope.times[i + 1], envelope.values[i + 1]);
            if t1 > t0 && t > t0 && t < t1 {
                let on_line = v0 + (v1 - v0) * (t - t0) / (t1 - t0);
                if (on_line - v).abs() <= FLAT {
                    continue;
                }
            }
        }
        out.push(t, v);
    }
    // The envelope holds its end values, so repeated values at either end
    // carry no information.
    while out.len() >= 2 && (out.values[out.len() - 1] - out.values[out.len() - 2]).abs() <= FLAT {
        out.times.pop();
        out.values.pop();
    }
    let head = out
        .values
        .windows(2)
        .take_while(|pair| (pair[1] - pair[0]).abs() <= FLAT)
        .count();
    out.times.drain(..head);
    out.values.drain(..head);
    if out.values == [0.0] {
        // Zero everywhere is the empty envelope.
        return Envelope::default();
    }
    out
}

/// The pointwise maximum of two envelopes whose breakpoint times strictly
/// increase. The result has a breakpoint wherever either input has one and
/// wherever the two cross, minus those [`simplify`] finds redundant.
pub fn maximum(a: &Envelope, b: &Envelope) -> Envelope {
    let never_negative = |e: &Envelope| e.values.iter().all(|&v| v >= 0.0);
    if a.is_empty() || (a.max_value() <= 0.0 && never_negative(b)) {
        return simplify(b);
    }
    if b.is_empty() || (b.max_value() <= 0.0 && never_negative(a)) {
        return simplify(a);
    }
    let mut out = Envelope::default();
    let (mut i, mut j) = (0, 0);
    let mut previous: Option<(f64, f64, f64)> = None;
    while i < a.len() || j < b.len() {
        let ta = a.times.get(i).copied().unwrap_or(f64::INFINITY);
        let tb = b.times.get(j).copied().unwrap_or(f64::INFINITY);
        let t = ta.min(tb);
        if ta <= t {
            i += 1;
        }
        if tb <= t {
            j += 1;
        }
        let (va, vb) = (a.value_at(t), b.value_at(t));
        if let Some((t0, va0, vb0)) = previous {
            // Both are straight between consecutive breakpoint times, so
            // they cross at most once in between.
            let (d0, d1) = (va0 - vb0, va - vb);
            if d0 * d1 < 0.0 {
                let s = d0 / (d0 - d1);
                let cross = t0 + s * (t - t0);
                if cross > t0 && cross < t {
                    out.push(cross, va0 + s * (va - va0));
                }
            }
        }
        out.push(t, va.max(vb));
        previous = Some((t, va, vb));
    }
    simplify(&out)
}

/// An envelope that is 1 during the given `(from, to)` intervals and 0
/// elsewhere, with edges of length `edge`. The intervals must be sorted and
/// must not overlap; `to = None` means for good. Intervals shorter than the
/// edge, or closer together than it, are stretched just enough to keep the
/// breakpoint times increasing.
pub fn gate(intervals: &[(f64, Option<f64>)], edge: f64) -> Envelope {
    let mut out = Envelope::default();
    let mut push = |time: f64, value: f64| {
        let time = match out.times.last() {
            Some(&last) if time <= last => last + 1.0e-3 * edge,
            _ => time,
        };
        out.push(time, value);
    };
    for &(from, to) in intervals {
        push(from, 0.0);
        push(from + edge, 1.0);
        if let Some(to) = to {
            push(to, 1.0);
            push(to + edge, 0.0);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn envelope(points: &[(f64, f64)]) -> Envelope {
        let mut e = Envelope::default();
        for &(t, v) in points {
            e.push(t, v);
        }
        e
    }

    #[test]
    fn encoder_keeps_ramps_and_holds_sparse() {
        // 0 for a second, a ramp to 1 over 20 ms, a hold of ten seconds, and
        // a smooth fall, sampled at 10 kHz.
        let signal = |t: f64| {
            if t < 1.0 {
                0.0
            } else if t < 1.02 {
                (t - 1.0) / 0.02
            } else if t < 11.0 {
                1.0
            } else {
                (-(t - 11.0) / 0.05).exp()
            }
        };
        let tolerance = 0.005;
        let mut encoder = SparseEncoder::new(tolerance);
        let count = 120_000;
        for n in 0..=count {
            let t = n as f64 * 1.0e-4;
            encoder.push(t, signal(t));
        }
        let sparse = encoder.finish();
        assert!(sparse.len() < 40, "{} breakpoints", sparse.len());
        for n in 0..=count {
            let t = n as f64 * 1.0e-4;
            let error = (sparse.value_at(t) - signal(t)).abs();
            assert!(error <= 2.0 * tolerance + 1e-12, "t = {t}: error {error}");
        }
        assert!(sparse.times.windows(2).all(|pair| pair[1] > pair[0]));
        // The holds are exact, not merely within the tolerance.
        assert_eq!(sparse.value_at(0.5), 0.0);
        assert_eq!(sparse.value_at(1.0), 0.0);
        for time in [1.02, 1.5, 6.0, 10.9, 11.0] {
            assert_eq!(sparse.value_at(time), 1.0, "at {time}");
        }
    }

    #[test]
    fn encoder_handles_gaps_between_samples() {
        // Samples only where something happens, as the action produces them.
        let mut encoder = SparseEncoder::new(0.005);
        encoder.push(1.0, 0.0);
        encoder.push(1.001, 0.5);
        encoder.push(1.002, 1.0);
        encoder.push(5.0, 1.0);
        encoder.push(5.001, 0.5);
        encoder.push(5.002, 0.0);
        let sparse = encoder.finish();
        assert_eq!(sparse.value_at(3.0), 1.0);
        assert_eq!(sparse.value_at(4.999), 1.0);
        assert_eq!(sparse.value_at(6.0), 0.0);
        assert_eq!(sparse.value_at(0.5), 0.0);
    }

    #[test]
    fn maximum_adds_crossings_and_drops_hidden_points() {
        let a = envelope(&[(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)]);
        let b = envelope(&[(0.0, 0.5), (2.0, 0.5)]);
        let m = maximum(&a, &b);
        for i in 0..=200 {
            let t = i as f64 * 0.01;
            let expected = a.value_at(t).max(b.value_at(t));
            assert!((m.value_at(t) - expected).abs() < 1e-12, "t = {t}");
        }
        assert_eq!(m.times, vec![0.5, 1.0, 1.5]);

        // Under a constant 1 nothing of the other envelope remains.
        let one = envelope(&[(0.0, 1.0)]);
        let m = maximum(&a, &one);
        assert_eq!(m.len(), 1);
        assert_eq!(m.value_at(1.3), 1.0);
        // The maximum with nothing is the envelope itself.
        assert_eq!(maximum(&a, &Envelope::default()), a);
        assert_eq!(maximum(&Envelope::default(), &a), a);
    }

    #[test]
    fn gate_is_one_inside_the_intervals() {
        let g = gate(&[(1.0, Some(2.0)), (3.0, None)], 0.001);
        assert_eq!(g.value_at(0.5), 0.0);
        assert_eq!(g.value_at(1.5), 1.0);
        assert_eq!(g.value_at(2.5), 0.0);
        assert_eq!(g.value_at(10.0), 1.0);
        assert!(g.times.windows(2).all(|pair| pair[1] > pair[0]));
    }
}
