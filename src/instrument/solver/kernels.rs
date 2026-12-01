//! The inner loops of the time stepping and of the output stage.
//!
//! Each loop exists three times: in plain Rust ([`scalar`], the reference),
//! and written with AVX2 and with AVX-512 intrinsics (both generated from
//! one macro). The functions at the top level of this module pick one
//! according to a [`Simd`] level, which [`Simd::detect`] reads from the CPU.
//! The versions agree up to rounding: the vector code uses fused
//! multiply-add and sums in a different order.
//!
//! Arrays handed to these functions are padded: string mode blocks to a
//! multiple of [`LANES`], board mode arrays to a multiple of [`BOARD_PAD`],
//! rows of the mixing matrices to a multiple of [`MIX_PAD`]. Padding entries
//! have all coefficients zero and stay at rest.

/// String mode blocks are padded to a multiple of this.
pub(crate) const LANES: usize = 8;
/// Board mode arrays are padded to a multiple of this.
pub(crate) const BOARD_PAD: usize = 32;
/// Rows of the mixing matrices are padded to a multiple of this.
pub(crate) const MIX_PAD: usize = 32;
/// Time steps mixed together in one pass over a row of weights.
pub(crate) const MIX_ROWS: usize = 4;

/// The instruction set the kernels run with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Simd {
    /// Plain Rust, compiled for whatever the crate targets.
    Scalar,
    /// AVX2 with fused multiply-add.
    Avx2,
    /// AVX-512 (F, DQ, VL) with fused multiply-add.
    Avx512,
}

impl Simd {
    /// The best level the running CPU supports.
    pub(crate) fn detect() -> Simd {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Simd::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Simd::Avx2;
            }
        }
        Simd::Scalar
    }

    /// Every level the running CPU supports, weakest first.
    #[cfg(test)]
    pub(crate) fn available() -> Vec<Simd> {
        match Simd::detect() {
            Simd::Scalar => vec![Simd::Scalar],
            Simd::Avx2 => vec![Simd::Scalar, Simd::Avx2],
            Simd::Avx512 => vec![Simd::Scalar, Simd::Avx2, Simd::Avx512],
        }
    }
}

/// What the string loop reads and writes: the mode arrays of the string
/// bank, the per-string constants, and the bridge accelerations.
pub(crate) struct StringLoop<'a> {
    /// Start of each string's mode block (one more entry than strings).
    pub offset: &'a [usize],
    /// The strings to advance.
    pub awake: &'a [usize],
    /// Bridge point of each string.
    pub point: &'a [usize],
    /// Board acceleration per bridge point.
    pub accel: &'a [f64],
    /// `−dt²·γ/L` per string.
    pub w_coef: &'a [f64],
    /// `dt²/(μL)` per string.
    pub f_coef: &'a [f64],
    /// Hammer force per string.
    pub force: &'a [f64],
    pub q: &'a [f64],
    pub q_prev: &'a mut [f64],
    pub a1: &'a [f64],
    pub a2: &'a [f64],
    pub c: &'a [f64],
    pub h: &'a [f64],
    /// Receives `Σ c·((a₁ − 2)·q⁺ + (1 − a₂)·q)` per string.
    pub tilt_sum: &'a mut [f64],
}

impl StringLoop<'_> {
    /// Panic unless every index the loop will use is in bounds and every
    /// mode block is a whole number of [`LANES`]. The vector kernels rely
    /// on it.
    fn check(&self) {
        let modes = self.q.len();
        assert!(
            self.q_prev.len() == modes
                && self.a1.len() == modes
                && self.a2.len() == modes
                && self.c.len() == modes
                && self.h.len() == modes
        );
        let strings = self.point.len();
        assert!(
            self.offset.len() == strings + 1
                && self.w_coef.len() == strings
                && self.f_coef.len() == strings
                && self.force.len() == strings
                && self.tilt_sum.len() == strings
        );
        for &s in self.awake {
            assert!(s < strings && self.point[s] < self.accel.len());
            let (start, end) = (self.offset[s], self.offset[s + 1]);
            assert!(start <= end && end <= modes && (end - start) % LANES == 0);
        }
    }
}

/// The plain Rust kernels: the reference the vector versions are tested
/// against, and the fallback on CPUs without AVX2.
pub(crate) mod scalar {
    use super::{MIX_ROWS, StringLoop};

    pub(crate) fn board_base(
        a: &[f64],
        a_prev: &[f64],
        a1: &[f64],
        a2: &[f64],
        gain_keybed: &[f64],
        keybed_force: f64,
        base: &mut [f64],
    ) {
        for i in 0..base.len() {
            base[i] = a1[i] * a[i] - a2[i] * a_prev[i] + keybed_force * gain_keybed[i];
        }
    }

    pub(crate) fn bridge_pass(
        shapes: &[f64],
        n_pad: usize,
        list: &[usize],
        g: &[f64],
        base: &[f64],
        proj: &mut [f64],
        w_next: &mut [f64],
    ) {
        for (i, &p) in list.iter().enumerate() {
            let row = &shapes[p * n_pad..(p + 1) * n_pad];
            let mut sum = 0.0;
            for j in 0..n_pad {
                sum += row[j] * base[j];
                proj[j] += g[i] * row[j];
            }
            w_next[i] = sum;
        }
    }

    pub(crate) fn add_matvec(m: &[f64], n: usize, x: &[f64], y: &mut [f64]) {
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..n {
                sum += m[i * n + j] * x[j];
            }
            y[i] += sum;
        }
    }

    pub(crate) fn spring_pass(
        shapes: &[f64],
        n: usize,
        list: &[usize],
        stiffness: &[f64],
        x: &[f64],
        f: &mut [f64],
    ) {
        for (i, &p) in list.iter().enumerate() {
            let row = &shapes[p * n..(p + 1) * n];
            let mut displacement = 0.0;
            for j in 0..n {
                displacement += row[j] * x[j];
            }
            let force = -stiffness[i] * displacement;
            for j in 0..n {
                f[j] += force * row[j];
            }
        }
    }

    pub(crate) fn axpy(y: &mut [f64], g: f64, x: &[f64]) {
        for (y, x) in y.iter_mut().zip(x) {
            *y += g * x;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn board_advance(
        base: &[f64],
        gain: &[f64],
        proj: &[f64],
        a: &[f64],
        a_prev: &mut [f64],
        acc: &mut [f64],
        vel: &mut [f64],
        inv_dt2: f64,
        inv_2dt: f64,
    ) {
        for i in 0..base.len() {
            let next = base[i] + gain[i] * proj[i];
            let prev = a_prev[i];
            acc[i] = ((next - a[i]) - (a[i] - prev)) * inv_dt2;
            vel[i] = (next - prev) * inv_2dt;
            a_prev[i] = next;
        }
    }

    pub(crate) fn step_strings(s: &mut StringLoop<'_>) {
        for &i in s.awake {
            let wk = s.w_coef[i] * s.accel[s.point[i]];
            let fk = s.f_coef[i] * s.force[i];
            let mut sum = 0.0;
            for n in s.offset[i]..s.offset[i + 1] {
                let drive = (wk * s.c[n] + fk * s.h[n]) * (1.0 + s.a2[n]);
                let next = s.a1[n] * s.q[n] - s.a2[n] * s.q_prev[n] + drive;
                sum += s.c[n] * ((s.a1[n] - 2.0) * next + (1.0 - s.a2[n]) * s.q[n]);
                s.q_prev[n] = next;
            }
            s.tilt_sum[i] = sum;
        }
    }

    pub(crate) fn modal_energy_sum(q: &[f64], q_prev: &[f64], a1: &[f64], a2: &[f64]) -> f64 {
        let mut sum = 0.0;
        for i in 0..q.len() {
            let d = q[i] - q_prev[i];
            let stiffness = -2.0 * ((a1[i] - 2.0) + (1.0 - a2[i])) / (1.0 + a2[i]);
            sum += d * d + stiffness * q[i] * q_prev[i];
        }
        sum
    }

    pub(crate) fn mix_tile(
        weights: &[f32],
        width: usize,
        n_sources: usize,
        history: &[f32],
        out: &mut [f32],
    ) {
        debug_assert!(history.len() / width <= MIX_ROWS);
        for (t, h) in history.chunks_exact(width).enumerate() {
            for (s, w) in weights.chunks_exact(width).enumerate() {
                // Eight partial sums keep the rounding error of the long sum small.
                let mut sums = [0.0f32; 8];
                for (w, h) in w.as_chunks::<8>().0.iter().zip(h.as_chunks::<8>().0) {
                    for k in 0..8 {
                        sums[k] += w[k] * h[k];
                    }
                }
                out[t * n_sources + s] = ((sums[0] + sums[4]) + (sums[1] + sums[5]))
                    + ((sums[2] + sums[6]) + (sums[3] + sums[7]));
            }
        }
    }

    pub(crate) fn fir(taps: &[f64], x: &[f32]) -> f64 {
        let mut sum = 0.0;
        for (t, x) in taps.iter().zip(x) {
            sum += t * *x as f64;
        }
        sum
    }
}

/// Generate the vector kernels for one register width.
///
/// `$w` is the number of doubles per register (a register holds twice as
/// many floats); the other arguments name the intrinsics of that width.
#[cfg(target_arch = "x86_64")]
macro_rules! vector_kernels {
    (
        $module:ident, $features:literal, $w:literal,
        pd: $vd:ident, $loadu_pd:ident, $storeu_pd:ident, $set1_pd:ident, $setzero_pd:ident,
            $add_pd:ident, $sub_pd:ident, $mul_pd:ident, $div_pd:ident, $fmadd_pd:ident, $fnmadd_pd:ident,
        ps: $vs:ident, $loadu_ps:ident, $storeu_ps:ident, $setzero_ps:ident, $add_ps:ident, $fmadd_ps:ident,
        widen: $half_loadu_ps:ident, $cvtps_pd:ident
    ) => {
        pub(crate) mod $module {
            use core::arch::x86_64::*;

            use super::{BOARD_PAD, LANES, MIX_PAD, MIX_ROWS, StringLoop};

            /// Doubles per register.
            const W: usize = $w;
            /// Floats per register.
            const WF: usize = 2 * $w;

            /// Sum of the lanes of a register of doubles.
            #[inline]
            #[target_feature(enable = $features)]
            fn hsum(v: $vd) -> f64 {
                let mut lanes = [0.0f64; W];
                // SAFETY: `lanes` holds exactly one register of doubles.
                unsafe { $storeu_pd(lanes.as_mut_ptr(), v) };
                let mut n = W;
                while n > 1 {
                    n /= 2;
                    for k in 0..n {
                        lanes[k] += lanes[k + n];
                    }
                }
                lanes[0]
            }

            /// Sum of the lanes of a register of floats.
            #[inline]
            #[target_feature(enable = $features)]
            fn hsum_ps(v: $vs) -> f32 {
                let mut lanes = [0.0f32; WF];
                // SAFETY: `lanes` holds exactly one register of floats.
                unsafe { $storeu_ps(lanes.as_mut_ptr(), v) };
                let mut n = WF;
                while n > 1 {
                    n /= 2;
                    for k in 0..n {
                        lanes[k] += lanes[k + n];
                    }
                }
                lanes[0]
            }

            /// See [`super::board_base`].
            #[target_feature(enable = $features)]
            pub(crate) fn board_base(
                a: &[f64],
                a_prev: &[f64],
                a1: &[f64],
                a2: &[f64],
                gain_keybed: &[f64],
                keybed_force: f64,
                base: &mut [f64],
            ) {
                let n = base.len();
                assert!(
                    n % LANES == 0
                        && a.len() == n
                        && a_prev.len() == n
                        && a1.len() == n
                        && a2.len() == n
                        && gain_keybed.len() == n
                );
                let force = $set1_pd(keybed_force);
                let mut i = 0;
                while i < n {
                    // SAFETY: `i + W <= n`, the length of every slice.
                    unsafe {
                        let drive = $mul_pd(force, $loadu_pd(gain_keybed.as_ptr().add(i)));
                        let free = $fnmadd_pd(
                            $loadu_pd(a2.as_ptr().add(i)),
                            $loadu_pd(a_prev.as_ptr().add(i)),
                            drive,
                        );
                        let next = $fmadd_pd(
                            $loadu_pd(a1.as_ptr().add(i)),
                            $loadu_pd(a.as_ptr().add(i)),
                            free,
                        );
                        $storeu_pd(base.as_mut_ptr().add(i), next);
                    }
                    i += W;
                }
            }

            /// See [`super::bridge_pass`].
            #[target_feature(enable = $features)]
            pub(crate) fn bridge_pass(
                shapes: &[f64],
                n_pad: usize,
                list: &[usize],
                g: &[f64],
                base: &[f64],
                proj: &mut [f64],
                w_next: &mut [f64],
            ) {
                assert!(n_pad % BOARD_PAD == 0 && base.len() == n_pad && proj.len() == n_pad);
                assert!(g.len() >= list.len() && w_next.len() >= list.len());
                let (x, y) = (base.as_ptr(), proj.as_mut_ptr());
                for (i, &p) in list.iter().enumerate() {
                    let row = shapes[p * n_pad..(p + 1) * n_pad].as_ptr();
                    let gv = $set1_pd(g[i]);
                    let (mut s0, mut s1) = ($setzero_pd(), $setzero_pd());
                    let (mut s2, mut s3) = ($setzero_pd(), $setzero_pd());
                    let mut j = 0;
                    while j < n_pad {
                        // SAFETY: `j + 4·W <= n_pad` because 4·W divides
                        // BOARD_PAD, which divides `n_pad`, the length of the
                        // row, of `base` and of `proj`.
                        unsafe {
                            let r0 = $loadu_pd(row.add(j));
                            let r1 = $loadu_pd(row.add(j + W));
                            let r2 = $loadu_pd(row.add(j + 2 * W));
                            let r3 = $loadu_pd(row.add(j + 3 * W));
                            s0 = $fmadd_pd(r0, $loadu_pd(x.add(j)), s0);
                            s1 = $fmadd_pd(r1, $loadu_pd(x.add(j + W)), s1);
                            s2 = $fmadd_pd(r2, $loadu_pd(x.add(j + 2 * W)), s2);
                            s3 = $fmadd_pd(r3, $loadu_pd(x.add(j + 3 * W)), s3);
                            $storeu_pd(y.add(j), $fmadd_pd(gv, r0, $loadu_pd(y.add(j))));
                            $storeu_pd(y.add(j + W), $fmadd_pd(gv, r1, $loadu_pd(y.add(j + W))));
                            $storeu_pd(
                                y.add(j + 2 * W),
                                $fmadd_pd(gv, r2, $loadu_pd(y.add(j + 2 * W))),
                            );
                            $storeu_pd(
                                y.add(j + 3 * W),
                                $fmadd_pd(gv, r3, $loadu_pd(y.add(j + 3 * W))),
                            );
                        }
                        j += 4 * W;
                    }
                    w_next[i] = hsum($add_pd($add_pd(s0, s1), $add_pd(s2, s3)));
                }
            }

            /// See [`super::spring_pass`].
            #[target_feature(enable = $features)]
            pub(crate) fn spring_pass(
                shapes: &[f64],
                n: usize,
                list: &[usize],
                stiffness: &[f64],
                x: &[f64],
                f: &mut [f64],
            ) {
                assert!(n % BOARD_PAD == 0 && x.len() == n && f.len() == n);
                assert!(stiffness.len() >= list.len());
                for (i, &p) in list.iter().enumerate() {
                    let row = shapes[p * n..(p + 1) * n].as_ptr();
                    let (mut s0, mut s1) = ($setzero_pd(), $setzero_pd());
                    let mut j = 0;
                    while j < n {
                        // SAFETY: `j + 2·W <= n` because 2·W divides
                        // BOARD_PAD, which divides `n`, the length of the
                        // row and of `x`.
                        unsafe {
                            s0 = $fmadd_pd($loadu_pd(row.add(j)), $loadu_pd(x.as_ptr().add(j)), s0);
                            s1 = $fmadd_pd(
                                $loadu_pd(row.add(j + W)),
                                $loadu_pd(x.as_ptr().add(j + W)),
                                s1,
                            );
                        }
                        j += 2 * W;
                    }
                    let force = $set1_pd(-stiffness[i] * hsum($add_pd(s0, s1)));
                    let mut j = 0;
                    while j < n {
                        // SAFETY: `j + W <= n`, the length of the row and of `f`.
                        unsafe {
                            let y = f.as_mut_ptr().add(j);
                            $storeu_pd(y, $fmadd_pd(force, $loadu_pd(row.add(j)), $loadu_pd(y)));
                        }
                        j += W;
                    }
                }
            }

            /// See [`super::add_matvec`].
            #[target_feature(enable = $features)]
            pub(crate) fn add_matvec(m: &[f64], n: usize, x: &[f64], y: &mut [f64]) {
                assert!(m.len() >= n * n && x.len() >= n && y.len() >= n);
                let whole = n - n % W;
                for i in 0..n {
                    let row = &m[i * n..(i + 1) * n];
                    let mut sum = $setzero_pd();
                    let mut j = 0;
                    while j < whole {
                        // SAFETY: `j + W <= whole <= n`, the length of `row`
                        // and at most that of `x`.
                        unsafe {
                            sum = $fmadd_pd(
                                $loadu_pd(row.as_ptr().add(j)),
                                $loadu_pd(x.as_ptr().add(j)),
                                sum,
                            );
                        }
                        j += W;
                    }
                    let mut tail = 0.0;
                    for j in whole..n {
                        tail += row[j] * x[j];
                    }
                    y[i] += hsum(sum) + tail;
                }
            }

            /// See [`super::axpy`].
            #[target_feature(enable = $features)]
            pub(crate) fn axpy(y: &mut [f64], g: f64, x: &[f64]) {
                let n = y.len();
                assert!(n % LANES == 0 && x.len() == n);
                let gv = $set1_pd(g);
                let mut i = 0;
                while i < n {
                    // SAFETY: `i + W <= n`, the length of both slices.
                    unsafe {
                        let p = y.as_mut_ptr().add(i);
                        $storeu_pd(p, $fmadd_pd(gv, $loadu_pd(x.as_ptr().add(i)), $loadu_pd(p)));
                    }
                    i += W;
                }
            }

            /// See [`super::board_advance`].
            #[target_feature(enable = $features)]
            #[allow(clippy::too_many_arguments)]
            pub(crate) fn board_advance(
                base: &[f64],
                gain: &[f64],
                proj: &[f64],
                a: &[f64],
                a_prev: &mut [f64],
                acc: &mut [f64],
                vel: &mut [f64],
                inv_dt2: f64,
                inv_2dt: f64,
            ) {
                let n = base.len();
                assert!(
                    n % LANES == 0
                        && gain.len() == n
                        && proj.len() == n
                        && a.len() == n
                        && a_prev.len() == n
                        && acc.len() == n
                        && vel.len() == n
                );
                let (k_acc, k_vel) = ($set1_pd(inv_dt2), $set1_pd(inv_2dt));
                let mut i = 0;
                while i < n {
                    // SAFETY: `i + W <= n`, the length of every slice.
                    unsafe {
                        let next = $fmadd_pd(
                            $loadu_pd(gain.as_ptr().add(i)),
                            $loadu_pd(proj.as_ptr().add(i)),
                            $loadu_pd(base.as_ptr().add(i)),
                        );
                        let now = $loadu_pd(a.as_ptr().add(i));
                        let prev = $loadu_pd(a_prev.as_ptr().add(i));
                        let second = $sub_pd($sub_pd(next, now), $sub_pd(now, prev));
                        $storeu_pd(acc.as_mut_ptr().add(i), $mul_pd(second, k_acc));
                        $storeu_pd(vel.as_mut_ptr().add(i), $mul_pd($sub_pd(next, prev), k_vel));
                        $storeu_pd(a_prev.as_mut_ptr().add(i), next);
                    }
                    i += W;
                }
            }

            /// See [`super::step_strings`].
            #[target_feature(enable = $features)]
            pub(crate) fn step_strings(s: &mut StringLoop<'_>) {
                s.check();
                let (one, two) = ($set1_pd(1.0), $set1_pd(2.0));
                let (q, q_prev) = (s.q.as_ptr(), s.q_prev.as_mut_ptr());
                let (a1, a2, c, h) = (s.a1.as_ptr(), s.a2.as_ptr(), s.c.as_ptr(), s.h.as_ptr());
                for &i in s.awake {
                    let (start, end) = (s.offset[i], s.offset[i + 1]);
                    let wk = $set1_pd(s.w_coef[i] * s.accel[s.point[i]]);
                    let force = s.force[i];
                    let mut sum = $setzero_pd();
                    let mut n = start;
                    // SAFETY (both loops): `check` made sure that
                    // `start..end` lies inside every mode array and is a
                    // multiple of LANES (hence of W) long, so `n + W <= end`.
                    if force == 0.0 {
                        while n < end {
                            unsafe {
                                let (qv, a1v, a2v, cv) = (
                                    $loadu_pd(q.add(n)),
                                    $loadu_pd(a1.add(n)),
                                    $loadu_pd(a2.add(n)),
                                    $loadu_pd(c.add(n)),
                                );
                                let drive = $mul_pd($mul_pd(wk, cv), $add_pd(one, a2v));
                                let next = $fmadd_pd(
                                    a1v,
                                    qv,
                                    $fnmadd_pd(a2v, $loadu_pd(q_prev.add(n)), drive),
                                );
                                let t = $fmadd_pd(
                                    $sub_pd(a1v, two),
                                    next,
                                    $mul_pd($sub_pd(one, a2v), qv),
                                );
                                sum = $fmadd_pd(cv, t, sum);
                                $storeu_pd(q_prev.add(n), next);
                            }
                            n += W;
                        }
                    } else {
                        let fk = $set1_pd(s.f_coef[i] * force);
                        while n < end {
                            unsafe {
                                let (qv, a1v, a2v, cv) = (
                                    $loadu_pd(q.add(n)),
                                    $loadu_pd(a1.add(n)),
                                    $loadu_pd(a2.add(n)),
                                    $loadu_pd(c.add(n)),
                                );
                                let push = $fmadd_pd(fk, $loadu_pd(h.add(n)), $mul_pd(wk, cv));
                                let drive = $mul_pd(push, $add_pd(one, a2v));
                                let next = $fmadd_pd(
                                    a1v,
                                    qv,
                                    $fnmadd_pd(a2v, $loadu_pd(q_prev.add(n)), drive),
                                );
                                let t = $fmadd_pd(
                                    $sub_pd(a1v, two),
                                    next,
                                    $mul_pd($sub_pd(one, a2v), qv),
                                );
                                sum = $fmadd_pd(cv, t, sum);
                                $storeu_pd(q_prev.add(n), next);
                            }
                            n += W;
                        }
                    }
                    s.tilt_sum[i] = hsum(sum);
                }
            }

            /// See [`super::modal_energy_sum`].
            #[target_feature(enable = $features)]
            pub(crate) fn modal_energy_sum(
                q: &[f64],
                q_prev: &[f64],
                a1: &[f64],
                a2: &[f64],
            ) -> f64 {
                let n = q.len();
                assert!(n % LANES == 0 && q_prev.len() == n && a1.len() == n && a2.len() == n);
                let (one, two, minus_two) = ($set1_pd(1.0), $set1_pd(2.0), $set1_pd(-2.0));
                let mut sum = $setzero_pd();
                let mut i = 0;
                while i < n {
                    // SAFETY: `i + W <= n`, the length of every slice.
                    unsafe {
                        let now = $loadu_pd(q.as_ptr().add(i));
                        let before = $loadu_pd(q_prev.as_ptr().add(i));
                        let a1 = $loadu_pd(a1.as_ptr().add(i));
                        let a2 = $loadu_pd(a2.as_ptr().add(i));
                        let d = $sub_pd(now, before);
                        let stiffness = $div_pd(
                            $mul_pd(minus_two, $add_pd($sub_pd(a1, two), $sub_pd(one, a2))),
                            $add_pd(one, a2),
                        );
                        sum = $fmadd_pd(d, d, sum);
                        sum = $fmadd_pd(stiffness, $mul_pd(now, before), sum);
                    }
                    i += W;
                }
                hsum(sum)
            }

            /// See [`super::mix_tile`].
            #[target_feature(enable = $features)]
            pub(crate) fn mix_tile(
                weights: &[f32],
                width: usize,
                n_sources: usize,
                history: &[f32],
                out: &mut [f32],
            ) {
                let rows = history.len() / width;
                assert!(width % MIX_PAD == 0 && history.len() == rows * width && rows <= MIX_ROWS);
                assert!(weights.len() == n_sources * width && out.len() >= rows * n_sources);
                let h = history.as_ptr();
                for s in 0..n_sources {
                    let w = weights[s * width..(s + 1) * width].as_ptr();
                    if rows == MIX_ROWS {
                        // Four time steps share each load of the weights;
                        // two partial sums per step.
                        let (mut a0, mut a1) = ($setzero_ps(), $setzero_ps());
                        let (mut a2, mut a3) = ($setzero_ps(), $setzero_ps());
                        let (mut b0, mut b1) = ($setzero_ps(), $setzero_ps());
                        let (mut b2, mut b3) = ($setzero_ps(), $setzero_ps());
                        let mut j = 0;
                        while j < width {
                            // SAFETY: `j + 2·WF <= width` because 2·WF
                            // divides MIX_PAD, which divides `width`, the
                            // length of the weight row; history row `t`
                            // starts at `t·width` and there are four rows.
                            unsafe {
                                let wa = $loadu_ps(w.add(j));
                                let wb = $loadu_ps(w.add(j + WF));
                                a0 = $fmadd_ps(wa, $loadu_ps(h.add(j)), a0);
                                b0 = $fmadd_ps(wb, $loadu_ps(h.add(j + WF)), b0);
                                a1 = $fmadd_ps(wa, $loadu_ps(h.add(width + j)), a1);
                                b1 = $fmadd_ps(wb, $loadu_ps(h.add(width + j + WF)), b1);
                                a2 = $fmadd_ps(wa, $loadu_ps(h.add(2 * width + j)), a2);
                                b2 = $fmadd_ps(wb, $loadu_ps(h.add(2 * width + j + WF)), b2);
                                a3 = $fmadd_ps(wa, $loadu_ps(h.add(3 * width + j)), a3);
                                b3 = $fmadd_ps(wb, $loadu_ps(h.add(3 * width + j + WF)), b3);
                            }
                            j += 2 * WF;
                        }
                        out[s] = hsum_ps($add_ps(a0, b0));
                        out[n_sources + s] = hsum_ps($add_ps(a1, b1));
                        out[2 * n_sources + s] = hsum_ps($add_ps(a2, b2));
                        out[3 * n_sources + s] = hsum_ps($add_ps(a3, b3));
                    } else {
                        for t in 0..rows {
                            let (mut a, mut b) = ($setzero_ps(), $setzero_ps());
                            let mut j = 0;
                            while j < width {
                                // SAFETY: as above, with `t < rows`.
                                unsafe {
                                    let row = h.add(t * width + j);
                                    a = $fmadd_ps($loadu_ps(w.add(j)), $loadu_ps(row), a);
                                    b = $fmadd_ps(
                                        $loadu_ps(w.add(j + WF)),
                                        $loadu_ps(row.add(WF)),
                                        b,
                                    );
                                }
                                j += 2 * WF;
                            }
                            out[t * n_sources + s] = hsum_ps($add_ps(a, b));
                        }
                    }
                }
            }

            /// See [`super::fir`].
            #[target_feature(enable = $features)]
            pub(crate) fn fir(taps: &[f64], x: &[f32]) -> f64 {
                let n = taps.len();
                assert!(x.len() >= n);
                let whole = n - n % (2 * W);
                let (mut s0, mut s1) = ($setzero_pd(), $setzero_pd());
                let mut i = 0;
                while i < whole {
                    // SAFETY: `i + 2·W <= whole <= n`, at most the length of
                    // both slices.
                    unsafe {
                        let x0 = $cvtps_pd($half_loadu_ps(x.as_ptr().add(i)));
                        let x1 = $cvtps_pd($half_loadu_ps(x.as_ptr().add(i + W)));
                        s0 = $fmadd_pd($loadu_pd(taps.as_ptr().add(i)), x0, s0);
                        s1 = $fmadd_pd($loadu_pd(taps.as_ptr().add(i + W)), x1, s1);
                    }
                    i += 2 * W;
                }
                let mut tail = 0.0;
                for i in whole..n {
                    tail += taps[i] * x[i] as f64;
                }
                hsum($add_pd(s0, s1)) + tail
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
vector_kernels!(
    avx2, "avx2,fma", 4,
    pd: __m256d, _mm256_loadu_pd, _mm256_storeu_pd, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd, _mm256_div_pd, _mm256_fmadd_pd, _mm256_fnmadd_pd,
    ps: __m256, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_setzero_ps, _mm256_add_ps, _mm256_fmadd_ps,
    widen: _mm_loadu_ps, _mm256_cvtps_pd
);

#[cfg(target_arch = "x86_64")]
vector_kernels!(
    avx512, "avx512f,avx512dq,avx512vl,avx2,fma", 8,
    pd: __m512d, _mm512_loadu_pd, _mm512_storeu_pd, _mm512_set1_pd, _mm512_setzero_pd,
        _mm512_add_pd, _mm512_sub_pd, _mm512_mul_pd, _mm512_div_pd, _mm512_fmadd_pd, _mm512_fnmadd_pd,
    ps: __m512, _mm512_loadu_ps, _mm512_storeu_ps, _mm512_setzero_ps, _mm512_add_ps, _mm512_fmadd_ps,
    widen: _mm256_loadu_ps, _mm512_cvtps_pd
);

/// Call the kernel `$name` of the level `$simd` with the given arguments.
macro_rules! dispatch {
    ($simd:expr, $name:ident($($arg:expr),* $(,)?)) => {{
        match $simd {
            // SAFETY: `Simd::detect` returns a vector level only after the
            // CPU reported every feature that level's kernels are compiled for.
            #[cfg(target_arch = "x86_64")]
            Simd::Avx512 => unsafe { avx512::$name($($arg),*) },
            #[cfg(target_arch = "x86_64")]
            Simd::Avx2 => unsafe { avx2::$name($($arg),*) },
            _ => scalar::$name($($arg),*),
        }
    }};
}

/// Board step without the bridge forces:
/// `base = a₁·a − a₂·a⁻ + keybed_force·gain_keybed`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn board_base(
    simd: Simd,
    a: &[f64],
    a_prev: &[f64],
    a1: &[f64],
    a2: &[f64],
    gain_keybed: &[f64],
    keybed_force: f64,
    base: &mut [f64],
) {
    dispatch!(
        simd,
        board_base(a, a_prev, a1, a2, gain_keybed, keybed_force, base)
    )
}

/// One pass over the bridge shape rows of the points in `list` (rows of
/// `shapes`, each `n_pad` long): for the `i`-th listed point,
/// `w_next[i] = row·base` and `proj += g[i]·row`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bridge_pass(
    simd: Simd,
    shapes: &[f64],
    n_pad: usize,
    list: &[usize],
    g: &[f64],
    base: &[f64],
    proj: &mut [f64],
    w_next: &mut [f64],
) {
    dispatch!(
        simd,
        bridge_pass(shapes, n_pad, list, g, base, proj, w_next)
    )
}

/// Springs between the board and the ground at the points in `list`: for
/// the `i`-th listed point with shape row `row` (rows of `shapes`, each `n`
/// long), `f −= stiffness[i]·(row·x)·row`.
pub(crate) fn spring_pass(
    simd: Simd,
    shapes: &[f64],
    n: usize,
    list: &[usize],
    stiffness: &[f64],
    x: &[f64],
    f: &mut [f64],
) {
    dispatch!(simd, spring_pass(shapes, n, list, stiffness, x, f))
}

/// `y += m·x` for a row-major `n × n` matrix.
pub(crate) fn add_matvec(simd: Simd, m: &[f64], n: usize, x: &[f64], y: &mut [f64]) {
    dispatch!(simd, add_matvec(m, n, x, y))
}

/// `y += g·x` over padded board arrays.
pub(crate) fn axpy(simd: Simd, y: &mut [f64], g: f64, x: &[f64]) {
    dispatch!(simd, axpy(y, g, x))
}

/// Finish the board step: `a⁺ = base + gain·proj` is written over `a_prev`,
/// and the modal acceleration and velocity at the current step are formed by
/// centred differences.
#[allow(clippy::too_many_arguments)]
pub(crate) fn board_advance(
    simd: Simd,
    base: &[f64],
    gain: &[f64],
    proj: &[f64],
    a: &[f64],
    a_prev: &mut [f64],
    acc: &mut [f64],
    vel: &mut [f64],
    inv_dt2: f64,
    inv_2dt: f64,
) {
    dispatch!(
        simd,
        board_advance(base, gain, proj, a, a_prev, acc, vel, inv_dt2, inv_2dt)
    )
}

/// One step of every awake string.
///
/// For a string with bridge acceleration `W` and hammer force `F`,
///
/// ```text
/// q⁺ = a₁·q − a₂·q⁻ + (wk·c + fk·h)·(1 + a₂),    wk = w_coef·W,  fk = f_coef·F
/// ```
///
/// is written over `q_prev`, and `tilt_sum` receives
/// `Σ c·((a₁ − 2)·q⁺ + (1 − a₂)·q)`: `dt²` times the string's modal
/// acceleration projected on the rigid tilt at the *next* step before any
/// force of that step, which is the string's part of the next bridge force.
pub(crate) fn step_strings(simd: Simd, mut strings: StringLoop<'_>) {
    dispatch!(simd, step_strings(&mut strings))
}

/// `Σ [(q − q⁻)² + ω̃²dt²·q·q⁻]` over a mode block: `dt²` times twice the
/// discrete energy per unit modal mass.
pub(crate) fn modal_energy_sum(
    simd: Simd,
    q: &[f64],
    q_prev: &[f64],
    a1: &[f64],
    a2: &[f64],
) -> f64 {
    dispatch!(simd, modal_energy_sum(q, q_prev, a1, a2))
}

/// Mix up to [`MIX_ROWS`] steps of modal history (rows of `width` floats)
/// with every row of `weights` (`n_sources × width`). The result is
/// time-major: `out[step·n_sources + source]`.
pub(crate) fn mix_tile(
    simd: Simd,
    weights: &[f32],
    width: usize,
    n_sources: usize,
    history: &[f32],
    out: &mut [f32],
) {
    dispatch!(simd, mix_tile(weights, width, n_sources, history, out))
}

/// A decimation filter tap sum, `Σ taps·x`, in double precision.
pub(crate) fn fir(simd: Simd, taps: &[f64], x: &[f32]) -> f64 {
    dispatch!(simd, fir(taps, x))
}

/// `Σ c·((a₁ − 2)·q + (1 − a₂)·q⁻)`: what [`step_strings`] leaves in
/// `tilt_sum`, computed from scratch for the current step.
pub(crate) fn tilt_projection(q: &[f64], q_prev: &[f64], a1: &[f64], a2: &[f64], c: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..q.len() {
        sum += c[i] * ((a1[i] - 2.0) * q[i] + (1.0 - a2[i]) * q_prev[i]);
    }
    sum
}

/// `Σ h·(a₁·q − a₂·q⁻)`: the string's displacement under the hammer at the
/// next step if nothing pushed it.
pub(crate) fn free_response(h: &[f64], a1: &[f64], a2: &[f64], q: &[f64], q_prev: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..h.len() {
        sum += h[i] * (a1[i] * q[i] - a2[i] * q_prev[i]);
    }
    sum
}

/// Dot product of two slices of equal length.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instrument::solver::testing::Rng;

    fn random(rng: &mut Rng, n: usize) -> Vec<f64> {
        (0..n).map(|_| rng.range(-1.0, 1.0)).collect()
    }

    fn close(a: f64, b: f64, scale: f64) -> bool {
        (a - b).abs() <= 1e-12 * scale.max(1e-300)
    }

    fn all_close(a: &[f64], b: &[f64]) -> bool {
        let scale = a.iter().chain(b).fold(0.0f64, |m, x| m.max(x.abs()));
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| close(*x, *y, scale))
    }

    #[test]
    fn vector_kernels_agree_with_the_scalar_ones() {
        let levels = Simd::available();
        println!("instruction sets tested: {levels:?}");
        let mut rng = Rng(99);

        // Board kernels.
        let n = 3 * BOARD_PAD;
        let (a, a_prev, a1, a2, gk) = (
            random(&mut rng, n),
            random(&mut rng, n),
            random(&mut rng, n),
            random(&mut rng, n),
            random(&mut rng, n),
        );
        let n_points = 5;
        let shapes = random(&mut rng, n_points * n);
        let list = [4usize, 0, 2];
        let g = random(&mut rng, 3);
        let m = random(&mut rng, 11 * 11);
        let x = random(&mut rng, 11);
        let board = |simd: Simd| {
            let mut base = vec![0.0; n];
            board_base(simd, &a, &a_prev, &a1, &a2, &gk, 0.3, &mut base);
            let mut proj = random(&mut Rng(5), n);
            let mut w_next = vec![0.0; 3];
            bridge_pass(simd, &shapes, n, &list, &g, &base, &mut proj, &mut w_next);
            let mut y = random(&mut Rng(6), 11);
            add_matvec(simd, &m, 11, &x, &mut y);
            let mut springs = random(&mut Rng(7), n);
            spring_pass(simd, &shapes, n, &list, &g, &a, &mut springs);
            axpy(simd, &mut proj, -0.7, &a1);
            let (mut prev, mut acc, mut vel) = (a_prev.clone(), vec![0.0; n], vec![0.0; n]);
            board_advance(
                simd, &base, &gk, &proj, &a, &mut prev, &mut acc, &mut vel, 3.0, 0.5,
            );
            [base, proj, w_next, y, springs, prev, acc, vel].concat()
        };
        let want = board(Simd::Scalar);
        for &simd in &levels {
            assert!(all_close(&board(simd), &want), "board kernels, {simd:?}");
        }

        // String loop: blocks of 0, 8, 16 and 40 modes, two of them forced.
        let offset = [0usize, 0, 8, 24, 64];
        let modes = 64;
        let (q, q_prev, sa1, sa2, c, h) = (
            random(&mut rng, modes),
            random(&mut rng, modes),
            random(&mut rng, modes),
            random(&mut rng, modes),
            random(&mut rng, modes),
            random(&mut rng, modes),
        );
        let strings = |simd: Simd| {
            let mut prev = q_prev.clone();
            let mut tilt = vec![7.0; 4];
            step_strings(
                simd,
                StringLoop {
                    offset: &offset,
                    awake: &[0, 1, 3],
                    point: &[0, 1, 1, 0],
                    accel: &[0.4, -1.3],
                    w_coef: &[1.0, 0.5, 2.0, -0.3],
                    f_coef: &[0.1, 0.2, 0.3, 0.4],
                    force: &[0.0, 0.0, 5.0, 2.5],
                    q: &q,
                    q_prev: &mut prev,
                    a1: &sa1,
                    a2: &sa2,
                    c: &c,
                    h: &h,
                    tilt_sum: &mut tilt,
                },
            );
            let energy = modal_energy_sum(simd, &q, &q_prev, &sa1, &sa2);
            [prev, tilt, vec![energy]].concat()
        };
        let want = strings(Simd::Scalar);
        // The string that is not awake is untouched.
        assert_eq!(&want[8..24], &q_prev[8..24]);
        assert_eq!(want[64 + 2], 7.0);
        for &simd in &levels {
            assert!(all_close(&strings(simd), &want), "string loop, {simd:?}");
        }
        // The tilt sum is the projection of the new state.
        let expected = tilt_projection(
            &want[24..64],
            &q[24..64],
            &sa1[24..64],
            &sa2[24..64],
            &c[24..64],
        );
        assert!(close(want[64 + 3], expected, 10.0));

        // Mixing and the decimation filter, in single precision.
        let width = 2 * MIX_PAD;
        let n_sources = 3;
        let weights: Vec<f32> = random(&mut rng, n_sources * width)
            .iter()
            .map(|&x| x as f32)
            .collect();
        let taps = random(&mut rng, 45);
        for rows in 1..=MIX_ROWS {
            let history: Vec<f32> = random(&mut rng, rows * width)
                .iter()
                .map(|&x| x as f32)
                .collect();
            let mix = |simd: Simd| {
                let mut out = vec![0.0f32; rows * n_sources];
                mix_tile(simd, &weights, width, n_sources, &history, &mut out);
                out
            };
            let want = mix(Simd::Scalar);
            for &simd in &levels {
                for (a, b) in mix(simd).iter().zip(&want) {
                    assert!((a - b).abs() < 2e-5, "mixing, {simd:?}: {a} vs {b}");
                }
                assert!(close(
                    fir(simd, &taps, &history),
                    fir(Simd::Scalar, &taps, &history),
                    45.0
                ));
            }
        }
    }
}
