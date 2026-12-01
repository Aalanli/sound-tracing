//! Small statistics helpers shared by the metrics and the harness.

/// Arithmetic mean, or `None` for an empty slice.
pub fn mean(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        None
    } else {
        Some(values.iter().sum::<f64>() / values.len() as f64)
    }
}

/// Median, or `None` for an empty slice. The input need not be sorted.
pub fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    Some(if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    })
}

/// Root of the mean of squares, or `None` for an empty slice.
pub fn rms(values: &[f64]) -> Option<f64> {
    mean(&values.iter().map(|v| v * v).collect::<Vec<_>>()).map(f64::sqrt)
}

/// Pearson correlation coefficient. Zero when either input is constant or
/// the inputs are shorter than two samples.
pub fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 {
        return 0.0;
    }
    let mean_a = a[..n].iter().sum::<f64>() / n as f64;
    let mean_b = b[..n].iter().sum::<f64>() / n as f64;
    let (mut saa, mut sbb, mut sab) = (0.0, 0.0, 0.0);
    for (x, y) in a[..n].iter().zip(&b[..n]) {
        let (dx, dy) = (x - mean_a, y - mean_b);
        saa += dx * dx;
        sbb += dy * dy;
        sab += dx * dy;
    }
    // A numerically constant input has no correlation to speak of.
    let scale = 1e-20 * n as f64;
    if saa <= scale * (1.0 + mean_a * mean_a) || sbb <= scale * (1.0 + mean_b * mean_b) {
        return 0.0;
    }
    (sab / (saa * sbb).sqrt()).clamp(-1.0, 1.0)
}

/// Cosine of the angle between two vectors. Zero when either is null.
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    let (mut saa, mut sbb, mut sab) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        saa += x * x;
        sbb += y * y;
        sab += x * y;
    }
    if saa <= 0.0 || sbb <= 0.0 {
        return 0.0;
    }
    (sab / (saa * sbb).sqrt()).clamp(-1.0, 1.0)
}

/// A fitted straight line `y = intercept + slope · x`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    pub slope: f64,
    pub intercept: f64,
}

/// Weighted least-squares line through `(x, y)` points. `None` when the
/// points do not span any range of `x`.
pub fn fit_line(points: impl IntoIterator<Item = (f64, f64, f64)>) -> Option<Line> {
    let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (x, y, w) in points {
        sw += w;
        sx += w * x;
        sy += w * y;
        sxx += w * x * x;
        sxy += w * x * y;
    }
    let denominator = sw * sxx - sx * sx;
    if sw <= 0.0 || denominator <= 1e-12 * sw * sxx.max(f64::MIN_POSITIVE) {
        return None;
    }
    let slope = (sw * sxy - sx * sy) / denominator;
    Some(Line {
        slope,
        intercept: (sy - slope * sx) / sw,
    })
}

/// Unweighted least-squares line through `(x, y)` points.
pub fn fit_line_unweighted(points: impl IntoIterator<Item = (f64, f64)>) -> Option<Line> {
    fit_line(points.into_iter().map(|(x, y)| (x, y, 1.0)))
}

/// Least-squares coefficients of `y` on the given columns (without an
/// intercept: centre the data first if one is wanted). `None` when the
/// columns are linearly dependent or there are too few rows.
pub fn least_squares(columns: &[&[f64]], y: &[f64]) -> Option<Vec<f64>> {
    let n = columns.len();
    if n == 0 || y.len() < n || columns.iter().any(|c| c.len() != y.len()) {
        return None;
    }
    // Normal equations, solved by elimination with partial pivoting.
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut matrix: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut row: Vec<f64> = (0..n).map(|j| dot(columns[i], columns[j])).collect();
            row.push(dot(columns[i], y));
            row
        })
        .collect();
    let scales: Vec<f64> = (0..n).map(|i| matrix[i][i]).collect();
    for pivot in 0..n {
        let best = (pivot..n)
            .max_by(|&a, &b| matrix[a][pivot].abs().total_cmp(&matrix[b][pivot].abs()))?;
        matrix.swap(pivot, best);
        // A pivot that has all but vanished means this column is a
        // combination of the others.
        if matrix[pivot][pivot].abs() <= 1e-9 * scales[pivot].max(f64::MIN_POSITIVE) {
            return None;
        }
        let (above, below) = matrix.split_at_mut(pivot + 1);
        let pivot_row = &above[pivot];
        for row in below {
            let factor = row[pivot] / pivot_row[pivot];
            for (target, source) in row[pivot..].iter_mut().zip(&pivot_row[pivot..]) {
                *target -= factor * source;
            }
        }
    }
    let mut solution = vec![0.0; n];
    for row in (0..n).rev() {
        let known: f64 = (row + 1..n).map(|c| matrix[row][c] * solution[c]).sum();
        solution[row] = (matrix[row][n] - known) / matrix[row][row];
    }
    solution.iter().all(|v| v.is_finite()).then_some(solution)
}

/// Decibels of a power ratio, with a floor far below anything audible so
/// that zero power stays finite.
pub fn power_db(power: f64) -> f64 {
    10.0 * power.max(1e-30).log10()
}

/// Decibels of an amplitude ratio, floored like [`power_db`].
pub fn amplitude_db(amplitude: f64) -> f64 {
    20.0 * amplitude.max(1e-15).log10()
}

/// `Some(value)` when it is a finite number.
pub fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_of_even_and_odd_counts() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), Some(2.5));
        assert_eq!(median(&[]), None);
    }

    #[test]
    fn correlation_and_line_fit() {
        let x: Vec<f64> = (0..50).map(|i| i as f64).collect();
        let y: Vec<f64> = x.iter().map(|v| 3.0 - 2.0 * v).collect();
        assert!((pearson(&x, &y) + 1.0).abs() < 1e-12);
        assert_eq!(pearson(&x, &vec![1.0; 50]), 0.0);
        let line = fit_line_unweighted(x.iter().copied().zip(y.iter().copied())).unwrap();
        assert!((line.slope + 2.0).abs() < 1e-12 && (line.intercept - 3.0).abs() < 1e-9);
        assert!(fit_line_unweighted([(1.0, 2.0), (1.0, 3.0)]).is_none());
    }

    #[test]
    fn least_squares_recovers_coefficients() {
        let a: Vec<f64> = (0..40).map(|i| (i as f64 * 0.37).sin()).collect();
        let b: Vec<f64> = (0..40).map(|i| (i as f64 * 0.11).cos()).collect();
        let c: Vec<f64> = (0..40).map(|i| i as f64 % 7.0 - 3.0).collect();
        let y: Vec<f64> = (0..40)
            .map(|i| 2.0 * a[i] - 0.5 * b[i] + 0.25 * c[i])
            .collect();
        let solution = least_squares(&[&a, &b, &c], &y).unwrap();
        for (found, expected) in solution.iter().zip([2.0, -0.5, 0.25]) {
            assert!((found - expected).abs() < 1e-9);
        }
        // A repeated column cannot be told from its twin.
        assert!(least_squares(&[&a, &b, &a], &y).is_none());
        assert!(least_squares(&[&a, &vec![0.0; 40]], &y).is_none());
        assert!(least_squares(&[], &y).is_none());
    }
}
