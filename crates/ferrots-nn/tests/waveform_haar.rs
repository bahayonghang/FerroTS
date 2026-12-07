#![cfg(feature = "cuda")]
//! Dense host-f64 analysis/synthesis matrices are independent of Tensor slicing.
use candle_core::{Device, Result, Tensor, Var};
use ferrots_nn::waveform_haar::{dwt, forecast, forecast_lengths, idwt};

type Matrix = Vec<Vec<f64>>;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn apply(a: &Matrix, x: &[f64]) -> Vec<f64> {
    a.iter().map(|row| dot(row, x)).collect()
}

fn identity(n: usize) -> Matrix {
    (0..n)
        .map(|i| (0..n).map(|j| f64::from(i == j)).collect())
        .collect()
}

fn sizes(length: usize, levels: usize) -> Vec<usize> {
    (1..=levels).map(|j| length.div_ceil(1 << j)).collect()
}

// Compose the explicit two-tap analysis matrix with symmetric extension.
fn analysis(length: usize, levels: usize) -> Vec<Matrix> {
    let mut low = identity(length);
    let mut details = vec![];
    for _ in 0..levels {
        let n = low.len();
        let taps = |sign: f64| -> Matrix {
            (0..n.div_ceil(2))
                .map(|i| {
                    let mut row = vec![0.; n];
                    row[2 * i] += std::f64::consts::FRAC_1_SQRT_2;
                    row[(2 * i + 1).min(n - 1)] += sign * std::f64::consts::FRAC_1_SQRT_2;
                    (0..length)
                        .map(|col| (0..n).map(|k| row[k] * low[k][col]).sum())
                        .collect()
                })
                .collect()
        };
        details.push(taps(-1.));
        low = taps(1.);
    }
    let mut result = vec![low];
    result.extend(details);
    result
}

// Compose explicit sparse synthesis matrices; each output row picks the
// matching low/detail column with the parity-dependent sign, then crops.
fn synthesis(length: usize, levels: usize) -> Matrix {
    let widths = sizes(length, levels);
    let band_widths: Vec<_> = std::iter::once(widths[levels - 1])
        .chain(widths.iter().copied())
        .collect();
    let basis = identity(band_widths.iter().sum());
    let mut low = basis[..band_widths[0]].to_vec();
    for level in (1..=levels).rev() {
        let offset: usize = band_widths[..level].iter().sum();
        let output_length = if level == 1 {
            length
        } else {
            widths[level - 2]
        };
        low = (0..output_length)
            .map(|t| {
                let sign = if t % 2 == 0 { 1. } else { -1. };
                low[t / 2]
                    .iter()
                    .zip(&basis[offset + t / 2])
                    .map(|(a, d)| (a + sign * d) * std::f64::consts::FRAC_1_SQRT_2)
                    .collect()
            })
            .collect();
    }
    low
}

fn close(actual: &[f32], expected: &[f64], gradient: bool) {
    assert_eq!(actual.len(), expected.len());
    let (atol, rtol) = if gradient { (1e-4, 1e-3) } else { (1e-5, 1e-4) };
    for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (f64::from(a) - e).abs() <= atol + rtol * e.abs(),
            "index {index}: actual {a}, expected {e}, gradient={gradient}"
        );
    }
}

fn data(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 17 % 41) as f32 - 20.) / 13.).collect()
}

#[test]
fn cuda_analysis_synthesis_and_mse_gradients_match_dense_matrices() -> Result<()> {
    let device = Device::new_cuda(0)?;
    for length in [1, 3, 6, 15, 30, 60, 95, 96, 97] {
        for batch in [1, 3] {
            let channels = 2;
            let values = data(batch * channels * length);
            let input = Var::from_slice(&values, (batch, channels, length), &device)?;
            let bands = dwt(&input, 3)?;
            let matrices = analysis(length, 3);
            for (band, matrix) in bands.iter().zip(&matrices) {
                let expected: Vec<_> = values
                    .chunks(length)
                    .flat_map(|v| {
                        apply(matrix, &v.iter().map(|&x| f64::from(x)).collect::<Vec<_>>())
                    })
                    .collect();
                close(&band.flatten_all()?.to_vec1::<f32>()?, &expected, false);
                let gradients = band.sqr()?.mean_all()?.backward()?;
                let n = expected.len() as f64;
                let expected_grad: Vec<_> = expected
                    .chunks(matrix.len())
                    .flat_map(|y| {
                        (0..length).map(move |t| {
                            2. / n * matrix.iter().zip(y).map(|(row, y)| row[t] * y).sum::<f64>()
                        })
                    })
                    .collect();
                close(
                    &gradients
                        .get(&input)
                        .unwrap()
                        .flatten_all()?
                        .to_vec1::<f32>()?,
                    &expected_grad,
                    true,
                );
            }
            let reconstructed = idwt(&bands, length)?;
            close(
                &reconstructed.flatten_all()?.to_vec1::<f32>()?,
                &values.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
                false,
            );
            let gradients = reconstructed
                .affine(1., -0.3)?
                .sqr()?
                .mean_all()?
                .backward()?;
            close(
                &gradients
                    .get(&input)
                    .unwrap()
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                &values
                    .iter()
                    .map(|&x| 2. * (f64::from(x) - 0.3) / values.len() as f64)
                    .collect::<Vec<_>>(),
                true,
            );
            // Independently chosen coefficients prevent analysis/inverse errors
            // from cancelling each other in the reconstruction check.
            let arbitrary: Vec<_> = bands
                .iter()
                .map(|band| Tensor::from_vec(data(band.elem_count()), band.shape(), &device))
                .collect::<Result<_>>()?;
            let synthesis = synthesis(length, 3);
            let mut expected = vec![];
            for row in 0..batch * channels {
                let mut flat = vec![];
                for band in &arbitrary {
                    let width = band.dim(2)?;
                    flat.extend(
                        band.flatten_all()?.to_vec1::<f32>()?[row * width..(row + 1) * width]
                            .iter()
                            .map(|&x| f64::from(x)),
                    );
                }
                expected.extend(apply(&synthesis, &flat));
            }
            close(
                &idwt(&arbitrary, length)?.flatten_all()?.to_vec1::<f32>()?,
                &expected,
                false,
            );
        }
    }
    Ok(())
}

#[test]
fn cuda_forecast_mse_and_every_future_time_have_predicted_band_gradients() -> Result<()> {
    let device = Device::new_cuda(0)?;
    for (lookback, horizon, batch) in [
        (1, 1, 1),
        (95, 15, 3),
        (96, 15, 1),
        (97, 15, 1),
        (97, 30, 3),
        (97, 60, 1),
    ] {
        let channels = 2;
        let history = dwt(
            &Tensor::from_vec(
                data(batch * channels * lookback),
                (batch, channels, lookback),
                &device,
            )?,
            3,
        )?;
        let widths = forecast_lengths(lookback, horizon, 3)?;
        let predicted: Vec<_> = widths
            .iter()
            .map(|&width| {
                Var::from_vec(
                    data(batch * channels * width),
                    (batch, channels, width),
                    &device,
                )
            })
            .collect::<Result<_>>()?;
        let tensors: Vec<_> = predicted.iter().map(|v| v.as_tensor().clone()).collect();
        let output = forecast(&history, &tensors, lookback, horizon)?;
        let matrix = synthesis(lookback + horizon, 3);
        let mut expected = vec![];
        let mut stitched_widths = vec![];
        for row in 0..batch * channels {
            let mut flat = vec![];
            for (index, (&width, past)) in widths.iter().zip(&history).enumerate() {
                let level = if index == 0 { 3 } else { index };
                let prefix = lookback >> level;
                let past_width = past.dim(2)?;
                flat.extend(
                    past.flatten_all()?.to_vec1::<f32>()?
                        [row * past_width..row * past_width + prefix]
                        .iter()
                        .map(|&x| f64::from(x)),
                );
                flat.extend(
                    data(batch * channels * width)[row * width..(row + 1) * width]
                        .iter()
                        .map(|&x| f64::from(x)),
                );
                if row == 0 {
                    stitched_widths.push(prefix + width);
                }
            }
            expected.extend(apply(&matrix, &flat)[lookback..].iter().copied());
        }
        close(&output.flatten_all()?.to_vec1::<f32>()?, &expected, false);
        let gradients = output.affine(1., -0.3)?.sqr()?.mean_all()?.backward()?;
        for (index, variable) in predicted.iter().enumerate() {
            let level = if index == 0 { 3 } else { index };
            let offset = stitched_widths[..index].iter().sum::<usize>() + (lookback >> level);
            let mut expected_grad = vec![];
            for row in 0..batch * channels {
                for (col, _) in matrix[lookback]
                    .iter()
                    .enumerate()
                    .skip(offset)
                    .take(widths[index])
                {
                    expected_grad.push(
                        (0..horizon)
                            .map(|t| {
                                matrix[lookback + t][col] * 2. * (expected[row * horizon + t] - 0.3)
                                    / expected.len() as f64
                            })
                            .sum(),
                    );
                }
            }
            close(
                &gradients
                    .get(variable)
                    .unwrap()
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                &expected_grad,
                true,
            );
        }
        for time in 0..horizon {
            let gradients = output.narrow(2, time, 1)?.sum_all()?.backward()?;
            let total: f32 = predicted
                .iter()
                .filter_map(|v| gradients.get(v))
                .map(|grad| grad.sqr()?.sum_all()?.to_scalar::<f32>())
                .collect::<Result<Vec<_>>>()?
                .iter()
                .sum();
            assert!(
                total > 0.,
                "future {time} detached at L{lookback}/H{horizon}"
            );
        }
    }
    Ok(())
}
