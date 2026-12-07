//! Differentiable FP32 Haar transforms with symmetric end extension.
//!
//! Signals use `[batch, channels, time]`; bands use `[A_J, D_1, ..., D_J]`.
use candle_core::{DType, Result, Tensor};

fn lengths(length: usize, levels: usize) -> Result<Vec<usize>> {
    if length == 0 || levels == 0 || levels >= usize::BITS as usize {
        candle_core::bail!("Haar requires positive length and 1 <= levels < usize::BITS")
    }
    let mut result = vec![length];
    for _ in 0..levels {
        result.push(result.last().unwrap().div_ceil(2));
    }
    Ok(result)
}

fn signal(x: &Tensor) -> Result<(usize, usize, usize)> {
    let shape = x.dims3()?;
    if x.dtype() != DType::F32 || shape.0 == 0 || shape.1 == 0 || shape.2 == 0 {
        candle_core::bail!("Haar requires nonempty FP32 [batch, channels, time]")
    }
    Ok(shape)
}

/// Analyze a signal, duplicating the final sample at each odd-length level.
pub fn dwt(x: &Tensor, levels: usize) -> Result<Vec<Tensor>> {
    let (batch, channels, length) = signal(x)?;
    let sizes = lengths(length, levels)?;
    let mut low = x.clone();
    let mut details = Vec::with_capacity(levels);
    for level in 0..levels {
        let extended = if sizes[level] % 2 == 1 {
            Tensor::cat(&[&low, &low.narrow(2, sizes[level] - 1, 1)?], 2)?
        } else {
            low.clone()
        };
        let pairs = extended
            .contiguous()?
            .reshape((batch, channels, sizes[level + 1], 2))?;
        let even = pairs.narrow(3, 0, 1)?.squeeze(3)?;
        let odd = pairs.narrow(3, 1, 1)?.squeeze(3)?;
        low = (&even + &odd)?.affine(std::f64::consts::FRAC_1_SQRT_2, 0.)?;
        details.push((&even - &odd)?.affine(std::f64::consts::FRAC_1_SQRT_2, 0.)?);
    }
    let mut bands = vec![low];
    bands.extend(details);
    Ok(bands)
}

/// Synthesize bands and crop the extension at every level to `length`.
pub fn idwt(bands: &[Tensor], length: usize) -> Result<Tensor> {
    let levels = bands.len().saturating_sub(1);
    let sizes = lengths(length, levels)?;
    let (batch, channels, _) = signal(&bands[0])?;
    for (index, band) in bands.iter().enumerate() {
        let level = if index == 0 { levels } else { index };
        if signal(band)? != (batch, channels, sizes[level]) {
            candle_core::bail!("Haar band {index} shape does not match reconstruction length")
        }
    }
    let mut low = bands[0].clone();
    for level in (1..=levels).rev() {
        let even = (&low + &bands[level])?.affine(std::f64::consts::FRAC_1_SQRT_2, 0.)?;
        let odd = (&low - &bands[level])?.affine(std::f64::consts::FRAC_1_SQRT_2, 0.)?;
        low = Tensor::stack(&[even, odd], 3)?
            .flatten_from(2)?
            .narrow(2, 0, sizes[level - 1])?;
    }
    Ok(low)
}

/// Widths of predicted bands, including coefficients crossing the history boundary.
pub fn forecast_lengths(lookback: usize, horizon: usize, levels: usize) -> Result<Vec<usize>> {
    lengths(lookback, levels)?;
    if horizon == 0 {
        candle_core::bail!("Haar forecast horizon must be positive")
    }
    let total = lookback
        .checked_add(horizon)
        .ok_or_else(|| candle_core::Error::Msg("Haar forecast length overflow".into()))?;
    let total_sizes = lengths(total, levels)?;
    Ok(std::iter::once(levels)
        .chain(1..=levels)
        .map(|level| total_sizes[level] - (lookback >> level))
        .collect())
}

/// Stitch complete historical coefficients with predictions and return future `[L,L+H)`.
pub fn forecast(
    history: &[Tensor],
    predicted: &[Tensor],
    lookback: usize,
    horizon: usize,
) -> Result<Tensor> {
    let levels = history.len().saturating_sub(1);
    let widths = forecast_lengths(lookback, horizon, levels)?;
    let history_sizes = lengths(lookback, levels)?;
    if history.len() != predicted.len() {
        candle_core::bail!("Haar history and prediction band counts differ")
    }
    let (batch, channels, _) = signal(&history[0])?;
    let mut stitched = Vec::with_capacity(history.len());
    for (index, (past, future)) in history.iter().zip(predicted).enumerate() {
        let level = if index == 0 { levels } else { index };
        if signal(past)? != (batch, channels, history_sizes[level])
            || signal(future)? != (batch, channels, widths[index])
        {
            candle_core::bail!("Haar forecast band {index} shape mismatch")
        }
        let prefix = lookback >> level;
        stitched.push(if prefix == 0 {
            future.clone()
        } else {
            Tensor::cat(&[&past.narrow(2, 0, prefix)?, future], 2)?
        });
    }
    idwt(&stitched, lookback + horizon)?.narrow(2, lookback, horizon)
}
