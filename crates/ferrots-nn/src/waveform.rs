//! Paper-derived WaveForM with a shared adaptive graph and symmetric Haar bands.
//!
//! This independent implementation follows the mathematical conventions recorded in
//! the WaveForM task design. Model input/output use `[batch, time, channels]`.
use crate::{
    Mode, RngStream, dropout,
    model::{ForwardContext, ModelInput},
    train_ops, waveform_haar,
};
use candle_core::{DType, Device, Result, Tensor, Var};
use ferrots_core::{
    config::{ModelSpec, WindowSpec},
    reference_rng::ReferenceRng,
};
use std::collections::BTreeMap;

const KERNELS: [usize; 4] = [2, 3, 6, 7];
pub const DROPOUT_SITE_VERSION: u32 = 1;
type StageObserver<'a> = &'a mut dyn FnMut(&str, bool);

pub struct Waveform {
    pub spec: ModelSpec,
    pub window: WindowSpec,
    pub channels: usize,
    seed: u64,
    weights: BTreeMap<String, Tensor>,
    parameters: Vec<(String, Var)>,
    frozen: bool,
    initialization_rng: ReferenceRng,
}

fn op(value: train_ops::Result<Tensor>) -> Result<Tensor> {
    value.map_err(candle_core::Error::wrap)
}

fn product(dimensions: &[usize]) -> Result<usize> {
    dimensions.iter().try_fold(1usize, |count, &dimension| {
        count
            .checked_mul(dimension)
            .filter(|&size| size <= isize::MAX as usize / size_of::<f32>())
            .ok_or_else(|| candle_core::Error::Msg("WaveForM tensor dimension overflow".into()))
    })
}

/// Select each row's largest edges; equal scores prefer the smaller column index.
///
/// Only index selection is detached. The returned `(selected_values, mask)` keeps
/// the original score graph, including the selected-edge gradient path.
pub fn select_edges(raw: &Tensor, top_k: usize) -> Result<(Tensor, Tensor)> {
    let (rows, columns) = raw.dims2()?;
    if rows == 0 || rows != columns || raw.dtype() != DType::F32 || !(1..=rows).contains(&top_k) {
        candle_core::bail!("WaveForM top-k requires a nonempty square FP32 graph and 1 <= k <= C")
    }
    let values = raw.detach().to_vec2::<f32>()?;
    let mut mask = vec![0f32; product(&[rows, columns])?];
    for (row, values) in values.iter().enumerate() {
        if values.iter().any(|value| !value.is_finite()) {
            candle_core::bail!("WaveForM graph has non-finite scores")
        }
        let mut order: Vec<_> = (0..columns).collect();
        order.sort_unstable_by(|&left, &right| {
            if values[left] == values[right] {
                left.cmp(&right)
            } else {
                values[right].total_cmp(&values[left])
            }
        });
        for &column in &order[..top_k] {
            mask[row * columns + column] = 1.;
        }
    }
    let mask = Tensor::from_vec(mask, (rows, columns), raw.device())?;
    Ok((raw.mul(&mask)?, mask))
}

impl Waveform {
    pub fn new(
        spec: &ModelSpec,
        window: &WindowSpec,
        channels: usize,
        seed: u64,
        device: &Device,
    ) -> Result<Self> {
        let ModelSpec::Waveform {
            levels,
            node_dim,
            width,
            top_k,
            layers,
            dropout,
        } = *spec
        else {
            candle_core::bail!("expected WaveForM configuration")
        };
        if channels == 0
            || window.lookback == 0
            || window.horizon == 0
            || levels == 0
            || levels >= usize::BITS as usize
            || node_dim == 0
            || width == 0
            || !width.is_multiple_of(4)
            || !(1..=channels).contains(&top_k)
            || layers == 0
            || layers > usize::BITS as usize - 3
            || !dropout.is_finite()
            || !(0.0..1.0).contains(&dropout)
        {
            candle_core::bail!("invalid WaveForM dimensions or dropout")
        }
        let maximum_padding = 6usize
            .checked_mul(1usize << (layers - 1))
            .and_then(|padding| padding.checked_add(window.lookback))
            .ok_or_else(|| candle_core::Error::Msg("WaveForM dilation overflow".into()))?;
        product(&[channels, width, maximum_padding])?;
        product(&[channels, channels])?;
        let predicted = waveform_haar::forecast_lengths(window.lookback, window.horizon, levels)?;
        let mut history = Vec::with_capacity(levels);
        let mut length = window.lookback;
        for _ in 0..levels {
            length = length.div_ceil(2);
            history.push(length);
        }
        history.insert(0, length);
        let mut model = Self {
            spec: spec.clone(),
            window: window.clone(),
            channels,
            seed,
            weights: BTreeMap::new(),
            parameters: vec![],
            frozen: false,
            initialization_rng: ReferenceRng::new(seed),
        };
        let node_bound = (3f64.sqrt() * 0.1) as f32;
        for name in ["node.source", "node.target"] {
            model.add_uniform(name, &[channels, node_dim], node_bound, device)?;
        }
        for (band, (&history_width, &prediction_width)) in
            history.iter().zip(&predicted).enumerate()
        {
            let prefix = format!("band.{band}");
            model.add_affine(&format!("{prefix}.input"), 1, width, None, device)?;
            model.add_affine(
                &format!("{prefix}.skip0"),
                history_width,
                width,
                None,
                device,
            )?;
            for layer in 0..layers {
                let name = format!("{prefix}.layer.{layer}");
                for kernel in KERNELS {
                    model.add_affine(
                        &format!("{name}.conv.{kernel}"),
                        width,
                        width / 4,
                        Some(kernel),
                        device,
                    )?;
                }
                for direction in ["plus", "minus"] {
                    for hop in 0..3 {
                        model.add_affine(
                            &format!("{name}.{direction}.{hop}"),
                            width,
                            width,
                            None,
                            device,
                        )?;
                    }
                }
                for projection in ["skip", "res"] {
                    model.add_affine(
                        &format!("{name}.{projection}"),
                        width,
                        width,
                        None,
                        device,
                    )?;
                }
            }
            model.add_affine(&format!("{prefix}.reduce"), width, 1, None, device)?;
            model.add_affine(
                &format!("{prefix}.head"),
                history_width,
                prediction_width,
                None,
                device,
            )?;
        }
        model.parameters.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(model)
    }

    fn add_uniform(
        &mut self,
        name: &str,
        shape: &[usize],
        bound: f32,
        device: &Device,
    ) -> Result<()> {
        let values = (0..product(shape)?)
            .map(|_| self.initialization_rng.uniform(-bound, bound))
            .collect::<Vec<_>>();
        let variable = Var::from_vec(values, shape, device)?;
        self.weights
            .insert(name.into(), variable.as_tensor().clone());
        self.parameters.push((name.into(), variable));
        Ok(())
    }

    fn add_affine(
        &mut self,
        prefix: &str,
        input: usize,
        output: usize,
        kernel: Option<usize>,
        device: &Device,
    ) -> Result<()> {
        let bound = (1. / (product(&[input, kernel.unwrap_or(1)])? as f64).sqrt()) as f32;
        let mut shape = vec![output, input];
        if let Some(kernel) = kernel {
            shape.push(kernel);
        }
        self.add_uniform(&format!("{prefix}.weight"), &shape, bound, device)?;
        self.add_uniform(&format!("{prefix}.bias"), &[output], bound, device)
    }

    fn linear(&self, x: &Tensor, prefix: &str) -> Result<Tensor> {
        op(train_ops::linear(
            x,
            &self.weights[&format!("{prefix}.weight")],
            &self.weights[&format!("{prefix}.bias")],
        ))
    }

    pub fn named_parameters(&self) -> Vec<(String, Var)> {
        self.parameters.clone()
    }
    pub fn weights(&self) -> &BTreeMap<String, Tensor> {
        &self.weights
    }
    pub fn sampling_rng(&self) -> &ReferenceRng {
        &self.initialization_rng
    }
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }
    pub fn load_weights(&self, weights: &BTreeMap<String, Tensor>) -> Result<()> {
        if self.frozen || weights.len() != self.weights.len() {
            candle_core::bail!("invalid WaveForM weight set or frozen model")
        }
        for (name, expected) in &self.weights {
            let value = weights
                .get(name)
                .ok_or_else(|| candle_core::Error::Msg(format!("missing parameter {name}")))?;
            if value.shape() != expected.shape()
                || value.dtype() != DType::F32
                || !value.device().same_device(expected.device())
                || !value
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .iter()
                    .all(|v| v.is_finite())
            {
                candle_core::bail!("parameter schema or value mismatch: {name}")
            }
        }
        for (name, variable) in &self.parameters {
            variable.set(&weights[name])?;
        }
        Ok(())
    }
    pub fn freeze_for_eval(&self) -> Result<Self> {
        Ok(Self {
            spec: self.spec.clone(),
            window: self.window.clone(),
            channels: self.channels,
            seed: self.seed,
            weights: self
                .weights
                .iter()
                .map(|(name, value)| Ok((name.clone(), value.detach().copy()?)))
                .collect::<Result<_>>()?,
            parameters: vec![],
            frozen: true,
            initialization_rng: self.initialization_rng.clone(),
        })
    }

    fn graph(
        &self,
        top_k: usize,
        trace: &mut Option<&mut BTreeMap<String, Tensor>>,
    ) -> Result<Tensor> {
        let source = &self.weights["node.source"];
        let target = &self.weights["node.target"];
        let raw = source
            .matmul(&target.t()?)?
            .sub(&target.matmul(&source.t()?)?)?
            .affine(3., 0.)?
            .tanh()?
            .relu()?;
        let (selected, mask) = select_edges(&raw, top_k)?;
        let with_self = selected.add(&Tensor::eye(self.channels, DType::F32, source.device())?)?;
        let normalized = with_self.broadcast_div(&with_self.sum_keepdim(1)?)?;
        if let Some(trace) = trace {
            trace.insert("graph.raw".into(), raw);
            trace.insert("graph.mask".into(), mask);
            trace.insert("graph.selected".into(), selected);
            trace.insert("graph.normalized".into(), normalized.clone());
        }
        Ok(normalized)
    }

    fn mixhop(&self, z: &Tensor, adjacency: &Tensor, prefix: &str) -> Result<Tensor> {
        let (batch, channels, length, width) = z.dims4()?;
        let mut history = z.clone();
        let mut result = self.linear(&history, &format!("{prefix}.0"))?;
        for hop in 1..3 {
            // H[b,c,t,d] Q[c,n] -> H'[b,n,t,d], without expanding Q per time step.
            let propagated = history
                .permute((0, 3, 2, 1))?
                .contiguous()?
                .reshape((batch * width * length, channels))?
                .matmul(adjacency)?
                .reshape((batch, width, length, channels))?
                .permute((0, 3, 2, 1))?;
            history = z.affine(0.05, 0.)?.add(&propagated.affine(0.95, 0.)?)?;
            result = result.add(&self.linear(&history, &format!("{prefix}.{hop}"))?)?;
        }
        Ok(result)
    }

    fn band_forward(
        &self,
        history: &Tensor,
        adjacency: &Tensor,
        band: usize,
        context: ForwardContext,
        trace: &mut Option<&mut BTreeMap<String, Tensor>>,
    ) -> Result<Tensor> {
        let ModelSpec::Waveform {
            width,
            layers,
            dropout: probability,
            ..
        } = self.spec
        else {
            unreachable!()
        };
        let (batch, channels, length) = history.dims3()?;
        let prefix = format!("band.{band}");
        let mut y = self.linear(&history.unsqueeze(3)?, &format!("{prefix}.input"))?;
        let mut skip = self.linear(history, &format!("{prefix}.skip0"))?;
        if let Some(trace) = trace {
            trace.insert(format!("{prefix}.history"), history.clone());
            trace.insert(format!("{prefix}.Y0"), y.clone());
            trace.insert(format!("{prefix}.S0"), skip.clone());
        }
        for layer in 0..layers {
            let name = format!("{prefix}.layer.{layer}");
            let temporal =
                y.transpose(2, 3)?
                    .contiguous()?
                    .reshape((batch * channels, width, length))?;
            let dilation = 1usize << layer;
            let mut branches = Vec::with_capacity(KERNELS.len());
            for kernel in KERNELS {
                let padding = (kernel - 1) * dilation;
                let zeros = Tensor::zeros(
                    (batch * channels, width, padding),
                    DType::F32,
                    history.device(),
                )?;
                let padded = Tensor::cat(&[&zeros, &temporal], 2)?;
                // Candle 0.11's CUDA Conv1D weight backward sends a transposed
                // noncontiguous kernel to a backend branch that discards its
                // contiguous copy. Explicit columns preserve both derivatives.
                let taps = (0..kernel)
                    .map(|tap| padded.narrow(2, tap * dilation, length))
                    .collect::<Result<Vec<_>>>()?;
                let columns = Tensor::stack(&taps, 3)?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape((batch * channels * length, width * kernel))?;
                let conv = columns
                    .matmul(
                        &self.weights[&format!("{name}.conv.{kernel}.weight")]
                            .reshape((width / 4, width * kernel))?
                            .t()?,
                    )?
                    .broadcast_add(&self.weights[&format!("{name}.conv.{kernel}.bias")])?;
                branches.push(candle_nn::ops::sigmoid(&conv)?.reshape((
                    batch,
                    channels,
                    length,
                    width / 4,
                ))?);
            }
            let z = Tensor::cat(&branches, 3)?;
            let graph = self
                .mixhop(&z, adjacency, &format!("{name}.plus"))?
                .add(&self.mixhop(&z, &adjacency.t()?, &format!("{name}.minus"))?)?;
            skip = skip.affine(0.5, 0.)?.add(
                &self
                    .linear(&z.add(&graph)?.mean(2)?, &format!("{name}.skip"))?
                    .affine(0.5, 0.)?,
            )?;
            y = y.affine(0.5, 0.)?.broadcast_add(
                &self
                    .linear(&skip, &format!("{name}.res"))?
                    .affine(0.5, 0.)?
                    .unsqueeze(2)?,
            )?;
            if let Some(trace) = trace {
                trace.insert(format!("{name}.Z"), z);
                trace.insert(format!("{name}.G"), graph);
                trace.insert(format!("{name}.S"), skip.clone());
                trace.insert(format!("{name}.Y"), y.clone());
            }
        }
        let reduced = self
            .linear(
                &y.broadcast_add(&skip.unsqueeze(2)?)?,
                &format!("{prefix}.reduce"),
            )?
            .squeeze(3)?;
        let dropped = op(dropout(
            &reduced,
            probability,
            context.mode,
            RngStream {
                seed: self.seed,
                run_step: context.forward_id,
                layer_id: 0x5746_0000 + band as u64,
            },
        ))?;
        let prediction = self.linear(&dropped, &format!("{prefix}.head"))?;
        if let Some(trace) = trace {
            trace.insert(format!("{prefix}.prediction"), prediction.clone());
        }
        Ok(prediction)
    }

    pub fn forward(&self, input: &ModelInput, context: ForwardContext) -> Result<Tensor> {
        self.forward_impl(input, context, None, None)
    }
    pub fn forward_with_trace(
        &self,
        input: &ModelInput,
        context: ForwardContext,
    ) -> Result<(Tensor, BTreeMap<String, Tensor>)> {
        let mut trace = BTreeMap::new();
        let output = self.forward_impl(input, context, Some(&mut trace), None)?;
        Ok((output, trace))
    }
    /// Bracket real graph, DWT, GP and IDWT work; `true` starts and `false` ends a stage.
    /// The observer may synchronize CUDA before recording wall time or memory.
    pub fn forward_profiled(
        &self,
        input: &ModelInput,
        context: ForwardContext,
        observer: &mut dyn FnMut(&str, bool),
    ) -> Result<Tensor> {
        self.forward_impl(input, context, None, Some(observer))
    }
    fn forward_impl(
        &self,
        input: &ModelInput,
        context: ForwardContext,
        mut trace: Option<&mut BTreeMap<String, Tensor>>,
        mut observer: Option<StageObserver<'_>>,
    ) -> Result<Tensor> {
        if self.frozen && context.mode != Mode::Eval {
            candle_core::bail!("frozen model requires evaluation mode")
        }
        let ModelSpec::Waveform { levels, top_k, .. } = self.spec else {
            unreachable!()
        };
        let history = if self.frozen {
            input.history.detach()
        } else {
            input.history.clone()
        };
        let (batch, length, channels) = history.dims3()?;
        if batch == 0
            || length != self.window.lookback
            || channels != self.channels
            || history.dtype() != DType::F32
            || !history
                .device()
                .same_device(self.weights["node.source"].device())
        {
            candle_core::bail!("WaveForM history shape/dtype/device mismatch")
        }
        if let Some(observer) = observer.as_mut() {
            observer("dwt", true);
        }
        let bands = waveform_haar::dwt(&history.transpose(1, 2)?, levels)?;
        if let Some(observer) = observer.as_mut() {
            observer("dwt", false);
            observer("graph", true);
        }
        let adjacency = self.graph(top_k, &mut trace)?;
        if let Some(observer) = observer.as_mut() {
            observer("graph", false);
            observer("gp", true);
        }
        let predictions = bands
            .iter()
            .enumerate()
            .map(|(band, history)| {
                self.band_forward(history, &adjacency, band, context, &mut trace)
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(observer) = observer.as_mut() {
            observer("gp", false);
            observer("idwt", true);
        }
        let output = waveform_haar::forecast(&bands, &predictions, length, self.window.horizon)?
            .transpose(1, 2)?;
        if let Some(observer) = observer.as_mut() {
            observer("idwt", false);
        }
        if let Some(trace) = trace {
            trace.insert("output".into(), output.clone());
        }
        Ok(output)
    }
}
