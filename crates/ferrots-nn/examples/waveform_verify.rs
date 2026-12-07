//! Compare a paper-derived Python fixture with the production CUDA model.
use candle_core::{Device, Tensor, Var};
use ferrots_core::config::{ModelSpec, WindowSpec};
use ferrots_nn::{
    model::{ForwardContext, ModelInput},
    waveform::{Waveform, select_edges},
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, error::Error, fs, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn deviation(
    actual: &Tensor,
    expected: &Tensor,
    atol: f64,
    rtol: f64,
    name: &str,
) -> Result<(f64, usize)> {
    assert_eq!(actual.shape(), expected.shape(), "{name}");
    let actual = actual.flatten_all()?.to_vec1::<f32>()?;
    let expected = expected.flatten_all()?.to_vec1::<f32>()?;
    let mut maximum = 0.0_f64;
    let mut failed = 0;
    for (index, (a, b)) in actual.into_iter().zip(expected).enumerate() {
        let difference = (f64::from(a) - f64::from(b)).abs();
        assert!(
            a.is_finite() && b.is_finite(),
            "non-finite tensor value in {name}[{index}]"
        );
        failed += usize::from(difference > atol + rtol * f64::from(b).abs());
        maximum = maximum.max(difference);
    }
    Ok((maximum, failed))
}

fn close(actual: &Tensor, expected: &Tensor, atol: f64, rtol: f64, name: &str) -> Result<f64> {
    let (maximum, failed) = deviation(actual, expected, atol, rtol, name)?;
    assert_eq!(failed, 0, "{name}: max absolute error {maximum}");
    Ok(maximum)
}

fn fixture(path: &Path, device: &Device) -> Result<Value> {
    let metadata: Value = serde_json::from_slice(&fs::read(path.join("fixture.json"))?)?;
    let dimensions = |name: &str| -> Result<usize> {
        Ok(metadata["config"][name]
            .as_u64()
            .ok_or_else(|| format!("missing {name}"))?
            .try_into()?)
    };
    let model = ModelSpec::Waveform {
        levels: dimensions("levels")?,
        node_dim: dimensions("node_dim")?,
        width: dimensions("width")?,
        top_k: dimensions("top_k")?,
        layers: dimensions("layers")?,
        dropout: 0.0,
    };
    let window = WindowSpec {
        lookback: dimensions("lookback")?,
        horizon: dimensions("horizon")?,
        gap: 0,
        stride: 1,
    };
    let weights = candle_core::safetensors::load(path.join("model.safetensors"), device)?;
    let arrays = candle_core::safetensors::load(path.join("fixture.safetensors"), device)?;
    let model = Waveform::new(&model, &window, dimensions("channels")?, 2021, device)?;
    model.load_weights(&weights.into_iter().collect::<BTreeMap<_, _>>())?;
    let history = Var::from_tensor(&arrays["input"])?;
    let input = ModelInput::history(history.as_tensor().clone());
    let (prediction, trace) = model.forward_with_trace(&input, ForwardContext::evaluation())?;
    let mut errors = BTreeMap::new();
    for (name, expected) in &arrays {
        if name.starts_with("graph.") || name.starts_with("band.") {
            let actual = trace
                .get(name)
                .ok_or_else(|| format!("missing trace {name}"))?;
            errors.insert(name, close(actual, expected, 1e-5, 1e-4, name)?);
        }
    }
    assert!(!errors.is_empty(), "no intermediate tensors were compared");
    let output_error = close(&prediction, &arrays["output"], 1e-5, 1e-4, "output")?;
    let loss = prediction.sub(&arrays["target"])?.sqr()?.mean_all()?;
    let loss_error = close(&loss.reshape(1)?, &arrays["loss"], 1e-5, 1e-4, "loss")?;
    let grads = loss.backward()?;
    let input_error = close(
        grads.get(&history).ok_or("missing history gradient")?,
        &arrays["grad.input"],
        1e-4,
        1e-3,
        "input gradient",
    )?;
    let mut gradient_errors = BTreeMap::new();
    let mut gradient_failures = BTreeMap::new();
    let mut nonzero = 0;
    for (name, parameter) in model.named_parameters() {
        let gradient = grads
            .get(&parameter)
            .ok_or_else(|| format!("missing MSE gradient {name}"))?;
        let expected = arrays
            .get(&format!("grad.param.{name}"))
            .ok_or_else(|| format!("missing reference gradient {name}"))?;
        let (error, failures) = deviation(gradient, expected, 1e-4, 1e-3, &name)?;
        if failures != 0 {
            gradient_failures.insert(name.clone(), failures);
        }
        let magnitude = gradient.abs()?.max_all()?.to_scalar::<f32>()?;
        nonzero += usize::from(magnitude > 0.0);
        if name.starts_with("node.") && dimensions("channels")? > 1 {
            assert!(magnitude > 0.0, "selected graph edges must reach {name}");
        }
        gradient_errors.insert(name, error);
    }
    assert_eq!(
        gradient_errors.len(),
        arrays
            .keys()
            .filter(|k| k.starts_with("grad.param."))
            .count()
    );
    Ok(
        json!({"fixture": path, "dimensions": metadata, "forward_errors": errors,
        "output_error": output_error, "loss_error": loss_error, "input_gradient_error": input_error,
        "gradient_errors": gradient_errors,
        "passed": gradient_failures.is_empty(), "gradient_failures": gradient_failures,
        "nonzero_gradient_tensors": nonzero}),
    )
}

fn edge_selection(device: &Device) -> Result<Value> {
    let raw = Var::from_slice(
        &[1_f32, 1., 1., 0.25, 0.75, 0.75, 0.4, 0.4, 0.25],
        (3, 3),
        device,
    )?;
    let expected = Tensor::from_slice(&[1_f32, 1., 0., 0., 1., 1., 1., 1., 0.], (3, 3), device)?;
    let (selected, mask) = select_edges(&raw, 2)?;
    close(&mask, &expected, 0., 0., "stable top-k mask")?;
    close(&selected, &raw.mul(&expected)?, 0., 0., "selected values")?;
    let gradients = selected.sum_all()?.backward()?;
    close(
        gradients.get(&raw).ok_or("missing edge gradient")?,
        &expected,
        0.,
        0.,
        "edge gradient",
    )?;
    Ok(
        json!({"stable_tie_index_order": true, "selected_gradients": 6, "dropped_zero_gradients": 3}),
    )
}

#[cfg(feature = "cuda")]
fn profile(device: &Device) -> Result<Value> {
    use candle_core::DType;
    use candle_core::cuda_backend::cudarc::driver::{result, sys};
    use ferrots_nn::Mode;
    use std::time::Instant;

    fn used(pool: sys::CUmemoryPool, attr: sys::CUmemPool_attribute) -> Result<u64> {
        let mut bytes = 0_u64;
        // SAFETY: the device owns this live pool and both queried attributes use uint64_t.
        unsafe { result::mem_pool::get_attribute(pool, attr, (&mut bytes as *mut u64).cast())? };
        Ok(bytes)
    }

    fn reset(pool: sys::CUmemoryPool) -> Result<()> {
        let mut zero = 0_u64;
        // SAFETY: resetting USED_MEM_HIGH changes only accounting on the live pool.
        unsafe {
            result::mem_pool::set_attribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
                (&mut zero as *mut u64).cast(),
            )?
        };
        Ok(())
    }

    let stream = device.as_cuda_device()?.cuda_stream();
    assert!(
        stream.context().has_async_alloc(),
        "CUDA async-pool accounting is unavailable"
    );
    // SAFETY: the stream's device outlives every measurement below.
    let pool = unsafe { result::device::get_mem_pool(stream.context().cu_device())? };
    let spec = ModelSpec::Waveform {
        levels: 3,
        node_dim: 40,
        width: 32,
        top_k: 6,
        layers: 3,
        dropout: 0.30,
    };
    let mut cases = vec![];
    for (dataset, channels, horizon) in [
        ("ett", 7, 96),
        ("ett", 7, 720),
        ("weather", 21, 96),
        ("weather", 21, 720),
        ("cement", 18, 15),
        ("cement", 18, 60),
    ] {
        let window = WindowSpec {
            lookback: 96,
            horizon,
            gap: 0,
            stride: 1,
        };
        let model = Waveform::new(&spec, &window, channels, 2021, device)?;
        let input = ModelInput::history(Tensor::ones((32, 96, channels), DType::F32, device)?);
        let context = ForwardContext {
            mode: Mode::Train,
            forward_id: 1,
        };
        drop(
            model
                .forward(&input, context)?
                .affine(1., -0.2)?
                .sqr()?
                .mean_all()?
                .backward()?,
        );
        device.synchronize()?;
        let mut timing = None;
        let mut measurements = BTreeMap::new();
        let mut observe = |phase: &str, entered: bool| -> Result<()> {
            device.synchronize()?;
            if entered {
                let baseline = used(
                    pool,
                    sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                )?;
                reset(pool)?;
                timing = Some((baseline, Instant::now()));
            } else {
                let (baseline, start) = timing.take().ok_or("missing phase entry")?;
                let seconds = start.elapsed().as_secs_f64();
                let peak = used(
                    pool,
                    sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
                )?;
                measurements.insert(phase.to_owned(), json!({"seconds": seconds,
                    "baseline_bytes": baseline, "peak_bytes": peak, "peak_increment_bytes": peak.saturating_sub(baseline)}));
            }
            Ok(())
        };
        let mut status = Ok(());
        let result = model.forward_profiled(&input, context, &mut |phase, entered| {
            if status.is_ok() {
                status = observe(phase, entered);
            }
        })?;
        status?;
        assert_eq!(result.dims(), [32, horizon, channels]);
        assert!(
            measurements.contains_key("graph")
                && measurements.contains_key("dwt")
                && measurements.contains_key("idwt")
        );
        let frozen = model.freeze_for_eval()?;
        drop(frozen.forward(&input, ForwardContext::evaluation())?);
        device.synchronize()?;
        let start = Instant::now();
        for _ in 0..8 {
            drop(frozen.forward(&input, ForwardContext::evaluation())?);
        }
        device.synchronize()?;
        cases.push(json!({"dataset": dataset, "lookback": 96, "horizon": horizon, "channels": channels,
            "batch": 32, "phases": measurements, "evaluation_forward_seconds_per_batch": start.elapsed().as_secs_f64() / 8.}));
    }
    Ok(
        json!({"scope": "synchronized forward phases with autograd recording, CUDA async-pool high watermark",
        "synthetic_shape_matched_input": true, "phases_are_not_additive": true, "cases": cases}),
    )
}

#[cfg(not(feature = "cuda"))]
fn profile(_: &Device) -> Result<Value> {
    Err("phase profiling requires a CUDA build".into())
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.is_empty() {
        return Err("provide at least one generated WaveForM fixture directory".into());
    }
    let device = Device::new_cuda(0)?;
    if args.len() == 1 && args[0] == "--profile" {
        println!("{}", serde_json::to_string_pretty(&profile(&device)?)?);
    } else {
        let reports = args
            .iter()
            .map(|p| fixture(Path::new(p), &device))
            .collect::<Result<Vec<_>>>()?;
        println!(
            "{}",
            serde_json::to_string_pretty(
                &json!({"edge_probe": edge_selection(&device)?, "fixtures": reports})
            )?
        );
        if reports.iter().any(|report| report["passed"] != true) {
            return Err("WaveForM gradient tolerances exceeded; see the comparison report".into());
        }
    }
    Ok(())
}
