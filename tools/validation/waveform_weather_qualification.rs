//! Bounded production CUDA check for an actual frozen Weather C21 tail batch.
//! Compile as a temporary example; do not modify the frozen workspace sources.
use candle_core::{DType, Device, Tensor, Var};
use ferrots_core::config::{ModelSpec, WindowSpec};
use ferrots_nn::{
    Mode, RngStream, dropout,
    model::{ForwardContext, ModelInput},
    waveform::{Waveform, select_edges},
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, error::Error, fs, path::PathBuf, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

// Same elementwise tolerances and denominator convention as waveform_verify.
fn deviation(actual: &Tensor, expected: &Tensor, atol: f64, rtol: f64) -> Result<Value> {
    if actual.shape() != expected.shape() || actual.dtype() != expected.dtype() {
        return Err("qualification tensor shape or dtype mismatch".into());
    }
    let mut maximum = 0.0_f64;
    let mut failed = 0;
    let actual = actual.flatten_all()?.to_vec1::<f32>()?;
    let expected = expected.flatten_all()?.to_vec1::<f32>()?;
    for (a, b) in actual.iter().zip(&expected) {
        let error = (f64::from(*a) - f64::from(*b)).abs();
        failed += usize::from(
            !a.is_finite() || !b.is_finite() || error > atol + rtol * f64::from(*b).abs(),
        );
        maximum = maximum.max(error);
    }
    Ok(
        json!({"max_absolute_error": maximum, "failed_elements": failed,
              "elements": actual.len(), "atol": atol, "rtol": rtol}),
    )
}

fn main() -> Result<()> {
    let directory = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("usage: waveform_weather_qualification OUTPUT_DIR")?,
    );
    let metadata: Value = serde_json::from_slice(&fs::read(directory.join("fixture.json"))?)?;
    let dimension = |name: &str| -> Result<usize> {
        Ok(metadata["config"][name]
            .as_u64()
            .ok_or("missing model dimension")?
            .try_into()?)
    };
    let horizon = dimension("horizon")?;
    let batch = metadata["batch_size"]
        .as_u64()
        .ok_or("missing tail batch")? as usize;
    let forward_id = metadata["forward_id"]
        .as_u64()
        .ok_or("missing forward id")?;
    let windows = metadata["train_windows"]
        .as_u64()
        .ok_or("missing window count")? as usize;
    if dimension("channels")? != 21
        || dimension("lookback")? != 96
        || !matches!((horizon, batch), (96, 24) | (336, 8))
        || metadata["seed"] != 2021
        || metadata["formal_batch_size"] != 32
        || forward_id != windows.div_ceil(32) as u64 - 1
        || batch != (windows - 1) % 32 + 1
    {
        return Err("expected frozen C21 Weather seed2021 H96/B24 or H336/B8 tail".into());
    }
    let device = Device::new_cuda(0)?;
    candle_core::cuda::set_gemm_reduced_precision_f32(false);
    let arrays = candle_core::safetensors::load(directory.join("fixture.safetensors"), &device)?;
    let weights = candle_core::safetensors::load(directory.join("model.safetensors"), &device)?;
    let spec = ModelSpec::Waveform {
        levels: dimension("levels")?,
        node_dim: dimension("node_dim")?,
        width: dimension("width")?,
        top_k: dimension("top_k")?,
        layers: dimension("layers")?,
        dropout: 0.30,
    };
    let window = WindowSpec {
        lookback: 96,
        horizon,
        gap: 0,
        stride: 1,
    };
    let model = Waveform::new(&spec, &window, 21, 2021, &device)?;
    model.load_weights(&weights.into_iter().collect::<BTreeMap<_, _>>())?;
    let history = Var::from_tensor(&arrays["input"])?;
    let context = ForwardContext {
        mode: Mode::Train,
        forward_id,
    };
    device.synchronize()?;
    let begin = Instant::now();
    let (output, trace) =
        model.forward_with_trace(&ModelInput::history(history.as_tensor().clone()), context)?;
    if output.dims() != [batch, horizon, 21] {
        return Err("production forecast shape mismatch".into());
    }
    // TrainingSession differentiates loss.sum and scales by valid_count before Adam.
    let count = output.elem_count() as f64;
    let sum = output.sub(&arrays["target"])?.sqr()?.sum_all()?;
    let loss = sum.affine(1.0 / count, 0.)?;
    let gradients = sum.backward()?;
    device.synchronize()?;
    let seconds = begin.elapsed().as_secs_f64();
    let mut actual = BTreeMap::from([
        ("output".to_owned(), output.detach()),
        ("loss".to_owned(), loss.reshape(1)?.detach()),
        (
            "grad.input".to_owned(),
            gradients
                .get(&history)
                .ok_or("missing input gradient")?
                .affine(1. / count, 0.)?,
        ),
    ]);
    for (name, tensor) in &trace {
        if name.starts_with("graph.") || name.ends_with(".prediction") {
            actual.insert(name.clone(), tensor.detach());
        }
    }
    for (name, variable) in model.named_parameters() {
        let gradient = gradients
            .get(&variable)
            .ok_or_else(|| format!("missing model MSE gradient: {name}"))?;
        actual.insert(
            format!("grad.param.{name}"),
            gradient.affine(1. / count, 0.)?,
        );
    }
    for (band, length) in [12, 48, 24, 12].into_iter().enumerate() {
        let ones = Tensor::ones((batch, 21, length), DType::F32, &device)?;
        let stream = RngStream {
            seed: 2021,
            run_step: forward_id,
            layer_id: 0x5746_0000 + band as u64,
        };
        actual.insert(
            format!("mask.{band}"),
            dropout(&ones, 0.30, Mode::Train, stream)?
                .ne(0_f32)?
                .to_dtype(DType::F32)?,
        );
    }
    // Candle discards gradients of intermediate nodes. Replay the production
    // edge selection with the reference's true MSE upstream selected-edge
    // gradient; the complete production parameter/input gradients are checked
    // independently above. This is a local VJP, not an extracted Rust raw VJP.
    let raw = Var::from_tensor(&trace["graph.raw"].detach())?;
    let (selected, mask) = select_edges(&raw, dimension("top_k")?)?;
    let local_gradients = selected
        .mul(&arrays["grad.graph.selected"])?
        .sum_all()?
        .backward()?;
    let raw_gradient = local_gradients
        .get(&raw)
        .ok_or("missing selected-edge VJP")?;
    actual.insert("grad.graph.raw".into(), raw_gradient.clone());
    let raw_values = raw.flatten_all()?.to_vec1::<f32>()?;
    let mask_values = mask.flatten_all()?.to_vec1::<f32>()?;
    let gradient_values = raw_gradient.flatten_all()?.to_vec1::<f32>()?;
    let mut dropped_positive = 0;
    let mut dropped_nonzero = 0;
    let mut selected_positive = 0;
    let mut selected_nonzero = 0;
    for ((value, mask), gradient) in raw_values.iter().zip(mask_values).zip(gradient_values) {
        if mask == 0. {
            dropped_positive += usize::from(*value > 0.);
            dropped_nonzero += usize::from(gradient != 0.);
        } else if *value > 0. {
            selected_positive += 1;
            selected_nonzero += usize::from(gradient != 0.);
        }
    }
    let graph_passed = dropped_positive > 0
        && dropped_nonzero == 0
        && selected_positive > 0
        && selected_nonzero == selected_positive;
    let mut comparisons = BTreeMap::new();
    for (name, tensor) in &actual {
        let (atol, rtol) = if name.starts_with("mask.") || name == "graph.mask" {
            (0., 0.)
        } else if name.starts_with("grad.") {
            (1e-4, 1e-3)
        } else {
            (1e-5, 1e-4)
        };
        comparisons.insert(
            name.clone(),
            deviation(
                tensor,
                arrays
                    .get(name)
                    .ok_or_else(|| format!("missing reference {name}"))?,
                atol,
                rtol,
            )?,
        );
    }
    let expected_parameter_count = arrays
        .keys()
        .filter(|name| name.starts_with("grad.param."))
        .count();
    let parameter_count = actual
        .keys()
        .filter(|name| name.starts_with("grad.param."))
        .count();
    let passed = graph_passed
        && parameter_count == expected_parameter_count
        && comparisons
            .values()
            .all(|result| result["failed_elements"] == 0);
    let saved: std::collections::HashMap<_, _> = actual.into_iter().collect();
    candle_core::safetensors::save(&saved, directory.join("rust.safetensors"))?;
    let receipt = json!({
        "passed": passed, "horizon": horizon, "batch": batch,
        "fixture": metadata, "comparisons": comparisons,
        "parameter_gradients": parameter_count, "forward_backward_seconds": seconds,
        "gradient_path": "production loss.sum backward / valid_count; no optimizer update",
        "graph": {"passed": graph_passed, "dropped_positive_edges": dropped_positive,
            "dropped_nonzero_gradients": dropped_nonzero, "selected_positive_edges": selected_positive,
            "selected_positive_nonzero_gradients": selected_nonzero,
            "scope": "local production select_edges VJP with Python real MSE selected-edge upstream; full Rust model parameter/input MSE gradients separately compared"},
        "cuda_visible_devices": std::env::var("CUDA_VISIBLE_DEVICES").ok(),
        "nvidia_tf32_override": std::env::var("NVIDIA_TF32_OVERRIDE").ok(),
        "reduced_precision_f32": candle_core::cuda::gemm_reduced_precision_f32(),
    });
    fs::write(
        directory.join("rust-receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&receipt)?);
    if !passed {
        return Err("Weather CUDA qualification failed; receipt and tensors retained".into());
    }
    Ok(())
}
