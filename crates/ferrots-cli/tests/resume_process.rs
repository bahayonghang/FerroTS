mod common;
use candle_core::{DType, Device, Tensor};
use ferrots_core::config::{Activation, Config, MissingMode, ModelSpec, SplitSpec};
use ferrots_data::batch::Dataset;
use ferrots_nn::{Mode, RngStream, model::ForwardContext};
use ferrots_train::{checkpoint, session::TrainingState, trainer::DeviceBatch};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};
type R = Result<(), Box<dyn std::error::Error>>;

fn fixture(
    device: &str,
    accumulation: usize,
    empty: bool,
    ties: bool,
    informer: bool,
) -> (PathBuf, Config) {
    let model = if informer {
        ModelSpec::Informer {
            d_model: 8,
            n_heads: 2,
            d_ff: 16,
            e_layers: 2,
            d_layers: 1,
            factor: if ties { 4 } else { 1 },
            // Zero learning rate does not freeze BatchNorm running statistics.
            // The strict-tie case therefore disables distillation; the eight
            // continuation cases above keep BatchNorm and sparse sampling on.
            distil: !ties,
            label_len: if ties { 2 } else { 4 },
            dropout: 0.1,
            activation: Activation::Gelu,
        }
    } else {
        ModelSpec::Itransformer {
            d_model: 8,
            n_heads: 2,
            d_ff: 16,
            e_layers: 2,
            dropout: 0.1,
            activation: Activation::Gelu,
            use_norm: true,
        }
    };
    let (root, mut c) = common::fixture(model);
    let mut csv = "date,x,y\n".to_owned();
    for i in 0..30 {
        let y = if empty && i < 16 && i % 4 == 3 {
            String::new()
        } else {
            (i as f32 * 0.3).sin().to_string()
        };
        csv.push_str(&format!(
            "2024-01-{:02} 00:00:00,{},{}\n",
            i + 1,
            i as f32 * 0.2,
            y
        ));
    }
    fs::write(&c.data.path, csv).unwrap();
    c.data.target_columns = vec!["y".into()];
    c.data.split = SplitSpec::Rows {
        train_end: 16,
        validation_end: 23,
        test_end: 30,
    };
    c.window.lookback = if informer && !ties {
        if empty { 5 } else { 8 }
    } else if empty {
        1
    } else {
        2
    };
    c.window.horizon = 1;
    c.window.stride = if empty { 2 } else { 1 };
    c.data.missing.mode = MissingMode::Causal;
    c.data.missing.max_stale_seconds = if informer && empty { 2 * 86400 } else { 0 };
    c.train.device = device.into();
    c.train.accumulation_steps = accumulation;
    c.train.batch_size = if empty { 1 } else { 3 };
    c.train.max_epochs = 12;
    c.train.patience = 12;
    if ties {
        c.train.learning_rate = 1e-45;
        c.train.patience = 2;
    }
    common::write_config(&root, &c);
    (root, c)
}
fn run_dir(summary: &Value) -> PathBuf {
    PathBuf::from(summary["run_dir"].as_str().unwrap())
}
fn train(root: &Path, name: &str, steps: Option<usize>) -> Value {
    let config = root.join("config.toml");
    let mut args = vec![
        "train",
        "--config",
        config.to_str().unwrap(),
        "--run-id",
        name,
    ];
    let count = steps.map(|n| n.to_string());
    if let Some(n) = &count {
        args.extend(["--stop-after-steps", n]);
    }
    common::json(&args)
}
fn resume(path: &Path, steps: Option<usize>) -> Value {
    let mut args = vec!["resume", "--checkpoint", path.to_str().unwrap()];
    let count = steps.map(|n| n.to_string());
    if let Some(n) = &count {
        args.extend(["--stop-after-steps", n]);
    }
    common::json(&args)
}
fn tensor_error(a: &Tensor, b: &Tensor, tolerance: f64) -> Result<f64, Box<dyn std::error::Error>> {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.dtype(), b.dtype());
    let a = a.flatten_all()?.to_vec1::<f32>()?;
    let b = b.flatten_all()?.to_vec1::<f32>()?;
    let mut max = 0f64;
    for (x, y) in a.iter().zip(&b) {
        assert!(x.is_finite() && y.is_finite());
        if tolerance == 0. {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        let delta = (*x as f64 - *y as f64).abs();
        assert!(delta <= tolerance, "tensor delta {delta} > {tolerance}");
        max = max.max(delta);
    }
    Ok(max)
}
fn normalized(s: &TrainingState) -> Value {
    let mut v = serde_json::to_value(s).unwrap();
    v["epoch_seconds"] = 0.into();
    v["steady_seconds"] = 0.into();
    v["best_generation"] = s.best_generation.is_some().into();
    for e in v["epochs"].as_array_mut().unwrap() {
        for name in [
            "seconds",
            "train_seconds",
            "validation_seconds",
            "steady_seconds",
        ] {
            e[name] = 0.into();
        }
    }
    v
}
fn compare_json(a: &Value, b: &Value, tolerance: f64) {
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.len(), b.len());
            for (k, v) in a {
                compare_json(v, &b[k], tolerance);
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                compare_json(x, y, tolerance);
            }
        }
        (Value::Number(a), Value::Number(b)) if a.is_f64() || b.is_f64() => assert!(
            (a.as_f64().unwrap() - b.as_f64().unwrap()).abs() <= tolerance,
            "state {a} != {b}"
        ),
        _ => assert_eq!(a, b),
    }
}
fn compare(
    left: &Path,
    right: &Path,
    device: &Device,
) -> Result<Value, Box<dyn std::error::Error>> {
    let a = checkpoint::load(left, device)?;
    let b = checkpoint::load(right, device)?;
    let da = Dataset::load(&a.config.data, &a.config.window, Some(a.scaler.clone()))?;
    let db = Dataset::load(&b.config.data, &b.config.window, Some(b.scaler.clone()))?;
    let sa = checkpoint::load_session(left, &a.config, &da, device, &a.manifest.provenance)?;
    let sb = checkpoint::load_session(right, &b.config, &db, device, &b.manifest.provenance)?;
    let tolerance = if device.is_cpu() { 0. } else { 1e-6 };
    compare_json(&normalized(&sa.state), &normalized(&sb.state), tolerance);
    assert_eq!(
        serde_json::to_value(&sa.scheduler)?,
        serde_json::to_value(&sb.scheduler)?
    );
    assert_eq!(
        serde_json::to_value(sa.rng_state()?)?,
        serde_json::to_value(sb.rng_state()?)?
    );
    assert_eq!(sa.next_entries(), sb.next_entries());
    assert_eq!(
        a.model.weights().keys().collect::<Vec<_>>(),
        b.model.weights().keys().collect::<Vec<_>>()
    );
    let mut max_error = 0f64;
    for (name, t) in a.model.weights() {
        max_error = max_error.max(tensor_error(t, &b.model.weights()[name], tolerance)?);
        let x = sa.optimizer.state(name).unwrap();
        let y = sb.optimizer.state(name).unwrap();
        assert_eq!(x.step, y.step);
        max_error = max_error.max(tensor_error(&x.exp_avg, &y.exp_avg, tolerance)?);
        max_error = max_error.max(tensor_error(&x.exp_avg_sq, &y.exp_avg_sq, tolerance)?);
    }
    let left_buffers = a.model.buffers()?;
    let right_buffers = b.model.buffers()?;
    assert_eq!(
        left_buffers.keys().collect::<Vec<_>>(),
        right_buffers.keys().collect::<Vec<_>>()
    );
    for (name, value) in &left_buffers {
        if value.dtype() == DType::U32 {
            assert_eq!(
                value.flatten_all()?.to_vec1::<u32>()?,
                right_buffers[name].flatten_all()?.to_vec1::<u32>()?,
                "{name}"
            );
        } else {
            max_error = max_error.max(tensor_error(value, &right_buffers[name], tolerance)?);
        }
    }
    let entries = if sa.next_entries().is_empty() {
        vec![da.index.order(1)[0]]
    } else {
        sa.next_entries().to_vec()
    };
    let batch = DeviceBatch::from_host(&da.batch(&entries)?, device)?;
    let pa = sa.model.forward_with_context(
        &batch.input,
        ForwardContext {
            mode: Mode::Train,
            forward_id: sa.state.next_forward_id,
        },
    )?;
    let pb = sb.model.forward_with_context(
        &batch.input,
        ForwardContext {
            mode: Mode::Train,
            forward_id: sb.state.next_forward_id,
        },
    )?;
    max_error = max_error.max(tensor_error(&pa, &pb, tolerance)?);
    max_error = max_error.max(tensor_error(
        &a.model.forward(&batch.input)?,
        &b.model.forward(&batch.input)?,
        tolerance,
    )?);
    for layer_id in 0..9 {
        let ones = Tensor::ones((2, 3, 8), DType::F32, device)?;
        let x = ferrots_nn::dropout(
            &ones,
            0.1,
            Mode::Train,
            RngStream {
                seed: a.config.train.seed,
                run_step: sa.state.next_forward_id,
                layer_id,
            },
        )?;
        let y = ferrots_nn::dropout(
            &ones,
            0.1,
            Mode::Train,
            RngStream {
                seed: b.config.train.seed,
                run_step: sb.state.next_forward_id,
                layer_id,
            },
        )?;
        tensor_error(&x, &y, 0.)?;
    }
    if sa.state.best_generation.is_some() {
        let ra = a.directory.parent().unwrap().parent().unwrap().join("best");
        let rb = b.directory.parent().unwrap().parent().unwrap().join("best");
        let ba = checkpoint::load(&ra, device)?;
        let bb = checkpoint::load(&rb, device)?;
        assert_eq!(ba.manifest.epoch, bb.manifest.epoch);
        for (name, t) in ba.model.weights() {
            max_error = max_error.max(tensor_error(t, &bb.model.weights()[name], tolerance)?);
        }
    }
    Ok(
        json!({"left":a.directory,"right":b.directory,"parameters":a.model.weights().len(),"max_tensor_error":max_error,
        "atol":tolerance,"rtol":0,"optimizer_steps":sa.state.global_optimizer_step,"next_forward_id":sa.state.next_forward_id,
        "phase":sa.state.phase,"epoch":sa.state.epoch,"best_epoch":sa.state.early.best_epoch,"stale":sa.state.early.stale,
        "source_sha256":a.manifest.provenance.source_sha256,"empty_batches_in_completed_epochs":sa.state.epochs.iter().map(|r|r.skipped_empty_batches).sum::<usize>(),
        "scheduler_applied_epoch":sa.scheduler.applied_epoch,"test_windows":sa.state.access.windows[2]}),
    )
}
#[test]
fn dropout_training_matches_across_fresh_cli_processes() -> R {
    recovery_cases(false)
}

#[cfg(feature = "cuda")]
#[test]
fn informer_dropout_sampling_and_batchnorm_match_across_fresh_cli_processes() -> R {
    recovery_cases(true)
}

#[cfg(feature = "cuda")]
#[test]
fn waveform_validation_boundary_matches_across_fresh_cli_processes() -> R {
    let device = Device::new_cuda(0)?;
    let mut config = Config {
        model: ModelSpec::Waveform {
            levels: 3,
            node_dim: 4,
            width: 8,
            top_k: 2,
            layers: 2,
            dropout: 0.3,
        },
        ..Config::default()
    };
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../runs/waveform-development")
        .join(format!("resume-process-cuda-{nonce}"));
    fs::create_dir_all(&root)?;
    eprintln!("WaveForM resume process attempt: {}", root.display());
    config.data.path = root.join("synthetic.csv");
    config.data.cache_dir = root.join("cache");
    config.output.root = root.join("runs");
    config.data.input_columns = vec!["x".into(), "y".into(), "z".into()];
    config.data.target_columns = config.data.input_columns.clone();
    config.data.interval_seconds = 3600;
    config.data.split = SplitSpec::Rows {
        train_end: 33,
        validation_end: 57,
        test_end: 81,
    };
    config.window.lookback = 9;
    config.window.horizon = 15;
    config.train.device = "cuda:0".into();
    config.train.seed = 2021;
    config.train.batch_size = 3;
    config.train.accumulation_steps = 1;
    config.train.max_epochs = 2;
    config.train.patience = 3;
    config.train.learning_rate = 0.001;
    let mut csv = "date,x,y,z\n".to_owned();
    for i in 0..81 {
        let t = i as f64;
        csv.push_str(&format!(
            "2024-01-{:02} {:02}:00:00,{},{},{}\n",
            i / 24 + 1,
            i % 24,
            (t * 0.23).sin() + t * 0.01,
            (t * 0.37).cos() - t * 0.02,
            (t * 0.11).sin() * (t * 0.29).cos()
        ));
    }
    fs::write(&config.data.path, csv)?;
    common::write_config(&root, &config);
    let data = Dataset::load(&config.data, &config.window, None)?;
    assert_eq!(data.index.counts, [10, 10, 10]);
    assert_eq!(data.index.counts[0] % config.train.batch_size, 1);
    let steps_per_epoch = data.index.counts[0].div_ceil(config.train.batch_size);
    // Every CLI invocation is a separate process. Persist all runs under the
    // development evidence directory, including a failed attempt's checkpoints.
    let continuous = train(&root, "continuous", None);
    let paused = train(&root, "interrupted", Some(steps_per_epoch));
    assert_eq!(paused["phase"], "validate");
    assert_eq!(paused["optimizer_steps"], steps_per_epoch);
    assert_eq!(paused["epochs"].as_array().unwrap().len(), 0);
    let freeze = waveform_validation_freeze(&run_dir(&paused).join("last"), &device)?;
    let restored = resume(&run_dir(&paused).join("last"), None);
    for summary in [&continuous, &paused, &restored] {
        assert_eq!(summary["access"]["windows"][2], 0);
    }
    assert_eq!(continuous["epochs"].as_array().unwrap().len(), 2);
    assert_eq!(restored["epochs"].as_array().unwrap().len(), 2);
    let mut comparison = compare(
        &run_dir(&continuous).join("last"),
        &run_dir(&restored).join("last"),
        &device,
    )?;
    assert_eq!(comparison["optimizer_steps"], 2 * steps_per_epoch);
    assert_eq!(comparison["scheduler_applied_epoch"], 1);
    assert_eq!(comparison["test_windows"], 0);
    comparison["pause_phase"] = paused["phase"].clone();
    let best = run_dir(&restored).join("best");
    let evaluation = common::json(&["evaluate", "--checkpoint", best.to_str().unwrap()]);
    let prediction_path = root.join("predictions.csv");
    let prediction = common::json(&[
        "predict",
        "--checkpoint",
        best.to_str().unwrap(),
        "--output",
        prediction_path.to_str().unwrap(),
    ]);
    assert_eq!(evaluation["metrics"], prediction["metrics"]);
    let expected_rows = data.index.counts[2] * config.window.horizon * 3;
    assert_eq!(prediction["prediction_rows"], expected_rows);
    assert_eq!(
        csv::Reader::from_path(&prediction_path)?.records().count(),
        expected_rows
    );
    let future_path = root.join("future.csv");
    let future = common::json(&[
        "predict",
        "--checkpoint",
        best.to_str().unwrap(),
        "--future",
        "--input",
        config.data.path.to_str().unwrap(),
        "--output",
        future_path.to_str().unwrap(),
    ]);
    assert_eq!(future["rows"], 45);
    let mut reader = csv::Reader::from_path(&future_path)?;
    let mut count = 0;
    for row in reader.records() {
        let row = row?;
        assert_eq!(&row[6], "");
        assert_eq!(&row[8], "false");
        assert!(row[7].parse::<f64>()?.is_finite());
        count += 1;
    }
    assert_eq!(count, 45);
    let report = json!({
        "format_version": 1, "model": "waveform", "fresh_cli_processes": true,
        "dtype": "f32", "seed": 2021, "lookback": 9, "horizon": 15,
        "channels": 3, "batch_size": 3, "tail_batch_size": 1,
        "window_counts": data.index.counts, "continuous": continuous,
        "paused": paused, "resumed": restored, "comparison": comparison,
        "validation_freeze": freeze, "evaluation": evaluation,
        "prediction": prediction, "future": future,
    });
    let report_path = root.join("receipt.json");
    fs::write(&report_path, serde_json::to_vec_pretty(&report)?)?;
    eprintln!("WaveForM resume process report: {}", report_path.display());
    Ok(())
}

#[cfg(feature = "cuda")]
fn waveform_validation_freeze(
    path: &Path,
    device: &Device,
) -> Result<Value, Box<dyn std::error::Error>> {
    let loaded = checkpoint::load(path, device)?;
    let data = Dataset::load(
        &loaded.config.data,
        &loaded.config.window,
        Some(loaded.scaler.clone()),
    )?;
    let session = checkpoint::load_session(
        path,
        &loaded.config,
        &data,
        device,
        &loaded.manifest.provenance,
    )?;
    let before = session.snapshot()?;
    let frozen = session.model.freeze_for_eval()?;
    let mut access = session.state.access.clone();
    let validation = ferrots_train::trainer::validation_loss(
        &frozen,
        &data,
        &loaded.config,
        device,
        &mut access,
    )?;
    assert!(validation.is_finite());
    let after = session.snapshot()?;
    for (a, b) in [
        (&before.weights, &after.weights),
        (&before.buffers, &after.buffers),
    ] {
        assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
        for (name, value) in a {
            tensor_error(value, &b[name], 0.)?;
        }
    }
    assert_eq!(before.optimizer.kind, after.optimizer.kind);
    assert_eq!(before.optimizer.groups, after.optimizer.groups);
    assert_eq!(
        before.optimizer.state.keys().collect::<Vec<_>>(),
        after.optimizer.state.keys().collect::<Vec<_>>()
    );
    for (name, value) in &before.optimizer.state {
        let actual = &after.optimizer.state[name];
        assert_eq!(value.step, actual.step);
        tensor_error(&value.exp_avg, &actual.exp_avg, 0.)?;
        tensor_error(&value.exp_avg_sq, &actual.exp_avg_sq, 0.)?;
    }
    assert_eq!(
        serde_json::to_value(&before.trainer)?,
        serde_json::to_value(&after.trainer)?
    );
    assert_eq!(
        serde_json::to_value(&before.scheduler)?,
        serde_json::to_value(&after.scheduler)?
    );
    assert_eq!(
        serde_json::to_value(&before.rng)?,
        serde_json::to_value(&after.rng)?
    );
    assert_eq!(access.windows[2], 0);
    assert_eq!(access.windows[1], data.index.counts[1]);
    Ok(
        json!({"exact_named_state_unchanged": true, "weights": before.weights.len(), "buffers": before.buffers.len(), "optimizer_states": before.optimizer.state.len(), "validation_loss": validation, "validation_windows": access.windows[1], "test_windows": access.windows[2]}),
    )
}

fn recovery_cases(informer: bool) -> R {
    let devices = if cfg!(feature = "cuda") {
        vec!["cuda:0"]
    } else {
        vec!["cpu"]
    };
    let mut cases = vec![];
    for name in devices {
        let device = ferrots_nn::resolve_device(name.parse()?)?;
        for accumulation in [1, 2] {
            for n in [3, 7] {
                for empty in [false, true] {
                    let (root, _) = fixture(name, accumulation, empty, false, informer);
                    let continuous = train(&root, "continuous", Some(2 * n));
                    let paused = train(&root, "interrupted", Some(n));
                    assert_eq!(paused["optimizer_steps"], n);
                    assert_eq!(continuous["optimizer_steps"], 2 * n);
                    let restored = resume(&run_dir(&paused).join("last"), Some(n));
                    assert_eq!(restored["optimizer_steps"], 2 * n);
                    let mut result = compare(
                        &run_dir(&continuous).join("last"),
                        &run_dir(&restored).join("last"),
                        &device,
                    )?;
                    result["device"] = name.into();
                    result["n"] = n.into();
                    result["accumulation"] = accumulation.into();
                    result["empty_labels"] = empty.into();
                    if empty {
                        assert!(
                            result["next_forward_id"].as_u64().unwrap()
                                > result["optimizer_steps"].as_u64().unwrap()
                        );
                    }
                    eprintln!(
                        "resume case device={name} n={n} accumulation={accumulation} empty={empty} passed"
                    );
                    cases.push(result);
                }
            }
            let (root, _) = fixture(name, accumulation, false, true, informer);
            let continuous = train(&root, "continuous", None);
            let n = if accumulation == 1 { 11 } else { 7 };
            let paused = train(&root, "interrupted", Some(n));
            let restored = resume(&run_dir(&paused).join("last"), None);
            assert_eq!(continuous["best_epoch"], 1);
            assert_eq!(continuous["epochs"].as_array().unwrap().len(), 3);
            let mut result = compare(
                &run_dir(&continuous).join("last"),
                &run_dir(&restored).join("last"),
                &device,
            )?;
            assert_eq!(result["stale"], 2);
            assert_eq!(result["scheduler_applied_epoch"], 2);
            result["device"] = name.into();
            result["accumulation"] = accumulation.into();
            result["patience_case"] = true.into();
            cases.push(result);
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join(if informer {
        "../../runs/p3-development"
    } else {
        "../../runs/p2-development"
    });
    fs::create_dir_all(&root)?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let path = root.join(format!(
        "resume-process-{}-{nonce}.json",
        if cfg!(feature = "cuda") {
            "cuda"
        } else {
            "cpu"
        }
    ));
    fs::write(
        &path,
        serde_json::to_vec_pretty(
            &json!({"format_version":1,"fresh_cli_processes":true,"model":if informer {"informer"} else {"itransformer"},"dropout":0.1,"cases":cases}),
        )?,
    )?;
    eprintln!("resume process report: {}", path.display());
    Ok(())
}
