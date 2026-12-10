//! Export the C21 random inputs of the unchanged Rust WaveForM training path.
use candle_core::{DType, Device, Tensor};
use ferrots_core::config::{ModelSpec, WindowSpec};
use ferrots_data::cache::hash_bytes;
use ferrots_nn::{Mode, RngStream, dropout, waveform::Waveform};
use ferrots_train::NamedParams;
use serde_json::{Value, json};
use std::{collections::BTreeMap, error::Error, fs::File, io::Write, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const BATCH: usize = 32;
const CHANNELS: usize = 21;
const LOOKBACK: usize = 96;
const TRAIN_ROWS: usize = 36_887;
const BANDS: [usize; 4] = [12, 48, 24, 12];
const MAX_EPOCHS: usize = 100;

fn initial(horizon: usize, seed: u64) -> Result<Waveform> {
    let spec = ModelSpec::Waveform {
        levels: 3,
        node_dim: 40,
        width: 32,
        top_k: 6,
        layers: 3,
        dropout: 0.30,
    };
    let window = WindowSpec {
        lookback: LOOKBACK,
        horizon,
        gap: 0,
        stride: 1,
    };
    Ok(Waveform::new(&spec, &window, CHANNELS, seed, &Device::Cpu)?)
}

fn order(model: &Waveform, windows: usize, epoch: usize) -> Vec<u8> {
    model
        .sampling_rng()
        .training_permutation(windows, (epoch - 1) as u64)
        .into_iter()
        .flat_map(|index| (index as u64).to_le_bytes())
        .collect()
}

fn masks(windows: usize, seed: u64, epoch: usize) -> Result<Vec<u8>> {
    let batches = windows.div_ceil(BATCH);
    let tail = (windows - 1) % BATCH + 1;
    let inputs = [BATCH, tail]
        .map(|count| {
            BANDS
                .map(|length| Tensor::ones((count, CHANNELS, length), DType::F32, &Device::Cpu))
                .into_iter()
                .collect::<candle_core::Result<Vec<_>>>()
        })
        .into_iter()
        .collect::<candle_core::Result<Vec<_>>>()?;
    let mut bytes = Vec::with_capacity(windows * CHANNELS * LOOKBACK / 8 + 4);
    for batch in 0..batches {
        for (band, input) in inputs[usize::from(batch + 1 == batches)].iter().enumerate() {
            let stream = RngStream {
                seed,
                run_step: ((epoch - 1) * batches + batch) as u64,
                layer_id: 0x5746_0000 + band as u64,
            };
            let mask = dropout(input, 0.30, Mode::Train, stream)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for group in mask.chunks(8) {
                bytes.push(
                    group
                        .iter()
                        .enumerate()
                        .fold(0, |byte, (position, &value)| {
                            byte | (u8::from(value != 0.0) << position)
                        }),
                );
            }
        }
    }
    Ok(bytes)
}

fn export_epoch(
    directory: &Path,
    model: &Waveform,
    horizon: usize,
    windows: usize,
    seed: u64,
    epoch: usize,
) -> Result<Value> {
    let order = order(model, windows, epoch);
    let masks = masks(windows, seed, epoch)?;
    File::create_new(directory.join(format!("order-{epoch}.bin")))?.write_all(&order)?;
    File::create_new(directory.join(format!("masks-{epoch}.bin")))?.write_all(&masks)?;
    Ok(json!({
        "epoch": epoch, "horizon": horizon, "seed": seed, "train_windows": windows,
        "next_forward_id": epoch * windows.div_ceil(BATCH), "order_sha256": hash_bytes(&order),
        "masks_sha256": hash_bytes(&masks), "masks_bytes": masks.len(),
    }))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [action, directory, horizon, windows, seed, extra @ ..] = args.as_slice() else {
        return Err(
            "usage: waveform_weather_rng_export prepare|epoch DIRECTORY HORIZON WINDOWS SEED [EPOCH]"
                .into(),
        );
    };
    let (horizon, windows, seed) = (
        horizon.parse::<usize>()?,
        windows.parse::<usize>()?,
        seed.parse::<u64>()?,
    );
    if ![96, 192, 336, 720].contains(&horizon)
        || !(2021..=2023).contains(&seed)
        || windows != TRAIN_ROWS - LOOKBACK - horizon + 1
    {
        return Err("expected a frozen Weather training profile".into());
    }
    let directory = Path::new(directory);
    let model = initial(horizon, seed)?;
    let report = match (action.as_str(), extra) {
        ("prepare", []) => {
            NamedParams::new(model.named_parameters())?
                .save(directory.join("initial.safetensors"))?;
            serde_json::to_writer(
                File::create_new(directory.join("post-init.json"))?,
                &model.sampling_rng().snapshot(),
            )?;
            let orders: BTreeMap<_, _> = (1..=MAX_EPOCHS)
                .map(|epoch| {
                    (
                        epoch.to_string(),
                        hash_bytes(&order(&model, windows, epoch)),
                    )
                })
                .collect();
            serde_json::to_writer(
                File::create_new(directory.join("epoch-orders.json"))?,
                &orders,
            )?;
            export_epoch(directory, &model, horizon, windows, seed, 1)?
        }
        ("epoch", [epoch]) => {
            let epoch = epoch.parse()?;
            if !(1..=MAX_EPOCHS).contains(&epoch) {
                return Err("epoch is outside 1..=100".into());
            }
            export_epoch(directory, &model, horizon, windows, seed, epoch)?
        }
        _ => return Err("invalid export action or argument count".into()),
    };
    println!("{report}");
    Ok(())
}
