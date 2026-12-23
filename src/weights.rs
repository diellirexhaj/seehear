//! Reads the numbers of a network from a safetensors file, one tensor at a
//! time, and picks the device they run on.

use crate::speech::trial;
use anyhow::{Context as _, Result, bail};
use burn::tensor::{DType, Device, DeviceKind, DeviceType, Tensor, TensorData};
use serde_json::Value;
use std::fs::File;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, PoisonError};

pub struct Weights {
    file: Mutex<File>,
    /// Where the numbers begin, after the table of contents.
    start: u64,
    length: u64,
    table: Value,
    device: Device,
    /// The precision everything is converted to.
    dtype: DType,
}

impl Weights {
    pub fn open(path: &Path, device: &Device, dtype: DType) -> Result<Weights> {
        let mut file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let length = file.metadata()?.len();
        let mut size = [0u8; 8];
        file.read_exact(&mut size)?;
        let size = u64::from_le_bytes(size);
        if size > length.saturating_sub(8).min(100 << 20) {
            bail!("{} is damaged", path.display());
        }
        let mut table = vec![0u8; size as usize];
        file.read_exact(&mut table)?;
        let table =
            serde_json::from_slice(&table).with_context(|| format!("{} is damaged", path.display()))?;
        Ok(Weights { file: Mutex::new(file), start: 8 + size, length, table, device: device.clone(), dtype })
    }

    pub fn get<const D: usize>(&self, name: &str) -> Result<Tensor<D>> {
        let entry = self.table.get(name).with_context(|| format!("the model has no {name}"))?;
        let numbers = |v: &Value| -> Vec<u64> {
            v.as_array().into_iter().flatten().filter_map(Value::as_u64).collect()
        };
        let shape: Vec<usize> = numbers(&entry["shape"]).into_iter().map(|n| n as usize).collect();
        let dtype = match entry["dtype"].as_str() {
            Some("F32") => DType::F32,
            Some("F16") => DType::F16,
            other => bail!("{name} has the unknown type {other:?}"),
        };
        let [from, to] = numbers(&entry["data_offsets"])[..] else { bail!("{name} is damaged") };
        let expected = shape.iter().product::<usize>() * if dtype == DType::F32 { 4 } else { 2 };
        if shape.len() != D || to < from || self.start + to > self.length || (to - from) as usize != expected
        {
            bail!("{name} is damaged");
        }
        let mut bytes = vec![0u8; expected];
        {
            let mut file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
            file.seek(SeekFrom::Start(self.start + from))?;
            file.read_exact(&mut bytes)?;
        }
        let data = TensorData::from_bytes_vec(bytes, shape, dtype);
        Ok(Tensor::from_data(data, (&self.device, self.dtype)))
    }
}

/// The fastest device that works, and how precisely it should count: a
/// graphics card of any brand, else the processor. `SEEHEAR_DEVICE=cpu` leaves
/// the graphics card alone, `SEEHEAR_DEVICE=full` makes it count in full
/// precision.
pub fn device() -> (Device, DType) {
    let processor = (Device::flex(), DType::F32);
    let wish = std::env::var("SEEHEAR_DEVICE").unwrap_or_default().to_ascii_lowercase();
    if wish == "cpu" || CARD.load(Ordering::Relaxed) == FAILED {
        return processor;
    }
    // Without this, the graphics library takes settings from the folder that the
    // agent works in.
    use burn::cubecl::config::{CubeClRuntimeConfig, RuntimeConfig as _};
    CubeClRuntimeConfig::try_set(CubeClRuntimeConfig::default());
    let find = || {
        let expected = trial(&processor.0, processor.1).ok()?;
        let there: Vec<Device> = Device::enumerate(DeviceType::Wgpu).into_iter().collect();
        // Software that only pretends to be a graphics card is not asked for.
        let kinds = [DeviceKind::DiscreteGpu(0), DeviceKind::IntegratedGpu(0), DeviceKind::VirtualGpu(0)];
        for card in kinds.into_iter().map(Device::wgpu).filter(|card| there.contains(card)) {
            // Half precision is enough for these networks and needs half the memory.
            let half = wish != "full" && card.supports_dtype(DType::F16);
            for dtype in half.then_some(DType::F16).into_iter().chain([DType::F32]) {
                if trial(&card, dtype).is_ok_and(|answer| mistake(&answer, &expected) < 0.05) {
                    return Some((card, dtype));
                }
            }
        }
        None
    };
    // A broken driver ends in a panic there; the processor always works.
    let Some(found) = std::panic::catch_unwind(find).ok().flatten() else { return processor };
    CARD.store(IN_USE, Ordering::Relaxed);
    found
}

/// How far the worst number is off, compared with the usual size.
fn mistake(answer: &[f32], expected: &[f32]) -> f32 {
    let usual = (expected.iter().map(|x| x * x).sum::<f32>() / expected.len() as f32).sqrt();
    let off = answer.iter().zip(expected).map(|(a, b)| (a - b).abs());
    // Written so that numbers that are none count as wrong.
    if answer.len() != expected.len() || answer.iter().any(|x| !x.is_finite()) {
        return f32::INFINITY;
    }
    off.fold(0.0, f32::max) / usual
}

/// Where words are written down, for people.
pub fn place() -> &'static str {
    match device() {
        (device, _) if device == Device::flex() => "the processor",
        (_, DType::F16) => "the graphics card",
        _ => "the graphics card, in full precision",
    }
}

/// Whether there is a graphics card that works.
pub fn on_card() -> bool {
    device().0 != Device::flex()
}

static CARD: AtomicU8 = AtomicU8::new(0);
const IN_USE: u8 = 1;
const FAILED: u8 = 2;

/// Something went wrong. If that was on the graphics card, it is left alone
/// from now on, and another try is worth it.
pub fn give_up_card() -> bool {
    CARD.compare_exchange(IN_USE, FAILED, Ordering::Relaxed, Ordering::Relaxed).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn file(dir: &crate::TestDir, table: &str, numbers: &[f32]) -> PathBuf {
        let mut bytes = (table.len() as u64).to_le_bytes().to_vec();
        bytes.extend(table.as_bytes());
        bytes.extend(numbers.iter().flat_map(|n| n.to_le_bytes()));
        let path = dir.0.join("weights");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn reads_a_tensor() {
        let dir = crate::TestDir::new("tensor");
        let table = r#"{"a":{"dtype":"F32","shape":[2,2],"data_offsets":[4,20]}}"#;
        let file = file(&dir, table, &[9.0, 1.0, 2.0, 3.0, 4.0]);
        let weights = Weights::open(&file, &Device::flex(), DType::F32).unwrap();
        let a = weights.get::<2>("a").unwrap().try_into_vec_as::<f32>().unwrap();
        assert_eq!(a, [1.0, 2.0, 3.0, 4.0]);
        assert!(weights.get::<1>("a").is_err());
        assert!(weights.get::<2>("b").is_err());
    }

    #[test]
    fn there_is_always_a_device() {
        let expected = trial(&Device::flex(), DType::F32).unwrap();
        let (found, dtype) = device();
        let off = mistake(&trial(&found, dtype).unwrap(), &expected);
        println!("{found:?} {dtype:?} is off by {off}");
        assert!(off < 0.05);
        // The network must not answer the same to everything, or this proves nothing.
        assert!(mistake(&expected[1000..2000], &expected[..1000]) > 0.5);
        assert!(mistake(&[f32::NAN], &[1.0]) > 1.0);
        // A card that failed is left alone from then on.
        CARD.store(IN_USE, Ordering::Relaxed);
        assert!(give_up_card());
        assert!(!give_up_card());
        assert_eq!(device().0, Device::flex());
    }

    #[test]
    fn damaged_files_are_refused() {
        let dir = crate::TestDir::new("damaged");
        let path = file(&dir, r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#, &[1.0]);
        assert!(Weights::open(&path, &Device::flex(), DType::F32).unwrap().get::<1>("a").is_err());
        std::fs::write(&path, "").unwrap();
        assert!(Weights::open(&path, &Device::flex(), DType::F32).is_err());
        std::fs::write(&path, [255u8; 20]).unwrap();
        assert!(Weights::open(&path, &Device::flex(), DType::F32).is_err());
    }
}
