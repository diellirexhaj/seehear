//! Reads the numbers of a network from a safetensors file, one tensor at a
//! time, and picks the device they run on.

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
    pub dtype: DType,
}

impl Weights {
    pub fn open(path: &Path, device: &Device) -> Result<Weights> {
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
        Ok(Weights {
            file: Mutex::new(file),
            start: 8 + size,
            length,
            table,
            device: device.clone(),
            dtype: precision(device),
        })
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

/// The fastest device that works: a graphics card of any brand, else the
/// processor. `SEEHEAR_DEVICE=cpu` leaves the graphics card alone.
pub fn device() -> Device {
    let unwanted = std::env::var("SEEHEAR_DEVICE").is_ok_and(|wish| wish.eq_ignore_ascii_case("cpu"));
    if unwanted || CARD.load(Ordering::Relaxed) == FAILED {
        return Device::flex();
    }
    // Without this, the graphics library takes settings from the folder that the
    // agent works in.
    use burn::cubecl::config::{CubeClRuntimeConfig, RuntimeConfig as _};
    CubeClRuntimeConfig::try_set(CubeClRuntimeConfig::default());
    let find = || {
        let there: Vec<Device> = Device::enumerate(DeviceType::Wgpu).into_iter().collect();
        // Software that only pretends to be a graphics card is not asked for.
        [DeviceKind::DiscreteGpu(0), DeviceKind::IntegratedGpu(0), DeviceKind::VirtualGpu(0)]
            .into_iter()
            .map(Device::wgpu)
            .find(|device| there.contains(device) && counts_right(device))
    };
    // A broken driver ends in a panic there; the processor always works.
    let Some(card) = std::panic::catch_unwind(find).ok().flatten() else { return Device::flex() };
    CARD.store(IN_USE, Ordering::Relaxed);
    card
}

/// Whether there is a graphics card that works.
pub fn on_card() -> bool {
    device() != Device::flex()
}

static CARD: AtomicU8 = AtomicU8::new(0);
const IN_USE: u8 = 1;
const FAILED: u8 = 2;

/// Something went wrong. If that was on the graphics card, it is left alone
/// from now on, and another try is worth it.
pub fn give_up_card() -> bool {
    CARD.compare_exchange(IN_USE, FAILED, Ordering::Relaxed, Ordering::Relaxed).is_ok()
}

fn counts_right(device: &Device) -> bool {
    let numbers = TensorData::new((0..64).map(|n| n as f32 / 8.0).collect::<Vec<_>>(), [8, 8]);
    let run = |device: &Device| {
        let a = Tensor::<2>::from_data(numbers.clone(), (device, precision(device)));
        a.clone().matmul(a.transpose()).try_into_vec_as::<f32>()
    };
    match (run(device), run(&Device::flex())) {
        (Ok(a), Ok(b)) => a.iter().zip(&b).all(|(a, b)| (a - b).abs() <= 0.02 * b.abs() + 0.1),
        _ => false,
    }
}

/// Half precision is enough for these networks and needs half the memory. Only
/// processors are slower with it.
fn precision(device: &Device) -> DType {
    let half = *device != Device::flex() && device.supports_dtype(DType::F16);
    if half { DType::F16 } else { DType::F32 }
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
        let weights = Weights::open(&file, &Device::flex()).unwrap();
        let a = weights.get::<2>("a").unwrap().try_into_vec_as::<f32>().unwrap();
        assert_eq!(a, [1.0, 2.0, 3.0, 4.0]);
        assert!(weights.get::<1>("a").is_err());
        assert!(weights.get::<2>("b").is_err());
    }

    #[test]
    fn there_is_always_a_device() {
        assert!(counts_right(&Device::flex()));
        assert!(counts_right(&device()));
        // A card that failed is left alone from then on.
        CARD.store(IN_USE, Ordering::Relaxed);
        assert!(give_up_card());
        assert!(!give_up_card());
        assert_eq!(device(), Device::flex());
    }

    #[test]
    fn damaged_files_are_refused() {
        let dir = crate::TestDir::new("damaged");
        let path = file(&dir, r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#, &[1.0]);
        assert!(Weights::open(&path, &Device::flex()).unwrap().get::<1>("a").is_err());
        std::fs::write(&path, "").unwrap();
        assert!(Weights::open(&path, &Device::flex()).is_err());
        std::fs::write(&path, [255u8; 20]).unwrap();
        assert!(Weights::open(&path, &Device::flex()).is_err());
    }
}
