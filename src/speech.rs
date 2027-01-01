//! Writes down what is said, with Whisper, on this computer: on the graphics
//! card if there is one, else on the processor. Nothing has to be installed.

use crate::weights::Weights;
use anyhow::{Context as _, Result, bail};
use burn::tensor::module::{attention, conv1d, embedding, layer_norm, linear};
use burn::tensor::ops::{AttentionModuleOptions, ConvOptions};
use burn::tensor::{DType, Device, Int, Tensor, TensorData, activation::gelu};
use rustfft::{FftPlanner, num_complex::Complex};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

pub const RATE: u32 = 16_000;
const FFT: usize = 400;
const HOP: usize = 160;
/// Whisper always looks at 30 seconds, 100 steps each.
const WINDOW: usize = 3000;
const LONGEST: usize = 224;
/// Silence that is left after the end when a shorter window is enough.
const SPARE: usize = 500;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Line {
    pub from: f64,
    pub to: f64,
    pub text: String,
}

#[derive(Deserialize)]
struct Config {
    encoder_layers: usize,
    encoder_attention_heads: usize,
    decoder_layers: usize,
    decoder_attention_heads: usize,
    num_mel_bins: usize,
    max_target_positions: usize,
}

struct Linear {
    weight: Tensor<2>,
    bias: Option<Tensor<1>>,
}

impl Linear {
    fn load(w: &Weights, name: &str, bias: bool) -> Result<Linear> {
        // The file has the output side first, the library the input side.
        let weight = w.get::<2>(&format!("{name}.weight"))?.transpose();
        let bias = if bias { Some(w.get(&format!("{name}.bias"))?) } else { None };
        Ok(Linear { weight, bias })
    }

    fn run(&self, x: Tensor<3>) -> Tensor<3> {
        linear(x, self.weight.clone(), self.bias.clone())
    }
}

struct Norm(Tensor<1>, Tensor<1>);

impl Norm {
    fn load(w: &Weights, name: &str) -> Result<Norm> {
        let part = |part: &str| w.get::<1>(&format!("{name}.{part}")).map(|t| t.cast(DType::F32));
        Ok(Norm(part("weight")?, part("bias")?))
    }

    /// Always in full precision, as in the original: squares get too large for
    /// half precision.
    fn run(&self, x: Tensor<3>) -> Tensor<3> {
        let dtype = x.dtype();
        layer_norm(x.cast(DType::F32), self.0.clone(), Some(self.1.clone()), 1e-5).cast(dtype)
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
}

type KeysValues = (Tensor<4>, Tensor<4>);

impl Attention {
    fn load(w: &Weights, name: &str, heads: usize) -> Result<Attention> {
        let part = |part: &str, bias| Linear::load(w, &format!("{name}.{part}"), bias);
        Ok(Attention {
            q: part("q_proj", true)?,
            k: part("k_proj", false)?,
            v: part("v_proj", true)?,
            out: part("out_proj", true)?,
            heads,
        })
    }

    fn split(&self, x: Tensor<3>) -> Tensor<4> {
        let [b, n, d] = x.dims();
        x.reshape([b, n, self.heads, d / self.heads]).swap_dims(1, 2)
    }

    fn keys_values(&self, x: &Tensor<3>) -> KeysValues {
        (self.split(self.k.run(x.clone())), self.split(self.v.run(x.clone())))
    }

    fn attend(&self, x: Tensor<3>, kv: &KeysValues, causal: bool) -> Tensor<3> {
        let [b, n, d] = x.dims();
        let options = AttentionModuleOptions { is_causal: causal, ..AttentionModuleOptions::default() };
        let mixed = attention(self.split(self.q.run(x)), kv.0.clone(), kv.1.clone(), None, None, options);
        self.out.run(mixed.swap_dims(1, 2).reshape([b, n, d]))
    }
}

struct Layer {
    own: Attention,
    own_norm: Norm,
    cross: Option<(Attention, Norm)>,
    up: Linear,
    down: Linear,
    norm: Norm,
}

impl Layer {
    fn load(w: &Weights, name: &str, heads: usize, cross: bool) -> Result<Layer> {
        let at = |part: &str| format!("{name}.{part}");
        Ok(Layer {
            own: Attention::load(w, &at("self_attn"), heads)?,
            own_norm: Norm::load(w, &at("self_attn_layer_norm"))?,
            cross: match cross {
                true => Some((
                    Attention::load(w, &at("encoder_attn"), heads)?,
                    Norm::load(w, &at("encoder_attn_layer_norm"))?,
                )),
                false => None,
            },
            up: Linear::load(w, &at("fc1"), true)?,
            down: Linear::load(w, &at("fc2"), true)?,
            norm: Norm::load(w, &at("final_layer_norm"))?,
        })
    }

    fn think(&self, x: Tensor<3>) -> Tensor<3> {
        let inner = gelu(self.up.run(self.norm.run(x.clone())));
        x + self.down.run(inner)
    }
}

struct Special {
    start: u32,
    end: u32,
    transcribe: u32,
    no_times: u32,
    languages: Vec<(u32, String)>,
}

pub struct Whisper {
    config: Config,
    device: Device,
    dtype: DType,
    conv: [(Tensor<3>, Tensor<1>); 2],
    places: Tensor<2>,
    encoder: Vec<Layer>,
    encoder_norm: Norm,
    words: Tensor<2>,
    word_places: Tensor<2>,
    decoder: Vec<Layer>,
    decoder_norm: Norm,
    filters: Vec<Vec<f32>>,
    vocabulary: Vocabulary,
    special: Special,
    never: Vec<u32>,
    not_first: Vec<u32>,
}

/// What the decoder remembers while it writes one window.
struct Memory {
    cross: Vec<KeysValues>,
    own: Vec<Option<KeysValues>>,
    length: usize,
}

struct Attempt {
    tokens: Vec<u32>,
    average: f64,
    silent: f32,
}

impl Whisper {
    /// Loads a model folder as Hugging Face has it: config.json,
    /// generation_config.json, tokenizer.json and model.safetensors.
    pub fn load(dir: &Path, (device, dtype): (Device, DType)) -> Result<Whisper> {
        let read = |name: &str| -> Result<serde_json::Value> {
            let text =
                std::fs::read_to_string(dir.join(name)).with_context(|| format!("{name} is missing"))?;
            serde_json::from_str(&text).with_context(|| format!("{name} is damaged"))
        };
        let config: Config = serde_json::from_value(read("config.json")?)?;
        let generation = read("generation_config.json")?;
        let (vocabulary, names) = vocabulary(&read("tokenizer.json")?)?;
        let id = |name: &str| names.get(name).copied().with_context(|| format!("the model has no {name}"));
        let special = Special {
            start: id("<|startoftranscript|>")?,
            end: id("<|endoftext|>")?,
            transcribe: id("<|transcribe|>").context("models that only know English are not supported")?,
            no_times: id("<|notimestamps|>")?,
            languages: generation["lang_to_id"]
                .as_object()
                .context("models that only know English are not supported")?
                .iter()
                .filter_map(|(k, v)| Some((v.as_u64()? as u32, k.trim_matches(['<', '|', '>']).to_owned())))
                .collect(),
        };
        let list = |name: &str| -> Vec<u32> {
            generation[name]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|v| Some(v.as_u64()? as u32))
                .collect()
        };
        let w = Weights::open(&dir.join("model.safetensors"), &device, dtype)?;
        let layers = |side: &str, n: usize, heads: usize, cross: bool| {
            let one = |i| Layer::load(&w, &format!("model.{side}.layers.{i}"), heads, cross);
            (0..n).map(one).collect::<Result<Vec<_>>>()
        };
        let conv = |name: &str| -> Result<_> {
            Ok((
                w.get(&format!("model.encoder.{name}.weight"))?,
                w.get(&format!("model.encoder.{name}.bias"))?,
            ))
        };
        Ok(Whisper {
            conv: [conv("conv1")?, conv("conv2")?],
            places: w.get("model.encoder.embed_positions.weight")?,
            encoder: layers("encoder", config.encoder_layers, config.encoder_attention_heads, false)?,
            encoder_norm: Norm::load(&w, "model.encoder.layer_norm")?,
            words: w.get("model.decoder.embed_tokens.weight")?,
            word_places: w.get("model.decoder.embed_positions.weight")?,
            decoder: layers("decoder", config.decoder_layers, config.decoder_attention_heads, true)?,
            decoder_norm: Norm::load(&w, "model.decoder.layer_norm")?,
            dtype,
            filters: mel_filters(config.num_mel_bins),
            vocabulary,
            special,
            never: list("suppress_tokens"),
            not_first: list("begin_suppress_tokens"),
            device,
            config,
        })
    }

    /// Where the model is.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The first run is slow on a graphics card, because it prepares every
    /// step. This does that before there is anything to hear.
    pub fn warm_up(&self) -> Result<()> {
        if self.device == Device::flex() {
            return Ok(());
        }
        let quiet = self.mel(&[0.0; 16_000]);
        for window in [1000, 2000, WINDOW] {
            let mut memory = self.hear(&quiet, 0, window)?;
            self.write(&mut memory, &[self.special.start, self.special.transcribe, self.special.no_times])?;
            for _ in 0..2 {
                self.write(&mut memory, &[self.special.end])?;
            }
        }
        Ok(())
    }

    /// Writes down everything in these samples (16 kHz, one channel). `on_line`
    /// gets every line as soon as it is there, together with the time up to
    /// which everything has been heard; it returns false to stop. The answer is
    /// the language, or none if nobody speaks.
    pub fn write_down(
        &self,
        samples: &[f32],
        worth: &dyn Fn(f64, f64) -> bool,
        on_line: &mut dyn FnMut(&[Line], f64) -> bool,
    ) -> Result<Option<String>> {
        let mel = self.mel(samples);
        let steps = samples.len() / HOP;
        let mut language: Option<(u32, String)> = None;
        let mut seek = 0;
        // Less than a third of a second holds no word.
        while seek + 30 < steps {
            let from = seek as f64 / 100.0;
            let to = (from + 30.0).min(steps as f64 / 100.0);
            if !worth(from, to) {
                seek += WINDOW;
                if !on_line(&[], to) {
                    break;
                }
                continue;
            }
            let size = (steps - seek).min(WINDOW);
            // A short rest needs no 30 seconds. If that goes wrong, all of it.
            // Few different sizes, because the graphics card prepares for each.
            let short = (size + SPARE).next_multiple_of(1000);
            let mut attempt = None;
            for window in [short, WINDOW] {
                if window > WINDOW || attempt.is_some() {
                    continue;
                }
                let memory = self.hear(&mel, seek, window)?;
                if language.is_none() {
                    language = Some(self.language(&memory)?);
                }
                let tongue = language.as_ref().map(|l| l.0).unwrap_or_default();
                attempt = self.best(&memory, tongue, size, window == WINDOW)?;
            }
            let attempt = attempt.context("no answer from the model")?;
            if attempt.silent > 0.6 && attempt.average < -1.0 {
                seek += size;
                if !on_line(&[], to) {
                    break;
                }
                continue;
            }
            let (lines, used) = self.lines(&attempt.tokens, from, size);
            seek += used.max(20);
            if !on_line(&lines, (seek as f64 / 100.0).min(to)) {
                break;
            }
        }
        Ok(language.map(|l| l.1))
    }

    /// Splits the answer at its time marks. Also says how far it got.
    fn lines(&self, tokens: &[u32], start: f64, size: usize) -> (Vec<Line>, usize) {
        let zero = self.special.no_times + 1;
        let end = start + size as f64 / 100.0;
        let mut lines = Vec::new();
        let mut from = start;
        let mut text: Vec<u32> = Vec::new();
        let mut last = None;
        let mut add = |from: f64, to: f64, text: &mut Vec<u32>| {
            let words = self.text(text);
            text.clear();
            if !words.is_empty() {
                lines.push(Line { from, to: to.min(end).max(from), text: words });
            }
        };
        for &token in tokens {
            if token < zero {
                text.push(token);
                continue;
            }
            let at = (start + f64::from(token - zero) * 0.02).min(end);
            if text.is_empty() {
                from = at;
            } else {
                add(from, at, &mut text);
                last = Some(at);
                from = at;
            }
        }
        // Two marks at the end: the speech goes on, continue from there. A line
        // without its end mark is heard again, unless it is the only one.
        let n = tokens.len();
        let goes_on = n >= 2 && tokens[n - 1] >= zero && tokens[n - 2] >= zero;
        if !text.is_empty() && last.is_none() {
            add(from, end, &mut text);
            return (lines, size);
        }
        match last {
            Some(at) if goes_on || !text.is_empty() => (lines, ((at - start) * 100.0).round() as usize),
            _ => (lines, size),
        }
    }

    fn text(&self, tokens: &[u32]) -> String {
        let bytes: Vec<u8> =
            tokens.iter().filter_map(|t| self.vocabulary.get(t)).flatten().copied().collect();
        String::from_utf8_lossy(&bytes).split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// Runs the listening half of the network on 30 seconds.
    fn hear(&self, mel: &Mel, seek: usize, window: usize) -> Result<Memory> {
        let bins = self.config.num_mel_bins;
        let mut part = Vec::with_capacity(bins * window);
        for row in &mel.rows {
            part.extend((seek..seek + window).map(|i| row.get(i).copied().unwrap_or(mel.quiet)));
        }
        let data = TensorData::new(part, [1, bins, window]);
        let mut x = Tensor::<3>::from_data(data, (&self.device, self.dtype));
        for (stride, (weight, bias)) in (1..).zip(&self.conv) {
            let options = ConvOptions::new([stride], [1], [1], 1);
            x = gelu(conv1d(x, weight.clone(), Some(bias.clone()), options));
        }
        let places = self.places.clone().narrow(0, 0, window / 2).unsqueeze();
        let mut x = x.swap_dims(1, 2) + places;
        for layer in &self.encoder {
            let normed = layer.own_norm.run(x.clone());
            let kv = layer.own.keys_values(&normed);
            x = layer.think(x + layer.own.attend(normed, &kv, false));
        }
        let x = self.encoder_norm.run(x);
        let attentions = self.decoder.iter().filter_map(|l| l.cross.as_ref());
        let cross: Vec<_> = attentions.map(|(attention, _)| attention.keys_values(&x)).collect();
        Ok(Memory { own: vec![None; cross.len()], cross, length: 0 })
    }

    /// Feeds tokens to the writing half; one row of scores per token.
    fn write(&self, memory: &mut Memory, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let n = tokens.len();
        if memory.length + n > self.config.max_target_positions {
            bail!("the text is longer than the model can remember");
        }
        let ids = TensorData::new(tokens.iter().map(|t| *t as i32).collect::<Vec<_>>(), [1, n]);
        let ids = Tensor::<2, Int>::from_data(ids, (&self.device, DType::I32));
        let places = self.word_places.clone().narrow(0, memory.length, n).unsqueeze();
        let mut x = embedding(self.words.clone(), ids) + places;
        for (i, layer) in self.decoder.iter().enumerate() {
            let normed = layer.own_norm.run(x.clone());
            let (mut k, mut v) = layer.own.keys_values(&normed);
            if let Some((old_k, old_v)) = memory.own[i].take() {
                k = Tensor::cat(vec![old_k, k], 2);
                v = Tensor::cat(vec![old_v, v], 2);
            }
            let kv = (k, v);
            // Several tokens at once only come first, so nothing is before them.
            x = x + layer.own.attend(normed, &kv, n > 1);
            memory.own[i] = Some(kv);
            if let Some((attention, norm)) = &layer.cross {
                x = x.clone() + attention.attend(norm.run(x), &memory.cross[i], false);
            }
            x = layer.think(x);
        }
        memory.length += n;
        let x = self.decoder_norm.run(x);
        let scores = linear(x, self.words.clone().transpose(), None);
        let all = scores.try_into_vec_as::<f32>().map_err(|e| anyhow::anyhow!("the model failed: {e}"))?;
        Ok(all.chunks(all.len() / n).map(<[f32]>::to_vec).collect())
    }

    fn fresh(&self, memory: &Memory) -> Memory {
        Memory { cross: memory.cross.clone(), own: vec![None; memory.cross.len()], length: 0 }
    }

    fn language(&self, memory: &Memory) -> Result<(u32, String)> {
        let scores = self.write(&mut self.fresh(memory), &[self.special.start])?.swap_remove(0);
        let best = self
            .special
            .languages
            .iter()
            .max_by(|a, b| scores[a.0 as usize].total_cmp(&scores[b.0 as usize]))
            .context("the model knows no language")?;
        Ok(best.clone())
    }

    /// Tries again with a little chance in it when the answer goes in circles
    /// or the model is unsure, as the original does.
    /// Without `patient`, one doubtful answer is enough to give up.
    fn best(&self, memory: &Memory, language: u32, size: usize, patient: bool) -> Result<Option<Attempt>> {
        let mut dice = Dice(0x2545_f491_4f6c_dd1d);
        let mut kept: Option<Attempt> = None;
        for heat in [0.0, 0.2, 0.5, 0.8] {
            let attempt = self.attempt(memory, language, heat, size, &mut dice)?;
            let circles = circles(&attempt.tokens);
            let silent = attempt.silent > 0.6;
            if !circles && (attempt.average > -1.0 || silent) {
                return Ok(Some(attempt));
            }
            if !patient {
                return Ok(None);
            }
            if !circles && kept.as_ref().is_none_or(|k| attempt.average > k.average) {
                kept = Some(attempt);
            }
        }
        // Still in circles every time: that is noise, not speech.
        Ok(Some(kept.unwrap_or(Attempt { tokens: Vec::new(), average: -9.0, silent: 1.0 })))
    }

    fn attempt(
        &self,
        memory: &Memory,
        language: u32,
        heat: f32,
        size: usize,
        dice: &mut Dice,
    ) -> Result<Attempt> {
        let s = &self.special;
        let mut memory = self.fresh(memory);
        let mut first = self.write(&mut memory, &[s.start, language, s.transcribe])?;
        let mut scores = first.swap_remove(2);
        let mut silence = first.swap_remove(0);
        log_softmax(&mut silence);
        let silent = silence[s.no_times as usize - 1].exp();
        let mut tokens: Vec<u32> = Vec::new();
        let mut sum = 0.0;
        while tokens.len() < LONGEST {
            self.rules(&mut scores, &tokens, size);
            log_softmax(&mut scores);
            let next = if heat == 0.0 { highest(&scores) } else { dice.pick(&scores, heat) };
            sum += f64::from(scores[next as usize]);
            if next == s.end {
                break;
            }
            tokens.push(next);
            scores = self.write(&mut memory, &[next])?.swap_remove(0);
        }
        Ok(Attempt { average: sum / (tokens.len() + 1) as f64, tokens, silent })
    }

    /// Time marks come in pairs, never go back, and the text starts with one.
    fn rules(&self, scores: &mut [f32], tokens: &[u32], size: usize) {
        const NO: f32 = f32::NEG_INFINITY;
        let zero = self.special.no_times as usize + 1;
        for &t in &self.never {
            scores[t as usize] = NO;
        }
        // No time after the end of the sound; one step is 0.02 seconds.
        let latest = (zero + size / 2 + 1).min(scores.len());
        scores[latest..].fill(NO);
        // Everything between the end mark and the first time is a command.
        scores[self.special.end as usize + 1..zero].fill(NO);
        if tokens.is_empty() {
            for &t in &self.not_first {
                scores[t as usize] = NO;
            }
            scores[..zero].fill(NO);
            scores[zero + 51..].fill(NO);
            return;
        }
        let mark = |back: usize| tokens.len() >= back && tokens[tokens.len() - back] as usize >= zero;
        if mark(1) {
            if tokens.len() < 2 || mark(2) {
                scores[zero..].fill(NO);
            } else {
                scores[..self.special.end as usize].fill(NO);
            }
        }
        if let Some(&last) = tokens.iter().rev().find(|&&t| t as usize >= zero) {
            let least = if mark(1) && !mark(2) { last as usize } else { last as usize + 1 };
            let least = least.min(scores.len());
            scores[zero..least].fill(NO);
        }
        // More likely a time than any single word: then it is a time.
        let top = scores[..zero].iter().copied().fold(NO, f32::max);
        let highest = scores[zero..].iter().copied().fold(NO, f32::max);
        if highest > NO {
            let all = highest + scores[zero..].iter().map(|s| (s - highest).exp()).sum::<f32>().ln();
            if all > top {
                scores[..zero].fill(NO);
            }
        }
    }

    fn mel(&self, samples: &[f32]) -> Mel {
        mel(samples, &self.filters)
    }
}

/// Text in circles repeats the same few words over and over.
fn circles(tokens: &[u32]) -> bool {
    if tokens.len() < 24 {
        return false;
    }
    let groups: std::collections::HashSet<&[u32]> = tokens.windows(3).collect();
    tokens.len() as f64 / groups.len() as f64 > 2.2
}

fn highest(scores: &[f32]) -> u32 {
    let best = scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
    best.map_or(0, |(i, _)| i as u32)
}

fn log_softmax(scores: &mut [f32]) {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum = top + scores.iter().map(|s| (s - top).exp()).sum::<f32>().ln();
    scores.iter_mut().for_each(|s| *s -= sum);
}

struct Dice(u64);

impl Dice {
    /// The next number from 0 to 1.
    fn roll(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn pick(&mut self, scores: &[f32], heat: f32) -> u32 {
        let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weight = |s: f32| f64::from(((s - top) / heat).exp());
        let mut left = self.roll() * scores.iter().map(|&s| weight(s)).sum::<f64>();
        for (i, &s) in scores.iter().enumerate() {
            left -= weight(s);
            if left <= 0.0 && s > f32::NEG_INFINITY {
                return i as u32;
            }
        }
        highest(scores)
    }
}

type Vocabulary = HashMap<u32, Vec<u8>>;

/// Makes up a small network that is built like the real one.
struct MadeUp<'a> {
    dice: Dice,
    device: &'a Device,
    dtype: DType,
}

impl MadeUp<'_> {
    const WIDTH: usize = 128;

    /// Sized so that values stay about as large from step to step.
    fn numbers(&mut self, count: usize, inputs: usize) -> Vec<f32> {
        let size = (12.0 / inputs as f64).sqrt();
        (0..count).map(|_| ((self.dice.roll() - 0.5) * size) as f32).collect()
    }

    fn tensor<const D: usize>(&mut self, shape: [usize; D], inputs: usize) -> Tensor<D> {
        let data = TensorData::new(self.numbers(shape.iter().product(), inputs), shape);
        Tensor::from_data(data, (self.device, self.dtype))
    }

    fn linear(&mut self, from: usize, to: usize) -> Linear {
        Linear { weight: self.tensor([from, to], from), bias: Some(self.tensor([to], to)) }
    }

    fn norm(&mut self) -> Norm {
        let (scale, shift) = (self.tensor([Self::WIDTH], 12), self.tensor([Self::WIDTH], 100));
        Norm(scale.cast(DType::F32) + 1.0, shift.cast(DType::F32))
    }

    fn attention(&mut self) -> Attention {
        let mut one = || self.linear(Self::WIDTH, Self::WIDTH);
        Attention { q: one(), k: one(), v: one(), out: one(), heads: 4 }
    }

    fn layer(&mut self, cross: bool) -> Layer {
        Layer {
            own: self.attention(),
            own_norm: self.norm(),
            cross: cross.then(|| (self.attention(), self.norm())),
            up: self.linear(Self::WIDTH, 4 * Self::WIDTH),
            down: self.linear(4 * Self::WIDTH, Self::WIDTH),
            norm: self.norm(),
        }
    }

    fn whisper(&mut self) -> Whisper {
        const WIDTH: usize = MadeUp::WIDTH;
        let config = Config {
            encoder_layers: 2,
            encoder_attention_heads: 4,
            decoder_layers: 2,
            decoder_attention_heads: 4,
            num_mel_bins: 80,
            max_target_positions: 16,
        };
        Whisper {
            conv: [
                (self.tensor([WIDTH, 80, 3], 240), self.tensor([WIDTH], WIDTH)),
                (self.tensor([WIDTH, WIDTH, 3], 3 * WIDTH), self.tensor([WIDTH], WIDTH)),
            ],
            places: self.tensor([500, WIDTH], 12),
            encoder: vec![self.layer(false), self.layer(false)],
            encoder_norm: self.norm(),
            words: self.tensor([1000, WIDTH], 12),
            word_places: self.tensor([16, WIDTH], 12),
            decoder: vec![self.layer(true), self.layer(true)],
            decoder_norm: self.norm(),
            filters: Vec::new(),
            vocabulary: Vocabulary::new(),
            special: Special { start: 0, end: 0, transcribe: 0, no_times: 0, languages: Vec::new() },
            never: Vec::new(),
            not_first: Vec::new(),
            device: self.device.clone(),
            dtype: self.dtype,
            config,
        }
    }
}

/// What a small made-up network answers. A device that gets this right can be
/// trusted with the real one.
pub fn trial(device: &Device, dtype: DType) -> Result<Vec<f32>> {
    let mut made_up = MadeUp { dice: Dice(7), device, dtype };
    let whisper = made_up.whisper();
    let rows = (0..80).map(|_| made_up.numbers(1000, 12)).collect();
    let mut memory = whisper.hear(&Mel { rows, quiet: 0.0 }, 0, 1000)?;
    let mut answer = whisper.write(&mut memory, &[1, 20, 300])?;
    for token in [4, 500] {
        answer.extend(whisper.write(&mut memory, &[token])?);
    }
    Ok(answer.concat())
}

/// The bytes behind every token, and the numbers of the special ones. GPT-2
/// writes bytes that are no letters as other characters; this turns them back.
fn vocabulary(tokenizer: &serde_json::Value) -> Result<(Vocabulary, HashMap<String, u32>)> {
    let plain = |b: u8| matches!(b, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
    let mut bytes: HashMap<char, u8> = HashMap::new();
    let mut other = 256u32;
    for b in 0..=255u8 {
        if plain(b) {
            bytes.insert(char::from(b), b);
        } else {
            bytes.insert(char::from_u32(other).expect("a letter"), b);
            other += 1;
        }
    }
    let words = tokenizer["model"]["vocab"].as_object().context("tokenizer.json has no words")?;
    let special: HashMap<String, u32> = tokenizer["added_tokens"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|t| Some((t["content"].as_str()?.to_owned(), t["id"].as_u64()? as u32)))
        .collect();
    let vocabulary = words
        .iter()
        .filter(|(word, _)| !special.contains_key(*word))
        .filter_map(|(word, id)| {
            Some((id.as_u64()? as u32, word.chars().filter_map(|c| bytes.get(&c).copied()).collect()))
        })
        .collect::<HashMap<_, _>>();
    if vocabulary.is_empty() || special.is_empty() {
        bail!("tokenizer.json is damaged");
    }
    Ok((vocabulary, special))
}

struct Mel {
    rows: Vec<Vec<f32>>,
    quiet: f32,
}

/// Triangular filters, evenly spaced on the scale Whisper was trained with.
fn mel_filters(count: usize) -> Vec<Vec<f32>> {
    let to_mel = |f: f64| {
        if f < 1000.0 { f * 3.0 / 200.0 } else { 15.0 + (f / 1000.0).ln() * 27.0 / 6.4f64.ln() }
    };
    let to_hz = |m: f64| {
        if m < 15.0 { m * 200.0 / 3.0 } else { 1000.0 * ((m - 15.0) * 6.4f64.ln() / 27.0).exp() }
    };
    let top = to_mel(f64::from(RATE) / 2.0);
    let edges: Vec<f64> = (0..count + 2).map(|i| to_hz(top * i as f64 / (count + 1) as f64)).collect();
    edges
        .windows(3)
        .map(|e| {
            (0..=FFT / 2)
                .map(|k| {
                    let f = k as f64 * f64::from(RATE) / FFT as f64;
                    let slope = ((f - e[0]) / (e[1] - e[0])).min((e[2] - f) / (e[2] - e[1])).max(0.0);
                    (slope * 2.0 / (e[2] - e[0])) as f32
                })
                .collect()
        })
        .collect()
}

fn mel(samples: &[f32], filters: &[Vec<f32>]) -> Mel {
    let fft = FftPlanner::<f32>::new().plan_fft_forward(FFT);
    let window: Vec<f32> =
        (0..FFT).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / FFT as f32).cos()).collect();
    // Only the part of every filter that is not zero.
    let filters: Vec<(usize, &[f32])> = filters
        .iter()
        .map(|f| {
            let from = f.iter().position(|&x| x > 0.0).unwrap_or(0);
            let to = f.iter().rposition(|&x| x > 0.0).map_or(from, |i| i + 1);
            (from, &f[from..to])
        })
        .collect();
    let steps = samples.len() / HOP;
    let mut rows = vec![Vec::with_capacity(steps); filters.len()];
    let half = FFT as isize / 2;
    let last = samples.len() as isize - 1;
    let mut data = vec![Complex::new(0.0, 0.0); FFT];
    let mut top = -10f32;
    for step in 0..steps {
        for (i, d) in data.iter_mut().enumerate() {
            // Mirrored at the start; silence follows after the end.
            let at = ((step * HOP) as isize + i as isize - half).abs();
            let x = if at <= last { samples[at as usize] } else { 0.0 };
            *d = Complex::new(x * window[i], 0.0);
        }
        fft.process(&mut data);
        let power: Vec<f32> = data[..=FFT / 2].iter().map(|c| c.norm_sqr()).collect();
        for (row, (from, filter)) in rows.iter_mut().zip(&filters) {
            let sum: f32 = filter.iter().zip(&power[*from..]).map(|(a, b)| a * b).sum();
            let value = sum.max(1e-10).log10();
            top = top.max(value);
            row.push(value);
        }
    }
    let scale = |x: f32| (x.max(top - 8.0) + 4.0) / 4.0;
    rows.iter_mut().flatten().for_each(|x| *x = scale(*x));
    Mel { rows, quiet: scale(-10.0) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_filters_are_those_of_whisper() {
        // Values from the table that comes with the original (80 bands).
        let filters = mel_filters(80);
        assert_eq!(filters.len(), 80);
        assert!((filters[0][1] - 0.024_862_6).abs() < 1e-5, "{}", filters[0][1]);
        assert!((filters[1][2] - 0.022_872_7).abs() < 1e-3, "{}", filters[1][2]);
        assert!(filters.iter().all(|f| f.iter().any(|&x| x > 0.0)));
    }

    #[test]
    fn repeated_words_are_circles() {
        let song: Vec<u32> = (0..60).map(|i| i % 4).collect();
        assert!(circles(&song));
        let speech: Vec<u32> = (0..60).map(|i| i * i % 97).collect();
        assert!(!circles(&speech));
        assert!(!circles(&[1, 1, 1, 1]));
    }

    #[test]
    fn letters_come_back_from_tokens() {
        let json = serde_json::json!({
            "model": {"vocab": {"\u{120}caf": 0, "\u{c3}\u{a9}": 1}},
            "added_tokens": [{"content": "<|endoftext|>", "id": 2}],
        });
        let (words, special) = vocabulary(&json).unwrap();
        let bytes: Vec<u8> = [0, 1].iter().flat_map(|i| words[i].clone()).collect();
        assert_eq!(String::from_utf8(bytes).unwrap(), " café");
        assert_eq!(special["<|endoftext|>"], 2);
    }

    #[test]
    fn chance_prefers_what_is_likely() {
        let mut scores = vec![0.0, 5.0, f32::NEG_INFINITY];
        log_softmax(&mut scores);
        assert!((scores.iter().map(|s| s.exp()).sum::<f32>() - 1.0).abs() < 1e-5);
        let mut dice = Dice(7);
        let picks: Vec<u32> = (0..200).map(|_| dice.pick(&scores, 0.8)).collect();
        assert!(picks.iter().filter(|&&p| p == 1).count() > 190);
        assert!(!picks.contains(&2));
    }
}
