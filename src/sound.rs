//! What there is to hear besides words: loudness, silence, tempo and beat,
//! key, hits, and the moments where the music comes in or drops out. Plain
//! signal processing, no model.

use crate::ffmpeg::{Stream, to_f32};
use crate::sheet::Canvas;
use anyhow::Result;
use ebur128::{EbuR128, Mode};
use rustfft::{Fft, FftPlanner, num_complex::Complex};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

const RATE: u32 = 44_100;
/// 100 steps per second.
const HOP: usize = 441;
const WINDOW: usize = 2048;
const LONG: usize = 8192;
const BANDS: usize = 40;
pub const STEPS: f64 = 100.0;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Sound {
    pub seconds: f64,
    /// Loudness of the whole thing in LUFS; none for silence.
    pub loudness: Option<f64>,
    /// Highest peak in dB; 0 is the limit.
    pub peak: Option<f64>,
    pub silences: Vec<(f64, f64)>,
    pub beat: Option<Beat>,
    pub key: Option<Key>,
    pub events: Vec<Event>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Beat {
    pub bpm: f64,
    pub times: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Key {
    pub name: String,
    pub sure: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Event {
    pub at: f64,
    pub what: What,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum What {
    /// Louder or quieter from here on, by this many decibels.
    Level(f32),
    BassIn,
    BassOut,
    Hit,
}

/// One number of each kind per hundredth of a second.
#[derive(Default)]
struct Curves {
    level: Vec<f32>,
    bass: Vec<f32>,
    onset: Vec<f32>,
}

pub fn listen(path: &Path) -> Result<Sound> {
    let mut stream = Stream::sound(path, RATE, 2, None)?;
    let mut meter = EbuR128::new(2, RATE, Mode::I | Mode::SAMPLE_PEAK)?;
    let mut ear = Ear::new();
    let mut block = vec![0u8; RATE as usize * 8];
    loop {
        let n = stream.fill(&mut block)?;
        let stereo: Vec<f32> = to_f32(&block[..n]).collect();
        let whole = &stereo[..stereo.len() / 2 * 2];
        meter.add_frames_f32(whole)?;
        ear.hear(whole.as_chunks::<2>().0.iter().map(|s| (s[0] + s[1]) / 2.0));
        if n < block.len() {
            break;
        }
    }
    let peak = (0..2).filter_map(|c| meter.sample_peak(c).ok()).fold(0.0, f64::max);
    let mut sound = ear.finish();
    sound.loudness = meter.loudness_global().ok().filter(|l| l.is_finite() && *l > -70.0);
    sound.peak = (peak > 1e-5).then(|| 20.0 * peak.log10());
    Ok(sound)
}

struct Ear {
    fft: Arc<dyn Fft<f32>>,
    long: Arc<dyn Fft<f32>>,
    hann: Vec<f32>,
    long_hann: Vec<f32>,
    /// First and last frequency step of every band.
    bands: Vec<(usize, usize)>,
    waiting: Vec<f32>,
    heard: usize,
    steps: usize,
    last: Vec<f32>,
    curves: Curves,
    chroma: [f64; 12],
}

fn hann(n: usize) -> Vec<f32> {
    (0..n).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n as f32).cos()).collect()
}

fn db(power: f32) -> f32 {
    10.0 * power.max(1e-12).log10()
}

impl Ear {
    fn new() -> Ear {
        let mut planner = FftPlanner::new();
        let step = RATE as f32 / WINDOW as f32;
        // Evenly spaced in pitch between 40 Hz and 16 kHz.
        let edge = |i: usize| 40.0 * 400f32.powf(i as f32 / BANDS as f32) / step;
        let bands = (0..BANDS).map(|i| {
            let low = edge(i).round() as usize;
            (low, (edge(i + 1).round() as usize).max(low + 1))
        });
        Ear {
            fft: planner.plan_fft_forward(WINDOW),
            long: planner.plan_fft_forward(LONG),
            hann: hann(WINDOW),
            long_hann: hann(LONG),
            bands: bands.collect(),
            // Half a window of silence first, so step 0 is centred on time 0.
            waiting: vec![0.0; WINDOW / 2],
            heard: 0,
            steps: 0,
            last: Vec::new(),
            curves: Curves::default(),
            chroma: [0.0; 12],
        }
    }

    fn hear(&mut self, samples: impl Iterator<Item = f32>) {
        let before = self.waiting.len();
        self.waiting.extend(samples);
        self.heard += self.waiting.len() - before;
        self.work();
    }

    fn work(&mut self) {
        let mut at = 0;
        while at + LONG <= self.waiting.len() {
            self.step(at);
            at += HOP;
        }
        self.waiting.drain(..at);
    }

    fn step(&mut self, at: usize) {
        let part = &self.waiting[at..at + WINDOW];
        let centre = &part[(WINDOW - HOP) / 2..(WINDOW + HOP) / 2];
        self.curves.level.push(db(centre.iter().map(|x| x * x).sum::<f32>() / HOP as f32));

        let spectrum = transform(&*self.fft, part, &self.hann);
        let low = (150.0 / (RATE as f32 / WINDOW as f32)) as usize;
        self.curves.bass.push(db(spectrum[1..=low].iter().sum::<f32>() / (WINDOW * WINDOW) as f32 * 4.0));
        let bands: Vec<f32> = self
            .bands
            .iter()
            .map(|&(a, b)| (1.0 + 0.1 * spectrum[a..b].iter().sum::<f32>() / (b - a) as f32).ln())
            .collect();
        let rise = bands.iter().zip(&self.last).map(|(now, last)| (now - last).max(0.0)).sum::<f32>();
        self.curves.onset.push(rise / BANDS as f32);
        self.last = bands;

        if self.steps.is_multiple_of(10) {
            self.notes(at);
        }
        self.steps += 1;
    }

    /// Adds the strongest tones to the twelve notes.
    fn notes(&mut self, at: usize) {
        let spectrum = transform(&*self.long, &self.waiting[at..at + LONG], &self.long_hann);
        let step = f64::from(RATE) / LONG as f64;
        let (from, to) = ((55.0 / step) as usize, (1800.0 / step) as usize);
        let strongest = spectrum[from..to].iter().copied().fold(0.0, f32::max);
        if strongest < 1.0 {
            return;
        }
        let mut tones: Vec<(f64, f64)> = Vec::new();
        for i in from..to {
            let (a, b, c) = (spectrum[i - 1], spectrum[i], spectrum[i + 1]);
            if b > a && b >= c && b > strongest * 0.003 {
                // The true peak lies between the steps.
                let (la, lb, lc) = (a.max(1e-9).ln(), b.ln(), c.max(1e-9).ln());
                let shift = 0.5 * f64::from(la - lc) / f64::from(la - 2.0 * lb + lc).min(-1e-6);
                tones.push(((i as f64 + shift) * step, f64::from((b / strongest).sqrt())));
            }
        }
        for (i, &(pitch, strength)) in tones.iter().enumerate() {
            // Drums and hum live below; those tones only explain others.
            if pitch < 110.0 {
                continue;
            }
            // One string sounds many tones: 3, 5, 6, 7 times as high as itself.
            // Counting those would turn A minor into A major.
            let overtone = |&(low, much): &(f64, f64)| {
                let times = pitch / low;
                let near = (12.0 * (times / times.round()).log2()).abs() < 0.4;
                let other_note = [3.0, 5.0, 6.0, 7.0].contains(&times.round());
                if near && other_note { 2.5 * much / times } else { 0.0 }
            };
            let explained = tones[..i].iter().map(overtone).fold(0.0, f64::max);
            let note = (69.0 + 12.0 * (pitch / 440.0).log2()).round() as i64;
            self.chroma[note.rem_euclid(12) as usize] += (strength - explained).max(0.0);
        }
    }

    fn finish(mut self) -> Sound {
        let seconds = self.heard as f64 / f64::from(RATE);
        self.waiting.extend(std::iter::repeat_n(0.0, LONG));
        self.work();
        let steps = (seconds * STEPS).ceil() as usize;
        let curves = &mut self.curves;
        for curve in [&mut curves.level, &mut curves.bass, &mut curves.onset] {
            curve.truncate(steps);
        }
        // A beat in an hour of different songs means nothing.
        let beat = if seconds <= 900.0 { find_beat(&curves.onset) } else { None };
        let silences = silences(&curves.level);
        let mut events = changes(curves);
        // Into silence and out of it: the silence itself says so.
        events.retain(|e| silences.iter().all(|s| (s.0 - e.at).abs() > 0.4 && (s.1 - e.at).abs() > 0.4));
        // Where everything gets louder, the hit is part of that.
        let single = hits(&curves.onset, &curves.level);
        let alone = |h: &Event| events.iter().all(|e| (e.at - h.at).abs() > 0.15);
        let single: Vec<Event> = single.into_iter().filter(alone).collect();
        events.extend(single);
        events.sort_by(|a, b| a.at.total_cmp(&b.at));
        Sound { seconds, silences, beat, key: find_key(&self.chroma), events, ..Sound::default() }
    }
}

fn transform(fft: &dyn Fft<f32>, part: &[f32], window: &[f32]) -> Vec<f32> {
    let mut data: Vec<Complex<f32>> =
        part.iter().zip(window).map(|(x, w)| Complex::new(x * w, 0.0)).collect();
    fft.process(&mut data);
    data[..part.len() / 2].iter().map(|c| c.norm_sqr()).collect()
}

fn silences(level: &[f32]) -> Vec<(f64, f64)> {
    let mut found = Vec::new();
    let mut start = None;
    for (i, &l) in level.iter().chain([&0.0]).enumerate() {
        match (l < -55.0 && i < level.len(), start) {
            (true, None) => start = Some(i),
            (false, Some(from)) => {
                if i - from >= 40 {
                    found.push((from as f64 / STEPS, i as f64 / STEPS));
                }
                start = None;
            }
            _ => {}
        }
    }
    found
}

/// Tempo and beat times, or none when nothing repeats evenly.
fn find_beat(onset: &[f32]) -> Option<Beat> {
    let n = onset.len();
    if n < 400 {
        return None;
    }
    // Only what stands out from its surroundings counts, not the loudness.
    let sums: Vec<f64> = std::iter::once(0.0)
        .chain(onset.iter().scan(0.0, |s, &x| {
            *s += f64::from(x);
            Some(*s)
        }))
        .collect();
    let around = |i: usize, reach: usize| {
        let (a, b) = (i.saturating_sub(reach), (i + reach + 1).min(n));
        (sums[b] - sums[a]) / (b - a) as f64
    };
    let mut pulse: Vec<f64> = (0..n).map(|i| (f64::from(onset[i]) - around(i, 20)).max(0.0)).collect();
    let spread = (pulse.iter().map(|x| x * x).sum::<f64>() / n as f64).sqrt();
    if spread < 1e-4 {
        return None;
    }
    // One huge bang must not decide the tempo.
    pulse.iter_mut().for_each(|x| *x = (*x / spread).min(4.0));

    let echo = |lag: usize| -> f64 {
        if lag == 0 || lag >= n {
            return 0.0;
        }
        pulse[lag..].iter().zip(&pulse).map(|(a, b)| a * b).sum::<f64>() / (n - lag) as f64
    };
    let echoes: Vec<f64> = (0..=520).map(echo).collect();
    let near = |lag: f64| {
        let i = lag.round() as usize;
        (i.saturating_sub(1)..=i + 1).filter_map(|k| echoes.get(k)).copied().fold(0.0, f64::max)
    };
    // People tap somewhere around 120, seldom below 60 or above 200.
    let (mut best, mut period) = (0.0, 0usize);
    for lag in 30..=110usize {
        let l = lag as f64;
        let octaves = (l / 50.0).log2();
        let score = (near(l) + 0.5 * near(2.0 * l) + 0.33 * near(3.0 * l) + 0.25 * near(4.0 * l))
            * (-0.5 * (octaves / 0.7).powi(2)).exp();
        if score > best {
            (best, period) = (score, lag);
        }
    }
    if period == 0 {
        return None;
    }

    // The path through the pulses that keeps closest to this distance.
    let soft: Vec<f64> = (0..n)
        .map(|i| {
            (i.saturating_sub(4)..(i + 5).min(n))
                .map(|k| pulse[k] * (-0.5 * ((k as f64 - i as f64) / 1.5).powi(2)).exp())
                .sum()
        })
        .collect();
    let mut score = soft.clone();
    let mut from: Vec<Option<usize>> = vec![None; n];
    for i in period / 2..n {
        let mut top = 0.0;
        let first = i.saturating_sub(2 * period);
        for (k, before) in (first..).zip(&score[first..=i - period / 2]) {
            let off = ((i - k) as f64 / period as f64).ln();
            let s = before - 100.0 * off * off;
            if s > top {
                (top, from[i]) = (s, Some(k));
            }
        }
        score[i] += top;
    }
    let mut at = (n.saturating_sub(period)..n).max_by(|&a, &b| score[a].total_cmp(&score[b]))?;
    let mut beats = vec![at];
    while let Some(k) = from[at] {
        beats.push(k);
        at = k;
    }
    beats.reverse();
    // Before the music starts and after it ends there is nothing to tap to:
    // the first and the last beat are part of a run that carries pulses.
    let mut strength: Vec<f64> = beats.iter().map(|&i| soft[i]).collect();
    strength.sort_by(f64::total_cmp);
    let usual = strength[strength.len() / 2].max(0.5);
    let full: Vec<bool> = beats.iter().map(|&i| soft[i] > 0.4 * usual).collect();
    let run = |part: &[bool]| part.len() == 8 && part.iter().filter(|f| **f).count() >= 7;
    let first = (0..full.len()).find(|&i| full[i] && run(&full[i..(i + 8).min(full.len())]))?;
    let last = (0..full.len()).rev().find(|&i| full[i] && run(&full[(i + 1).saturating_sub(8)..=i]))?;
    // Four seconds of someone talking can sound even by chance.
    if last < first + 7 || beats[last] - beats[first] < 500 {
        return None;
    }
    let beats = &beats[first..=last];

    // Real music is even: most beats carry a pulse, at the same distance.
    let mut gaps: Vec<f64> = beats.windows(2).map(|b| (b[1] - b[0]) as f64).collect();
    gaps.sort_by(f64::total_cmp);
    let middle = gaps[gaps.len() / 2];
    let even = gaps.iter().filter(|g| (*g - middle).abs() <= 2.0).count() as f64 / gaps.len() as f64;
    let mean = soft.iter().sum::<f64>() / n as f64;
    let carried = beats.iter().filter(|&&i| soft[i] > 1.5 * mean).count() as f64 / beats.len() as f64;
    if even < 0.75 || carried < 0.65 {
        return None;
    }
    let steady: Vec<f64> = gaps.iter().copied().filter(|g| (g - middle).abs() <= 2.0).collect();
    let gap = steady.iter().sum::<f64>() / steady.len() as f64;
    Some(Beat { bpm: 60.0 * STEPS / gap, times: beats.iter().map(|&i| i as f64 / STEPS).collect() })
}

/// Compares the twelve notes with the usual mix of every major and minor key
/// (profiles by Krumhansl and Kessler).
fn find_key(chroma: &[f64; 12]) -> Option<Key> {
    const MAJOR: [f64; 12] = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
    const MINOR: [f64; 12] = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];
    const NAMES: [&str; 12] = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
    if chroma.iter().sum::<f64>() < 1.0 {
        return None;
    }
    let mut all: Vec<(f64, String)> = Vec::new();
    for root in 0..12 {
        let turned: Vec<f64> = (0..12).map(|i| chroma[(i + root) % 12]).collect();
        all.push((likeness(&turned, &MAJOR), format!("{} major", NAMES[root])));
        all.push((likeness(&turned, &MINOR), format!("{} minor", NAMES[root])));
    }
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (best, name) = all.swap_remove(0);
    let second = all.iter().map(|a| a.0).fold(-1.0, f64::max);
    (best > 0.6).then_some(Key { name, sure: best > 0.75 && best - second > 0.08 })
}

fn likeness(a: &[f64], b: &[f64]) -> f64 {
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
    let (ma, mb) = (mean(a), mean(b));
    let sum = |f: &dyn Fn(f64, f64) -> f64| a.iter().zip(b).map(|(x, y)| f(x - ma, y - mb)).sum::<f64>();
    sum(&|x, y| x * y) / (sum(&|x, _| x * x) * sum(&|_, y| y * y)).sqrt().max(1e-9)
}

/// Moments where the level or the bass changes and stays changed.
fn changes(curves: &Curves) -> Vec<Event> {
    let level = jumps(&curves.level, 8.0);
    let mut events: Vec<Event> = level.iter().map(|&(at, by)| Event { at, what: What::Level(by) }).collect();
    for (at, by) in jumps(&curves.bass, 14.0) {
        // When everything comes in together, once is enough.
        if level.iter().all(|&(l, _)| (l - at).abs() > 0.5) {
            events.push(Event { at, what: if by > 0.0 { What::BassIn } else { What::BassOut } });
        }
    }
    events
}

fn middle(part: &[f32]) -> f32 {
    let mut sorted = part.to_vec();
    sorted.sort_by(f32::total_cmp);
    sorted[sorted.len() / 2]
}

fn jumps(curve: &[f32], least: f32) -> Vec<(f64, f32)> {
    /// Two seconds before are compared with two seconds after.
    const SIDE: usize = 200;
    const EDGE: usize = 80;
    /// Close to the change itself nothing counts.
    const NEAR: usize = 25;
    if curve.len() < 2 * EDGE {
        return Vec::new();
    }
    // The loudest within half a second, so the gaps between words and between
    // beats do not matter.
    let top: Vec<f32> = (0..curve.len())
        .map(|i| {
            let part = &curve[i.saturating_sub(NEAR)..(i + NEAR).min(curve.len())];
            part.iter().copied().fold(-60.0, f32::max)
        })
        .collect();
    let places: Vec<usize> = (EDGE..curve.len() - EDGE).step_by(5).collect();
    let sides = |i: usize| {
        let before = middle(&top[i.saturating_sub(SIDE)..i - NEAR]);
        (before, middle(&top[i + NEAR..(i + SIDE).min(top.len())]))
    };
    let step: Vec<f32> = places.iter().map(|&i| sides(i)).map(|(before, after)| after - before).collect();
    let mut found: Vec<(f64, f32)> = Vec::new();
    let mut free = 0;
    for (k, &i) in places.iter().enumerate() {
        let near = &step[k.saturating_sub(SIDE / 5)..(k + SIDE / 5).min(step.len())];
        let strongest = near.iter().fold(0f32, |m, x| m.max(x.abs()));
        if step[k].abs() < least || step[k].abs() < strongest || i < free {
            continue;
        }
        // The exact place: where the sound crosses the half-way line.
        let (before, after) = sides(i);
        let line = (before + after) / 2.0;
        let mut around = i.saturating_sub(SIDE / 2)..(i + SIDE / 2).min(curve.len());
        let exact = if after > before {
            around.find(|&n| curve[n] >= line)
        } else {
            around.rfind(|&n| curve[n] >= line)
        };
        found.push((exact.unwrap_or(i) as f64 / STEPS, step[k]));
        free = i + SIDE;
    }
    found
}

/// Single sounds that stand out from everything around them.
fn hits(onset: &[f32], level: &[f32]) -> Vec<Event> {
    let peaks: Vec<usize> = (1..onset.len().saturating_sub(1))
        .filter(|&i| {
            let near = &onset[i.saturating_sub(10)..(i + 11).min(onset.len())];
            onset[i] > 0.15 && near.iter().all(|&x| x <= onset[i])
        })
        .collect();
    let mut found: Vec<usize> = peaks
        .iter()
        .copied()
        .filter(|&i| {
            // Stronger than the other peaks within three seconds, and loud.
            let mut others: Vec<f32> =
                peaks.iter().filter(|&&k| k != i && k.abs_diff(i) < 300).map(|&k| onset[k]).collect();
            others.sort_by(f32::total_cmp);
            let usual = others.get(others.len() * 9 / 10).copied().unwrap_or(0.1);
            let loud = level[i..(i + 8).min(level.len())].iter().copied().fold(-120.0, f32::max);
            onset[i] > 1.6 * usual && loud > -35.0
        })
        .collect();
    found.sort_by(|&a, &b| onset[b].total_cmp(&onset[a]));
    found.truncate(12);
    found.into_iter().map(|i| Event { at: i as f64 / STEPS, what: What::Hit }).collect()
}

/// How many of these moments fall on a beat, if that is more than chance.
pub fn on_beat(times: &[f64], beat: &Beat) -> Option<usize> {
    const NEAR: f64 = 0.07;
    let (first, last) = (beat.times.first()?, beat.times.last()?);
    let inside: Vec<f64> =
        times.iter().copied().filter(|t| (first - NEAR..last + NEAR).contains(t)).collect();
    let on = inside.iter().filter(|t| beat.times.iter().any(|b| (b - **t).abs() <= NEAR)).count();
    // The chance that so many hit the beat without anyone meaning to.
    let p = (2.0 * NEAR * beat.bpm / 60.0).min(1.0);
    let n = inside.len();
    let mut luck = 0.0;
    for k in on..=n {
        let ways = (0..k).fold(1.0, |w, i| w * (n - i) as f64 / (i + 1) as f64);
        luck += ways * p.powi(k as i32) * (1.0 - p).powi((n - k) as i32);
    }
    (luck < 0.02).then_some(on)
}

/// The sound as a picture (spectrogram), with the time written below.
pub fn picture(path: &Path, from: f64, to: f64) -> Result<Canvas> {
    const HEIGHT: u32 = 360;
    const WIDTH: u32 = 1200;
    const SCALE_ROOM: u32 = 30;
    const LOW: f32 = 40.0;
    const HIGH: f32 = 16_000.0;
    let mut samples = crate::ffmpeg::samples(path, RATE, Some((from, to)))?;
    let length = samples.len().max(1);
    samples.splice(0..0, std::iter::repeat_n(0.0, LONG / 4));
    samples.resize(samples.len() + LONG, 0.0);
    let fft = FftPlanner::new().plan_fft_forward(LONG / 2);
    let window = hann(LONG / 2);
    let step = RATE as f32 / (LONG / 2) as f32;
    // Every column takes the loudest of up to four looks inside its share.
    let looks = (length / WIDTH as usize / 256).clamp(1, 4);
    let mut columns = Vec::new();
    for x in 0..WIDTH as usize {
        let mut column = vec![-120f32; HEIGHT as usize];
        for look in 0..looks {
            let at = (x * looks + look) * length / (WIDTH as usize * looks);
            let spectrum = transform(&*fft, &samples[at..at + LONG / 2], &window);
            for (y, value) in column.iter_mut().enumerate() {
                let edge = |k: usize| LOW * (HIGH / LOW).powf(k as f32 / HEIGHT as f32) / step;
                let (a, b) = (
                    edge(y).round() as usize,
                    (edge(y + 1).round() as usize).max(edge(y).round() as usize + 1),
                );
                *value = value
                    .max(db(spectrum[a..b].iter().copied().fold(0.0, f32::max) / (LONG * LONG / 64) as f32));
            }
        }
        columns.push(column);
    }
    let top = columns.iter().flatten().copied().fold(-90f32, f32::max);
    let mut canvas = Canvas::new(WIDTH, HEIGHT + SCALE_ROOM);
    for (x, column) in (0u32..).zip(&columns) {
        for (y, value) in (0u32..).zip(column) {
            let t = ((value - top + 70.0) / 70.0).clamp(0.0, 1.0);
            // Black, violet, orange, white.
            let mix = |a: f32, b: f32, c: f32, d: f32| {
                let (i, f) = ((t * 3.0) as usize, (t * 3.0).fract());
                let p = [a, b, c, d, d];
                (p[i] + (p[i + 1] - p[i]) * f) as u8
            };
            let colour =
                [mix(8.0, 96.0, 250.0, 255.0), mix(8.0, 24.0, 130.0, 255.0), mix(16.0, 120.0, 50.0, 235.0)];
            canvas.dot(x, HEIGHT - 1 - y, colour);
        }
    }
    // A mark at round times, eight to sixteen of them.
    let length = (to - from).max(0.01);
    let round = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0].into_iter().find(|r| length / r <= 12.0).unwrap_or(30.0);
    let mut mark = (from / round).ceil() * round;
    while mark < to - 0.2 * round {
        let x = ((mark - from) / length * f64::from(WIDTH)) as u32;
        (0..6).for_each(|y| canvas.dot(x, HEIGHT + y, [255, 255, 255]));
        canvas.write(x + 3, HEIGHT + 9, &crate::report::time(mark), 2);
        mark += round;
    }
    Ok(canvas)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ear(seconds: f64, f: impl Fn(f64) -> f64) -> Sound {
        let mut ear = Ear::new();
        let n = (seconds * f64::from(RATE)) as usize;
        ear.hear((0..n).map(|i| f(i as f64 / f64::from(RATE)) as f32));
        ear.finish()
    }

    /// A short thump every `gap` seconds.
    fn drum(t: f64, gap: f64) -> f64 {
        let since = t.rem_euclid(gap);
        0.7 * (std::f64::consts::TAU * 80.0 * since).sin() * (-since * 30.0).exp()
    }

    fn chord(t: f64, notes: &[f64]) -> f64 {
        notes
            .iter()
            .map(|n| (std::f64::consts::TAU * 440.0 * 2f64.powf((n - 69.0) / 12.0) * t).sin())
            .sum::<f64>()
            * 0.08
    }

    #[test]
    fn finds_the_tempo_of_a_drum() {
        for bpm in [75.0, 96.0, 128.0, 150.0] {
            let beat = ear(12.0, |t| drum(t, 60.0 / bpm)).beat.expect("a beat");
            assert!((beat.bpm - bpm).abs() < 1.0, "{bpm}: {}", beat.bpm);
            let gap = 60.0 / bpm;
            for t in &beat.times {
                let off = (t / gap - (t / gap).round()).abs() * gap;
                assert!(off < 0.03, "{bpm}: beat at {t}");
            }
        }
    }

    #[test]
    fn uneven_sounds_have_no_beat() {
        // Distances that never repeat, like talking.
        let mut times = vec![0.3];
        for i in 0..60 {
            times.push(times[i] + 0.12 + 0.5 * ((i as f64 * 2.39).sin() * 43.7).fract().abs());
        }
        let sound =
            ear(12.0, |t| times.iter().filter(|&&s| t >= s && t < s + 0.2).map(|&s| drum(t - s, 10.0)).sum());
        assert!(sound.beat.is_none(), "{:?}", sound.beat.map(|b| b.bpm));
        assert!(ear(8.0, |_| 0.0).beat.is_none());
    }

    #[test]
    fn overtones_do_not_change_the_key() {
        // Single notes A C D G with the overtones of a distorted string.
        let riff = |t: f64| {
            let low = [110.0, 130.81, 146.83, 98.0][t as usize % 4];
            let tone: f64 =
                (1..9).map(|h| (std::f64::consts::TAU * low * f64::from(h) * t).sin() / f64::from(h)).sum();
            0.1 * (3.0 * tone).tanh()
        };
        let key = ear(12.0, riff).key.unwrap().name;
        assert!(["A minor", "C major", "G major", "D minor"].contains(&key.as_str()), "{key}");
    }

    #[test]
    fn finds_the_key() {
        // C, F, G, C and Am, Dm, E, Am.
        let play =
            |chords: [[f64; 3]; 4]| ear(8.0, |t| chord(t, &chords[(t / 2.0) as usize % 4])).key.unwrap().name;
        assert_eq!(play([[60., 64., 67.], [60., 65., 69.], [59., 62., 67.], [60., 64., 67.]]), "C major");
        assert_eq!(play([[57., 60., 64.], [57., 62., 65.], [56., 59., 64.], [57., 60., 64.]]), "A minor");
    }

    #[test]
    fn hears_when_the_music_comes_in() {
        let sound = ear(8.0, |t| chord(t, &[60., 64.]) * if t < 4.0 { 0.05 } else { 1.0 });
        let Some(Event { at, what: What::Level(by) }) = sound.events.first().cloned() else {
            panic!("{:?}", sound.events)
        };
        assert!((at - 4.0).abs() < 0.1 && by > 15.0, "{at} {by}");
    }

    #[test]
    fn hears_a_single_hit_and_silence() {
        let sound = ear(6.0, |t| if (3.0..3.5).contains(&t) { drum(t - 3.0, 9.0) } else { 0.0 });
        assert!(
            sound.events.iter().any(|e| e.what == What::Hit && (e.at - 3.0).abs() < 0.04),
            "{:?}",
            sound.events
        );
        assert_eq!(sound.silences.len(), 2);
        assert!(sound.silences[0].0 == 0.0 && (sound.silences[0].1 - 3.0).abs() < 0.05);
    }

    #[test]
    fn cuts_on_the_beat_are_more_than_luck() {
        let beat = Beat { bpm: 120.0, times: (0..40).map(|i| f64::from(i) * 0.5).collect() };
        assert_eq!(on_beat(&[1.0, 2.02, 3.5, 4.98, 6.0, 7.3], &beat), Some(5));
        assert_eq!(on_beat(&[1.2, 2.25, 3.0, 4.8], &beat), None);
        assert_eq!(on_beat(&[], &beat), None);
    }
}
