//! Looks at the whole video once in small, finds the cuts, and chooses the
//! moments that are worth a real picture.

use crate::ffmpeg::{Info, Stream, fit};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::Path;

/// The picture is reduced to this many fields, each with its average colour.
const FIELDS: usize = 12;
type Signature = Vec<u8>;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Scan {
    pub fps: f64,
    /// First moment of every new shot; the start of the video is not a cut.
    pub cuts: Vec<f64>,
    /// Moments where the picture lights up or changes for an instant only.
    pub flashes: Vec<f64>,
    /// How much every small picture differs from the one before, 0 to 255.
    pub change: Vec<f32>,
    /// Coarse colours of a few pictures per second, to compare moments.
    pub moments: Vec<Moment>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Moment {
    pub at: f64,
    pub look: Signature,
}

/// Short videos are looked at picture by picture, long ones in steps.
fn speed(info: &Info) -> f64 {
    let native = if info.fps > 0.0 { info.fps } else { 25.0 };
    let wanted = match info.seconds {
        s if s <= 180.0 => 30.0,
        s if s <= 1200.0 => 12.0,
        _ => 5.0,
    };
    native.min(wanted)
}

pub fn scan(path: &Path, info: &Info) -> Result<Scan> {
    let fps = speed(info);
    let (w, h) = fit(info.width, info.height, 96);
    let mut stream = Stream::pictures(path, fps, (w, h))?;
    let size = (w * h * 3) as usize;
    let mut now = vec![0u8; size];
    // The last pictures, newest first, tell a flash from a cut.
    let mut before: VecDeque<Vec<u8>> = VecDeque::new();
    let mut steps: Vec<Step> = Vec::new();
    let mut moments = Vec::new();
    let every = (fps / 6.0).round().max(1.0) as usize;
    while stream.fill(&mut now)? == size {
        if steps.len().is_multiple_of(every) {
            let look = signature(&now, w as usize, h as usize);
            moments.push(Moment { at: steps.len() as f64 / fps, look });
        }
        let mut step = Step::default();
        if let Some(last) = before.front() {
            step.jump = difference(last, &now);
            step.spread = spread(last, &now);
        }
        for (old, d) in before.iter().skip(1).zip(&mut step.older) {
            *d = Some(difference(old, &now));
        }
        steps.push(step);
        before.truncate(LONGEST_FLASH);
        before.push_front(now.clone());
    }
    let (cuts, flashes) = find_cuts(&steps, fps);
    Ok(Scan { fps, cuts, flashes, change: steps.iter().map(|s| s.jump).collect(), moments })
}

/// In pictures; a fifth of a second in a usual video.
const LONGEST_FLASH: usize = 6;

/// One small picture compared with those before it.
#[derive(Clone, Copy, Default)]
struct Step {
    /// Difference to the one just before, 0 to 255.
    jump: f32,
    /// Share of the picture that changed.
    spread: f32,
    /// Difference to the one two, three, four ... steps before.
    older: [Option<f32>; LONGEST_FLASH],
}

/// Share of the points that clearly changed.
fn spread(a: &[u8], b: &[u8]) -> f32 {
    let points = a.as_chunks::<3>().0.iter().zip(b.as_chunks::<3>().0);
    let changed = points.filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) > 14)).count();
    changed as f32 / (a.len() / 3).max(1) as f32
}

/// Average difference per colour value.
fn difference(a: &[u8], b: &[u8]) -> f32 {
    let sum: u64 = a.iter().zip(b).map(|(a, b)| u64::from(a.abs_diff(*b))).sum();
    sum as f32 / a.len().max(1) as f32
}

fn signature(rgb: &[u8], w: usize, h: usize) -> Signature {
    let mut sums = vec![[0u32; 4]; FIELDS * FIELDS];
    for (i, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
        let field = (i / w * FIELDS / h) * FIELDS + (i % w * FIELDS / w);
        for c in 0..3 {
            sums[field][c] += u32::from(p[c]);
        }
        sums[field][3] += 1;
    }
    sums.iter().flat_map(|s| [0, 1, 2].map(|c| (s[c] / s[3].max(1)) as u8)).collect()
}

/// A cut is a jump that stands out from the movement around it and changes a
/// good part of the picture, not only one thing in it. After a flash of light
/// the old picture comes back, after a cut it does not.
fn find_cuts(steps: &[Step], fps: f64) -> (Vec<f64>, Vec<f64>) {
    let reach = (fps * 0.5).round().max(2.0) as usize;
    let mut cuts: Vec<usize> = Vec::new();
    let mut flashes = Vec::new();
    let mut flash_ends = 0;
    for i in 1..steps.len() {
        let jump = steps[i].jump;
        if jump < 9.0 || steps[i].spread < 0.15 || i <= flash_ends {
            continue;
        }
        let range = i.saturating_sub(reach).max(1)..(i + reach + 1).min(steps.len());
        let mut around: Vec<f32> = range.filter(|&k| k != i).map(|k| steps[k].jump).collect();
        around.sort_by(f32::total_cmp);
        let usual = around.get(around.len() / 2).copied().unwrap_or(0.0);
        if jump < 3.0 * usual + 6.0 {
            continue;
        }
        // Compares the picture before the jump with the ones after it.
        let back = (1..=LONGEST_FLASH).find(|&n| {
            let later = steps.get(i + n).and_then(|s| s.older[n - 1]);
            later.is_some_and(|d| d < 0.35 * jump)
        });
        if let Some(n) = back {
            flashes.push(i as f64 / fps);
            flash_ends = i + n;
            continue;
        }
        match cuts.last() {
            // Two pictures blended into one, on the way from shot to shot.
            Some(&last) if i - last <= 2 => {
                if jump > steps[last].jump {
                    *cuts.last_mut().expect("not empty") = i;
                }
            }
            _ => cuts.push(i),
        }
    }
    (cuts.into_iter().map(|i| i as f64 / fps).collect(), flashes)
}

/// How different two moments look, 0 to 255. Small things such as a caption
/// that appears count too, so the most changed fields weigh as much as all.
fn distance(a: &[u8], b: &[u8]) -> f32 {
    let mut fields: Vec<f32> =
        a.as_chunks::<3>().0.iter().zip(b.as_chunks::<3>().0).map(|(a, b)| difference(a, b)).collect();
    let mean = fields.iter().sum::<f32>() / fields.len().max(1) as f32;
    fields.sort_by(|a, b| b.total_cmp(a));
    let top = fields.len() / 12 + 1;
    0.5 * mean + 0.5 * fields[..top.min(fields.len())].iter().sum::<f32>() / top as f32
}

impl Scan {
    /// Start and end of every shot.
    pub fn shots(&self, seconds: f64) -> Vec<(f64, f64)> {
        let mut edges = vec![0.0];
        edges.extend(&self.cuts);
        edges.push(seconds.max(self.cuts.last().copied().unwrap_or(0.0)));
        edges.windows(2).map(|e| (e[0], e[1])).collect()
    }

    /// Up to `count` moments between `from` and `to` that differ most from
    /// each other, in order of time. The first one is always the opening.
    pub fn choose(&self, from: f64, to: f64, count: usize) -> Vec<f64> {
        let near_cut = |t: f64| {
            self.cuts.iter().any(|&c| t > c - 0.05 && t < c + 0.1)
                || self.flashes.iter().any(|&c| t > c - 0.05 && t < c + 0.25)
        };
        let inside: Vec<&Moment> = self.moments.iter().filter(|m| m.at >= from && m.at <= to).collect();
        // A picture in the middle of a cut or a fast move is blurred.
        let mut calm: Vec<&Moment> = inside.iter().copied().filter(|m| !near_cut(m.at)).collect();
        if calm.is_empty() {
            calm = inside;
        }
        let Some(first) = calm.first() else {
            return Vec::new();
        };
        let length = (to - from).max(0.1);
        let mut chosen = vec![first.at];
        let gap = |a: &Moment, b: &Moment| {
            let steps = (count.max(2) - 1) as f64;
            // Time counts as well, so a talking head still gets a few pictures.
            distance(&a.look, &b.look) + (14.0 * (a.at - b.at).abs() / length * steps).min(28.0) as f32
        };
        let mut nearest: Vec<f32> = calm.iter().map(|m| gap(m, first)).collect();
        while chosen.len() < count {
            let Some((best, &far)) = nearest.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) else {
                break;
            };
            if far < 6.0 {
                break;
            }
            let new = calm[best];
            chosen.push(new.at);
            for (n, m) in nearest.iter_mut().zip(&calm) {
                *n = n.min(gap(m, new));
            }
        }
        chosen.sort_by(f64::total_cmp);
        chosen
    }

    /// Average movement inside a stretch, without the cuts themselves.
    pub fn movement(&self, from: f64, to: f64) -> f32 {
        let i = |t: f64| ((t * self.fps).round() as usize).min(self.change.len());
        let part = &self.change[i(from + 1.5 / self.fps).min(i(to))..i(to)];
        part.iter().sum::<f32>() / part.len().max(1) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(jump: f32) -> Step {
        Step { jump, spread: 0.9, older: [Some(200.0); LONGEST_FLASH] }
    }

    fn cuts(jumps: &[f32]) -> Vec<f64> {
        find_cuts(&jumps.iter().map(|j| step(*j)).collect::<Vec<_>>(), 10.0).0
    }

    #[test]
    fn a_jump_in_a_calm_video_is_a_cut() {
        let mut change = vec![1.0; 40];
        change[20] = 40.0;
        assert_eq!(cuts(&change), [2.0]);
    }

    #[test]
    fn fast_movement_is_not_a_cut() {
        assert!(cuts(&[30.0; 40]).is_empty());
        assert!(cuts(&[4.0; 40]).is_empty());
    }

    #[test]
    fn one_thing_that_jumps_is_not_a_cut() {
        let mut steps = vec![step(0.5); 40];
        steps[20] = Step { jump: 12.0, spread: 0.06, ..step(0.0) };
        assert!(find_cuts(&steps, 10.0).0.is_empty());
    }

    #[test]
    fn a_flash_is_not_a_cut() {
        // Two white pictures; the third one is like the one before them.
        let mut steps = vec![step(1.0); 40];
        steps[20].jump = 90.0;
        steps[22].jump = 90.0;
        steps[22].older[1] = Some(3.0);
        let (cuts, flashes) = find_cuts(&steps, 10.0);
        assert!(cuts.is_empty(), "{cuts:?}");
        assert_eq!(flashes, [2.0]);
    }

    #[test]
    fn cuts_every_third_of_a_second_are_all_found() {
        let change: Vec<Step> =
            (0..90).map(|i| step(if i % 10 == 0 && i > 0 { 50.0 } else { 2.0 })).collect();
        assert_eq!(find_cuts(&change, 30.0).0.len(), 8);
    }

    fn moment(at: f64, value: u8) -> Moment {
        Moment { at, look: vec![value; FIELDS * FIELDS * 3] }
    }

    #[test]
    fn different_looks_are_chosen_and_repeats_are_not() {
        let moments =
            (0..60).map(|i| moment(f64::from(i) / 6.0, if (30..36).contains(&i) { 200 } else { 20 }));
        let scan = Scan { fps: 30.0, moments: moments.collect(), ..Scan::default() };
        let chosen = scan.choose(0.0, 10.0, 3);
        assert_eq!(chosen.len(), 3);
        assert_eq!(chosen[0], 0.0);
        assert!(chosen.iter().any(|t| (5.0..6.0).contains(t)), "{chosen:?}");
    }

    #[test]
    fn a_still_picture_needs_few_pictures() {
        let scan = Scan { fps: 30.0, moments: vec![moment(0.0, 9), moment(0.1, 9)], ..Scan::default() };
        assert_eq!(scan.choose(0.0, 0.1, 1), [0.0]);
        assert!(Scan::default().choose(0.0, 5.0, 4).is_empty());
    }

    #[test]
    fn a_small_caption_counts() {
        let a = vec![50u8; FIELDS * FIELDS * 3];
        let mut b = a.clone();
        b[300..330].fill(250);
        assert!(distance(&a, &b) > 40.0);
        assert_eq!(distance(&a, &a), 0.0);
    }
}
