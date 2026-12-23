//! The three things an agent can do: watch, look closer, listen closer. The
//! command line and the MCP server both use these.

use crate::ffmpeg::{self, Crop, Picture};
use crate::report::{self, time};
use crate::sheet::{self, Canvas};
use crate::sound;
use crate::watch::{Findings, Video};
use anyhow::{Result, bail};
use std::collections::HashMap;
use std::time::Duration;

const MOST_PICTURES: usize = 48;

pub enum Part {
    Text(String),
    Jpeg { data: Vec<u8>, width: u32, height: u32 },
}

/// About what a picture costs an agent; Claude counts width x height / 750.
pub fn tokens(width: u32, height: u32) -> u32 {
    (width * height).div_ceil(750)
}

/// Videos stay open, so a second question does not start from the beginning.
#[derive(Default)]
pub struct Service {
    open: HashMap<String, Video>,
}

pub type Tell<'a> = &'a mut dyn FnMut(f64);

impl Service {
    fn video(&mut self, source: &str) -> Result<Video> {
        if let Some(video) = self.open.get(source).filter(|v| v.path.is_file()) {
            return Ok(video.clone());
        }
        let video = Video::open(source)?;
        self.open.insert(source.to_owned(), video.clone());
        Ok(video)
    }

    /// The whole video at a glance.
    pub fn watch(
        &mut self,
        source: &str,
        pictures: Option<usize>,
        part: (Option<f64>, Option<f64>),
        patience: Duration,
        tell: Tell,
    ) -> Result<Vec<Part>> {
        let video = self.video(source)?;
        let f = video.wait(patience, tell);
        let (from, to) = stretch(&f, part)?;
        let usual = match to - from {
            s if s <= 12.0 => 8,
            s if s <= 300.0 => 16,
            _ => 24,
        };
        let mut parts = Vec::new();
        let mut text = report::overview(&f);
        text += &format!("\n## Timeline {} to {}\n", time(from), time(to));
        text += &report::timeline(&f, from, to);
        if f.info.video.is_some() {
            let count = pictures.unwrap_or(usual).clamp(1, MOST_PICTURES);
            let moments = match &f.scan {
                Some(scan) => scan.choose(from, to, count),
                None => evenly(from, to, count),
            };
            let sheets = sheets(&video, &f, &moments, None)?;
            let list: Vec<String> = moments.iter().map(|t| time(*t)).collect();
            text += &format!("\nPictures, left to right, top to bottom: {}\n", list.join(", "));
            parts.extend(sheets);
        }
        text += &format!("\n{}\n", report::CAUTION);
        parts.insert(0, Part::Text(text));
        Ok(parts)
    }

    /// Sharp pictures of chosen moments.
    pub fn look(
        &mut self,
        source: &str,
        at: &[f64],
        part: (Option<f64>, Option<f64>),
        count: Option<usize>,
        crop: Option<Crop>,
    ) -> Result<Vec<Part>> {
        let video = self.video(source)?;
        let f = video.findings();
        if f.info.video.is_none() {
            bail!("this has sound only, there is nothing to look at");
        }
        let moments = if at.is_empty() {
            let (from, to) = stretch(&f, part)?;
            evenly(from, to, count.unwrap_or(8).clamp(1, MOST_PICTURES))
        } else {
            if at.len() > MOST_PICTURES {
                bail!("at most {MOST_PICTURES} pictures at once");
            }
            let end = f.info.seconds;
            if let Some(late) = at.iter().find(|&&t| t > end + 0.5) {
                bail!("{} is after the end, the video is {} long", time(*late), time(end));
            }
            at.to_vec()
        };
        if let [one] = moments[..] {
            let picture = ffmpeg::picture(&video.path, &f.info, one, crop, 1440)?;
            let text = format!("{} at {}. {}", f.name, time(one), report::CAUTION);
            let data = sheet::jpeg(picture.width, picture.height, &picture.rgb)?;
            return Ok(vec![
                Part::Text(text),
                Part::Jpeg { data, width: picture.width, height: picture.height },
            ]);
        }
        let list: Vec<String> = moments.iter().map(|t| time(*t)).collect();
        let text = format!(
            "{}\nPictures, left to right, top to bottom: {}\n{}",
            f.name,
            list.join(", "),
            report::CAUTION
        );
        let mut parts = vec![Part::Text(text)];
        parts.extend(sheets(&video, &f, &moments, crop)?);
        Ok(parts)
    }

    /// Everything there is to hear in one stretch, also as a picture.
    pub fn listen(
        &mut self,
        source: &str,
        part: (Option<f64>, Option<f64>),
        patience: Duration,
        tell: Tell,
    ) -> Result<Vec<Part>> {
        let video = self.video(source)?;
        let f = video.wait(patience, tell);
        if f.info.audio.is_none() {
            bail!("this video has no sound");
        }
        let (from, to) = stretch(&f, part)?;
        let mut text = report::overview(&f);
        text += &format!("\n## Heard from {} to {}\n", time(from), time(to));
        let mut only_sound = f.clone();
        only_sound.info.video = None;
        only_sound.scan = None;
        text += &report::timeline(&only_sound, from, to);
        if let Some(beat) = f.sound.as_ref().and_then(|s| s.beat.as_ref()) {
            let beats: Vec<String> = beat
                .times
                .iter()
                .filter(|t| **t >= from && **t <= to)
                .take(64)
                .map(|t| format!("{t:.2}"))
                .collect();
            text += &format!("Beats in seconds: {}\n", beats.join(" "));
        }
        // Longer stretches would be squeezed until nothing can be seen.
        let shown = to.min(from + 60.0);
        let canvas = sound::picture(&video.path, from, shown)?;
        text += &format!(
            "\nThe picture shows the sound from {} to {}: time goes to the right, low notes are at the bottom, bright is loud. Upright lines are hits, level lines are held notes.\n{}\n",
            time(from),
            time(shown),
            report::CAUTION
        );
        Ok(vec![Part::Text(text), jpeg(&canvas)?])
    }
}

fn jpeg(canvas: &Canvas) -> Result<Part> {
    Ok(Part::Jpeg { data: canvas.jpeg()?, width: canvas.width, height: canvas.height })
}

fn stretch(f: &Findings, part: (Option<f64>, Option<f64>)) -> Result<(f64, f64)> {
    let end = f.info.seconds;
    let (from, to) = (part.0.unwrap_or(0.0).max(0.0), part.1.unwrap_or(end).min(end));
    if from >= to {
        bail!("nothing lies between {} and {}, the video is {} long", time(from), time(to), time(end));
    }
    Ok((from, to))
}

/// Moments at equal distances, each in the middle of its share.
fn evenly(from: f64, to: f64, count: usize) -> Vec<f64> {
    (0..count).map(|i| from + (to - from) * (i as f64 + 0.5) / count as f64).collect()
}

fn sheets(video: &Video, f: &Findings, moments: &[f64], crop: Option<Crop>) -> Result<Vec<Part>> {
    let share = crop.map_or((1.0, 1.0), |c| (c.w, c.h));
    let (w, h) = (f64::from(f.info.width) * share.0, f64::from(f.info.height) * share.1);
    let (columns, rows, long) = sheet::layout(w.round() as u32, h.round() as u32);
    let mut found: Vec<Option<Result<Picture>>> = moments.iter().map(|_| None).collect();
    // FFmpeg starts once per picture; a few at a time keeps the computer usable.
    let lanes = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(1, 6));
    let share = moments.len().div_ceil(lanes).max(1);
    std::thread::scope(|scope| {
        for (times, slots) in moments.chunks(share).zip(found.chunks_mut(share)) {
            scope.spawn(move || {
                for (at, slot) in times.iter().zip(slots) {
                    *slot = Some(ffmpeg::picture(&video.path, &f.info, *at, crop, long));
                }
            });
        }
    });
    let mut pictures = Vec::new();
    for (at, picture) in moments.iter().zip(found.into_iter().flatten()) {
        pictures.push((time(*at), picture?));
    }
    pictures.chunks(columns * rows).map(|some| jpeg(&sheet::sheet(some, columns))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stretches_stay_inside_the_video() {
        let mut f = Findings::default();
        f.info.seconds = 10.0;
        assert_eq!(stretch(&f, (None, None)).unwrap(), (0.0, 10.0));
        assert_eq!(stretch(&f, (Some(2.0), Some(99.0))).unwrap(), (2.0, 10.0));
        assert!(stretch(&f, (Some(11.0), None)).is_err());
        assert!(stretch(&f, (Some(5.0), Some(4.0))).is_err());
    }

    #[test]
    fn moments_are_spread_evenly() {
        assert_eq!(evenly(2.0, 6.0, 2), [3.0, 5.0]);
    }
}
