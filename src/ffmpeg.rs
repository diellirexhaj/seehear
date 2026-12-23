//! Everything that goes through FFmpeg: it opens the file, whatever format it
//! has, and hands over plain pixels and plain samples.

use anyhow::{Context as _, Result, bail};
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, Stdio};

/// What a file contains, before anything is decoded.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Info {
    pub seconds: f64,
    /// Size as shown, so a phone video filmed upright is higher than wide.
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub video: Option<String>,
    pub audio: Option<String>,
}

fn command() -> Result<Command> {
    let mut command = crate::tools::ffmpeg()?.command();
    command.args(["-hide_banner", "-nostdin"]);
    Ok(command)
}

pub fn probe(path: &Path) -> Result<Info> {
    // Without an output FFmpeg describes the file and ends with an error code.
    let output = command()?.arg("-i").arg(path).output().context("FFmpeg does not start")?;
    let text = String::from_utf8_lossy(&output.stderr);
    let info = parse(&text);
    if info.video.is_none() && info.audio.is_none() {
        let reason = text.lines().rev().find(|l| l.contains(": ")).unwrap_or("no picture and no sound found");
        bail!("{} cannot be opened: {}", path.display(), reason.trim());
    }
    Ok(info)
}

fn parse(text: &str) -> Info {
    let mut info = Info::default();
    let mut in_video = false;
    for line in text.lines().map(str::trim) {
        if let Some(rest) = line.strip_prefix("Duration: ") {
            info.seconds = rest.split(',').next().and_then(clock).unwrap_or(0.0);
        } else if line.starts_with("Stream #") {
            in_video = false;
            if let Some((_, rest)) = line.split_once(": Video: ") {
                // A cover picture is not a video.
                if info.video.is_some() || rest.contains("(attached pic)") {
                    continue;
                }
                in_video = true;
                info.video = rest.split([' ', ',']).next().map(str::to_owned);
                for part in rest.split(", ") {
                    if let Some(fps) = part.strip_suffix(" fps") {
                        info.fps = fps.parse().unwrap_or(0.0);
                    }
                    let size = part.split(' ').next().unwrap_or("");
                    if let Some((w, h)) = size.split_once('x')
                        && let (Ok(w), Ok(h)) = (w.parse(), h.parse())
                        && info.width == 0
                    {
                        (info.width, info.height) = (w, h);
                    }
                }
            } else if let Some((_, rest)) = line.split_once(": Audio: ") {
                info.audio = info.audio.or_else(|| rest.split([' ', ',']).next().map(str::to_owned));
            }
        } else if in_video && let Some((_, rest)) = line.split_once("rotation of ") {
            let degrees: f64 = rest.split(' ').next().and_then(|d| d.parse().ok()).unwrap_or(0.0);
            if (degrees.abs() - 90.0).abs() < 1.0 || (degrees.abs() - 270.0).abs() < 1.0 {
                (info.width, info.height) = (info.height, info.width);
            }
        }
    }
    info
}

/// "00:01:02.50" in seconds.
fn clock(text: &str) -> Option<f64> {
    text.trim().split(':').try_fold(0.0, |sum, part| Some(sum * 60.0 + part.parse::<f64>().ok()?))
}

/// The size that fits into `long` pixels on the longer side; even numbers.
pub fn fit(width: u32, height: u32, long: u32) -> (u32, u32) {
    let scale = (f64::from(long) / f64::from(width.max(height).max(1))).min(1.0);
    let side = |n: u32| ((f64::from(n) * scale / 2.0).round() as u32 * 2).max(2);
    (side(width), side(height))
}

/// A running FFmpeg whose output is read piece by piece.
pub struct Stream {
    child: Child,
}

impl Stream {
    fn start(mut command: Command) -> Result<Stream> {
        let child = command
            .arg("-")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("FFmpeg does not start")?;
        Ok(Stream { child })
    }

    /// Small pictures of the whole video, `fps` per second, as RGB.
    pub fn pictures(path: &Path, fps: f64, size: (u32, u32)) -> Result<Stream> {
        let mut c = command()?;
        c.args(["-v", "error", "-i"]).arg(path).args(["-map", "0:V:0", "-an", "-sn", "-vf"]);
        c.arg(format!("fps={fps},scale={}:{}:flags=area", size.0, size.1));
        c.args(["-pix_fmt", "rgb24", "-f", "rawvideo"]);
        Stream::start(c)
    }

    /// The sound as 32-bit samples, channels interleaved.
    pub fn sound(path: &Path, rate: u32, channels: u32, part: Option<(f64, f64)>) -> Result<Stream> {
        let mut c = command()?;
        c.args(["-v", "error"]);
        if let Some((from, to)) = part {
            c.args(["-ss", &format!("{from:.3}"), "-t", &format!("{:.3}", to - from)]);
        }
        c.arg("-i").arg(path).args(["-map", "0:a:0", "-vn", "-sn"]);
        c.args(["-ac", &channels.to_string(), "-ar", &rate.to_string(), "-f", "f32le"]);
        Stream::start(c)
    }

    /// Fills the buffer as far as possible; less than its length means the end.
    pub fn fill(&mut self, buffer: &mut [u8]) -> Result<usize> {
        let out = self.child.stdout.as_mut().context("no output")?;
        let mut done = 0;
        while done < buffer.len() {
            match out.read(&mut buffer[done..])? {
                0 => break,
                n => done += n,
            }
        }
        Ok(done)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// All samples of one channel.
pub fn samples(path: &Path, rate: u32, part: Option<(f64, f64)>) -> Result<Vec<f32>> {
    let mut stream = Stream::sound(path, rate, 1, part)?;
    let mut all = Vec::new();
    let mut block = vec![0u8; 1 << 18];
    loop {
        let n = stream.fill(&mut block)?;
        all.extend(to_f32(&block[..n]));
        if n < block.len() {
            return Ok(all);
        }
    }
}

pub fn to_f32(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .map(|x| if x.is_finite() { x } else { 0.0 })
}

/// A part of the picture, each number from 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crop {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Crop {
    pub fn new(x: f64, y: f64, w: f64, h: f64) -> Result<Crop> {
        let inside = |a: f64, b: f64| (0.0..1.0).contains(&a) && b > 0.0 && a + b <= 1.0 + 1e-6;
        if !inside(x, w) || !inside(y, h) {
            bail!(
                "a crop needs x, y, width and height between 0 and 1, for example 0,0.5,1,0.5 for the lower half"
            );
        }
        Ok(Crop { x, y, w, h })
    }
}

#[derive(Clone, Debug)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

/// The picture shown at this moment, `long` pixels on its longer side at most.
pub fn picture(path: &Path, info: &Info, at: f64, crop: Option<Crop>, long: u32) -> Result<Picture> {
    let crop = crop.unwrap_or(Crop { x: 0.0, y: 0.0, w: 1.0, h: 1.0 });
    let part = |side: u32, share: f64| ((f64::from(side) * share).round() as u32).max(2);
    let (w, h) = (part(info.width, crop.w), part(info.height, crop.h));
    let (width, height) = fit(w, h, long);
    // The seek stops at the first picture at or after the time, so aim a
    // little earlier. Near the end there may be none left: go back step by step.
    let frame = 1.0 / info.fps.clamp(1.0, 240.0);
    for back in [0.4 * frame, 1.5 * frame, 0.2, 0.6, 1.5] {
        let mut c = command()?;
        c.args(["-v", "error", "-ss", &format!("{:.4}", (at - back).max(0.0)), "-i"]).arg(path);
        c.args(["-map", "0:V:0", "-an", "-sn", "-frames:v", "1", "-vf"]);
        c.arg(format!(
            "crop=iw*{:.5}:ih*{:.5}:iw*{:.5}:ih*{:.5},scale={width}:{height}:flags=lanczos",
            crop.w, crop.h, crop.x, crop.y
        ));
        c.args(["-pix_fmt", "rgb24", "-f", "rawvideo", "-"]);
        let output = c.stdin(Stdio::null()).output().context("FFmpeg does not start")?;
        if output.stdout.len() == (width * height * 3) as usize {
            return Ok(Picture { width, height, rgb: output.stdout });
        }
    }
    bail!("there is no picture at {}", crate::report::time(at))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PHONE: &str = r#"
Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'clip.mp4':
  Duration: 00:01:02.50, start: 0.000000, bitrate: 2093 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(tv, bt709), 1920x1080 [SAR 1:1 DAR 16:9], 1957 kb/s, 29.97 fps, 30 tbr, 90k tbn (default)
      Side data:
        displaymatrix: rotation of -90.00 degrees
  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 44100 Hz, stereo, fltp, 128 kb/s (default)
At least one output file must be specified"#;

    #[test]
    fn a_phone_video_is_upright() {
        let info = parse(PHONE);
        assert_eq!((info.width, info.height), (1080, 1920));
        assert_eq!(info.seconds, 62.5);
        assert_eq!(info.fps, 29.97);
        assert_eq!((info.video.as_deref(), info.audio.as_deref()), (Some("h264"), Some("aac")));
    }

    #[test]
    fn a_cover_picture_is_not_a_video() {
        let info = parse(
            "  Duration: 00:03:00.00, start: 0.0\n  Stream #0:0: Audio: mp3 (mp3float), 44100 Hz\n  Stream #0:1: Video: mjpeg (Baseline), yuvj420p(pc), 600x600 [SAR 1:1], 90k tbr (attached pic)",
        );
        assert_eq!(info.video, None);
        assert_eq!(info.audio.as_deref(), Some("mp3"));
    }

    #[test]
    fn sizes_fit_and_stay_even() {
        assert_eq!(fit(1080, 1920, 640), (360, 640));
        assert_eq!(fit(100, 50, 640), (100, 50));
        assert_eq!(fit(1921, 1, 96), (96, 2));
    }

    #[test]
    fn crops_stay_inside() {
        assert!(Crop::new(0.0, 0.5, 1.0, 0.5).is_ok());
        assert!(Crop::new(0.5, 0.5, 0.6, 0.5).is_err());
        assert!(Crop::new(-0.1, 0.0, 0.5, 0.5).is_err());
        assert!(Crop::new(0.0, 0.0, 0.0, 0.5).is_err());
    }
}
