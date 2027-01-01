//! One video being watched. Looking, listening and writing down run side by
//! side; whoever asks gets what is there so far, and the rest goes on.

use crate::ffmpeg::{self, Info};
use crate::link::{self, About};
use crate::scan::{self, Scan};
use crate::sound::{self, Sound};
use crate::speech::{Line, Whisper};
use crate::tools;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc};
use std::time::{Duration, Instant, SystemTime};

/// Raised when old results would no longer fit the program.
const FORMAT: u32 = 1;
const KEEP: Duration = Duration::from_secs(7 * 24 * 3600);
/// The speech model takes a lot of memory, so it leaves after this time.
const IDLE: Duration = Duration::from_secs(120);

/// Everything found out so far.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Findings {
    format: u32,
    pub name: String,
    pub info: Info,
    pub about: Option<About>,
    pub scan: Option<Scan>,
    pub sound: Option<Sound>,
    pub speech: Speech,
    /// What could not be done, in words.
    pub problems: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Speech {
    pub lines: Vec<Line>,
    /// Short name such as "en".
    pub language: Option<String>,
    /// Written down up to this time.
    pub until: f64,
    pub done: bool,
}

#[derive(Default)]
struct Shared {
    findings: Mutex<Findings>,
    changed: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Findings> {
        self.findings.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn change(&self, f: impl FnOnce(&mut Findings)) {
        f(&mut self.lock());
        self.changed.notify_all();
    }
}

impl Findings {
    pub fn finished(&self) -> bool {
        self.scan.is_some() && self.sound.is_some() && self.speech.done
    }
}

#[derive(Clone)]
pub struct Video {
    pub path: PathBuf,
    /// Folder for everything that belongs to this video.
    pub dir: PathBuf,
    shared: Arc<Shared>,
}

fn cache() -> PathBuf {
    tools::home().join("cache")
}

fn cache_name(key: &str) -> String {
    Sha256::digest(key.as_bytes()).iter().take(8).map(|b| format!("{b:02x}")).collect()
}

/// Deletes downloads and results that were not used for a week, or all.
pub fn clean(all: bool) -> usize {
    let mut gone = 0;
    for entry in std::fs::read_dir(cache()).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let ours = name.to_str().is_some_and(|n| n.len() == 16 && n.chars().all(|c| c.is_ascii_hexdigit()));
        let used = std::fs::metadata(entry.path().join("used")).and_then(|m| m.modified());
        let old = used.map_or(true, |t| SystemTime::now().duration_since(t).is_ok_and(|age| age > KEEP));
        if ours && (all || old) && std::fs::remove_dir_all(entry.path()).is_ok() {
            gone += 1;
        }
    }
    gone
}

impl Video {
    /// Opens a file or a link and starts to watch it.
    pub fn open(source: &str) -> Result<Video> {
        clean(false);
        let source = source.trim().trim_matches('"');
        let (key, file) = if link::is_link(source) {
            (source.to_owned(), None)
        } else {
            let path = std::path::absolute(source)?;
            let data = std::fs::metadata(&path).map_err(|_| anyhow::anyhow!("there is no file {source}"))?;
            let changed = data.modified().ok().and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok());
            (format!("{}|{}|{changed:?}", path.display(), data.len()), Some(path))
        };
        let dir = cache().join(cache_name(&key));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("used"), "")?;

        let saved = std::fs::read(dir.join("findings.json")).ok();
        let saved = saved.and_then(|json| serde_json::from_slice::<Findings>(&json).ok());
        let saved = saved.filter(|f| f.format == FORMAT && f.finished());
        let known = file.clone().or_else(|| link::video_in(&dir));
        if let (Some(findings), Some(path)) = (saved, &known) {
            let shared = Shared { findings: Mutex::new(findings), changed: Condvar::new() };
            return Ok(Video { path: path.clone(), dir, shared: Arc::new(shared) });
        }

        // Getting ready takes longer than most downloads, so both start now.
        std::thread::spawn(|| caught(whisper).map(drop));
        let (path, about) = match file {
            Some(path) => (path, None),
            None => link::fetch(source, &dir).map(|(path, about)| (path, Some(about)))?,
        };
        let info = ffmpeg::probe(&path)?;
        let name = match file_name(&path) {
            _ if about.is_some() => source.to_owned(),
            name => name,
        };
        let findings = Findings { format: FORMAT, name, info, about, ..Findings::default() };
        let shared = Arc::new(Shared { findings: Mutex::new(findings), changed: Condvar::new() });
        let video = Video { path, dir, shared };
        video.start();
        Ok(video)
    }

    pub fn findings(&self) -> Findings {
        self.shared.lock().clone()
    }

    /// Waits until everything is done, at most this long. `tell` hears about
    /// the progress, from 0 to 1.
    pub fn wait(&self, longest: Duration, tell: &mut dyn FnMut(f64)) -> Findings {
        let start = Instant::now();
        let mut findings = self.shared.lock();
        while !findings.finished() {
            let Some(left) = longest.checked_sub(start.elapsed()).filter(|d| !d.is_zero()) else { break };
            let share = findings.speech.until / findings.info.seconds.max(0.1);
            let ready = [findings.scan.is_some(), findings.sound.is_some()].iter().filter(|r| **r).count();
            tell(0.15 * ready as f64 + 0.7 * share.min(1.0));
            let pause = left.min(Duration::from_secs(2));
            findings =
                self.shared.changed.wait_timeout(findings, pause).unwrap_or_else(PoisonError::into_inner).0;
        }
        findings.clone()
    }

    fn start(&self) {
        let info = self.shared.lock().info.clone();
        // The one who writes down wants to know first where there is sound.
        let (heard, hear) = mpsc::channel::<Vec<(f64, f64)>>();

        let (video, look) = (self.clone(), info.clone());
        std::thread::spawn(move || {
            let result = match look.video {
                Some(_) => caught(|| scan::scan(&video.path, &look)),
                None => Ok(Scan::default()),
            };
            video.finish("The pictures could not be scanned", result, |f, scan| f.scan = Some(scan));
        });

        let (video, listen) = (self.clone(), info.clone());
        std::thread::spawn(move || {
            let result = match listen.audio {
                Some(_) => caught(|| sound::listen(&video.path)),
                None => Ok(Sound::default()),
            };
            let _ = heard.send(result.as_ref().map(|s| s.silences.clone()).unwrap_or_default());
            video.finish("The sound could not be examined", result, |f, sound| f.sound = Some(sound));
        });

        let video = self.clone();
        std::thread::spawn(move || {
            let result = match info.audio {
                Some(_) => video.write_down(&hear.recv().unwrap_or_default()),
                None => Ok(None),
            };
            video.finish("The words could not be written down", result, |f, language| {
                f.speech.language = language;
                f.speech.until = f.info.seconds;
                f.speech.done = true;
            });
        });
    }

    fn finish<T: Default>(&self, trouble: &str, result: Result<T>, store: impl FnOnce(&mut Findings, T)) {
        let problem = result.as_ref().err().map(|e| format!("{trouble}: {e:#}"));
        self.shared.change(|f| {
            store(f, result.unwrap_or_default());
            f.problems.extend(problem);
        });
        let findings = self.shared.lock();
        // A result with a problem is not kept, so the next try starts again.
        if findings.finished()
            && findings.problems.is_empty()
            && let Ok(json) = serde_json::to_vec(&*findings)
        {
            let _ = std::fs::write(self.dir.join("findings.json"), json);
        }
    }

    fn write_down(&self, silences: &[(f64, f64)]) -> Result<Option<String>> {
        let result = caught(|| self.words(silences));
        if result.is_ok() || !crate::weights::give_up_card() {
            return result;
        }
        // The memory of the graphics card may be full, or its driver broken.
        unload(&mut LOADED.lock().unwrap_or_else(PoisonError::into_inner));
        self.shared.change(|f| {
            f.speech.lines.clear();
            f.speech.until = 0.0;
        });
        caught(|| self.words(silences))
    }

    fn words(&self, silences: &[(f64, f64)]) -> Result<Option<String>> {
        let whisper = whisper()?;
        let samples = ffmpeg::samples(&self.path, crate::speech::RATE, None)?;
        // Windows that are silent from end to end are skipped.
        let worth = |from: f64, to: f64| !silences.iter().any(|s| s.0 <= from + 0.1 && s.1 >= to - 0.1);
        whisper.write_down(&samples, &worth, &mut |lines, until| {
            self.shared.change(|f| {
                f.speech.lines.extend_from_slice(lines);
                f.speech.until = until;
            });
            true
        })
    }
}

fn file_name(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// A panic would leave the agent waiting for an answer that never comes.
fn caught<T>(work: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
        .unwrap_or_else(|_| Err(anyhow::anyhow!("the program ran into an error")))
}

/// The loaded model, shared by all videos of this program.
static LOADED: Mutex<Loaded> = Mutex::new(None);
type Loaded = Option<(PathBuf, Arc<Whisper>, Instant)>;

/// Forgets the model and gives its memory back. Dropping alone is not enough:
/// the graphics library keeps what it once had for later, gigabytes of it.
fn unload(loaded: &mut Loaded) {
    if let Some((_, model, _)) = loaded.take() {
        let device = model.device().clone();
        // With a broken driver this may fail too, and there is nothing left to do.
        let _ = caught(move || {
            drop(model);
            device.memory_cleanup();
            Ok(())
        });
    }
}

/// How long the model may wait for the next video. `SEEHEAR_IDLE` sets it, in
/// seconds.
fn idle() -> Duration {
    let wish = std::env::var("SEEHEAR_IDLE").ok().and_then(|s| s.trim().parse().ok());
    wish.map_or(IDLE, Duration::from_secs)
}

fn whisper() -> Result<Arc<Whisper>> {
    let dir = tools::speech_model()?;
    let mut loaded = LOADED.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((from, model, used)) = &mut *loaded
        && *from == dir
    {
        *used = Instant::now();
        return Ok(model.clone());
    }
    let (device, dtype) = crate::weights::device();
    let model = Arc::new(Whisper::load(&dir, (device.clone(), dtype))?);
    model.warm_up()?;
    // Loading and warming up need far more than the model itself.
    device.memory_cleanup();
    let first = loaded.is_none();
    *loaded = Some((dir, model.clone(), Instant::now()));
    drop(loaded);
    if first {
        std::thread::spawn(|| {
            let idle = idle();
            loop {
                std::thread::sleep((idle / 4).clamp(Duration::from_secs(1), Duration::from_secs(20)));
                let mut loaded = LOADED.lock().unwrap_or_else(PoisonError::into_inner);
                let Some((_, model, used)) = &mut *loaded else { return };
                if Arc::strong_count(model) > 1 {
                    *used = Instant::now();
                } else if used.elapsed() > idle {
                    unload(&mut loaded);
                    return;
                }
            }
        });
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_in_the_cache_are_short_and_differ() {
        let (a, b) = (cache_name("https://a"), cache_name("https://b"));
        assert_eq!(a.len(), 16);
        assert_ne!(a, b);
        assert_eq!(a, cache_name("https://a"));
    }

    #[test]
    fn a_missing_file_is_said_so() {
        let error = Video::open("no-such-video.mp4").err().unwrap();
        assert_eq!(error.to_string(), "there is no file no-such-video.mp4");
    }

    #[test]
    fn a_panic_becomes_an_error() {
        assert!(caught::<()>(|| panic!("broken")).is_err());
        assert_eq!(caught(|| Ok(1)).unwrap(), 1);
    }

    #[test]
    fn findings_are_done_when_all_three_are() {
        let mut f = Findings { scan: Some(Scan::default()), ..Findings::default() };
        assert!(!f.finished());
        f.sound = Some(Sound::default());
        f.speech.done = true;
        assert!(f.finished());
    }
}
