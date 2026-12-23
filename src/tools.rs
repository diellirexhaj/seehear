//! Finds the programs and models that seehear needs, and gets the ones that
//! are missing when the user asks for it.

use anyhow::{Context as _, Result, bail};
use sha2::{Digest as _, Sha256};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Where models and finished work are kept.
pub fn home() -> PathBuf {
    if let Some(dir) = std::env::var_os("SEEHEAR_HOME") {
        return dir.into();
    }
    std::env::home_dir().unwrap_or_default().join(".seehear")
}

#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub path: PathBuf,
    before: Vec<String>,
}

impl std::fmt::Display for Program {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.path.display())?;
        self.before.iter().try_for_each(|part| write!(f, " {part}"))
    }
}

impl Program {
    pub fn command(&self) -> Command {
        let mut command = Command::new(&self.path);
        command.args(&self.before);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as _;
            // Without this every call flashes up a console window.
            command.creation_flags(0x0800_0000);
        }
        command
    }
}

fn from_variable(name: &str) -> Option<Program> {
    let path = PathBuf::from(std::env::var_os(name)?);
    path.is_file().then_some(Program { path, before: Vec::new() })
}

/// Agents often start programs with a short search path, so the usual places
/// are looked at as well.
fn folders() -> Vec<PathBuf> {
    let mut all: Vec<PathBuf> =
        std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    all.push(home().join("bin"));
    if cfg!(windows) {
        let variable = |name: &str| std::env::var_os(name).map(PathBuf::from).unwrap_or_default();
        all.push(variable("LOCALAPPDATA").join("Microsoft").join("WinGet").join("Links"));
        for python in std::fs::read_dir(variable("APPDATA").join("Python")).into_iter().flatten().flatten() {
            all.push(python.path().join("Scripts"));
        }
    } else {
        all.extend(["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"].map(PathBuf::from));
        all.extend(std::env::home_dir().map(|h| h.join(".local").join("bin")));
    }
    // A relative entry could point into a folder somebody else filled.
    all.retain(|dir| dir.is_absolute());
    all
}

fn find(name: &str) -> Option<PathBuf> {
    let file = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    folders().into_iter().map(|dir| dir.join(&file)).find(|path| path.is_file())
}

/// Many who use Python have FFmpeg without knowing: the package
/// `imageio-ffmpeg` brings it along.
fn from_python() -> Option<PathBuf> {
    let base = if cfg!(windows) {
        PathBuf::from(std::env::var_os("APPDATA")?).join("Python")
    } else {
        std::env::home_dir()?.join(".local").join("lib")
    };
    let versions = std::fs::read_dir(base).ok()?.flatten();
    let folders = versions.map(|v| v.path().join("site-packages").join("imageio_ffmpeg").join("binaries"));
    folders.filter_map(|dir| std::fs::read_dir(dir).ok()).flatten().flatten().map(|file| file.path()).find(
        |path| path.is_file() && path.file_name().is_some_and(|n| n.to_string_lossy().starts_with("ffmpeg-")),
    )
}

pub fn ffmpeg() -> Result<Program> {
    from_variable("SEEHEAR_FFMPEG")
        .or_else(|| find("ffmpeg").or_else(from_python).map(|path| Program { path, before: Vec::new() }))
        .context("FFmpeg is missing. It opens the videos. Run `seehear setup` to get it")
}

pub fn ytdlp() -> Result<Program> {
    let module = || {
        let path = find("python3").or_else(|| find("python"))?;
        let program = Program { path, before: vec!["-m".into(), "yt_dlp".into()] };
        let works = program.command().arg("--version").stdout(Stdio::null()).stderr(Stdio::null()).status();
        works.is_ok_and(|s| s.success()).then_some(program)
    };
    from_variable("SEEHEAR_YTDLP")
        .or_else(|| find("yt-dlp").map(|path| Program { path, before: Vec::new() }))
        .or_else(module)
        .context("yt-dlp is missing. It opens links. Run `seehear setup` to get it")
}

/// A speech model on Hugging Face, fixed to one version.
pub struct Model {
    pub name: &'static str,
    repository: &'static str,
    revision: &'static str,
    pub megabytes: u32,
    sha256: &'static str,
    pub about: &'static str,
}

include!("models.rs");

const MODEL_FILES: [&str; 4] =
    ["config.json", "generation_config.json", "tokenizer.json", "model.safetensors"];

fn complete(dir: &Path) -> bool {
    MODEL_FILES.iter().all(|file| dir.join(file).is_file())
}

/// A speech model with this name: from `seehear setup`, or one that another
/// program already downloaded.
pub fn find_model(name: &str) -> Option<PathBuf> {
    let own = home().join("models").join(format!("whisper-{name}"));
    std::iter::once(own).chain(shared(name)).find(|dir| complete(dir))
}

/// Remembers which model to use when there are several.
pub fn choose_model(name: &str) -> Result<()> {
    std::fs::create_dir_all(home().join("models"))?;
    Ok(std::fs::write(home().join("models").join("chosen"), name)?)
}

/// Folder of the speech model: the one that was asked for, else the chosen
/// one, else any that is there.
pub fn speech_model() -> Result<PathBuf> {
    let missing = "there is no speech model yet. Run `seehear setup` to get one";
    if let Ok(wanted) = std::env::var("SEEHEAR_MODEL") {
        let dir = PathBuf::from(&wanted);
        return if complete(&dir) { Some(dir) } else { find_model(&wanted) }
            .with_context(|| format!("SEEHEAR_MODEL is {wanted}, but there is no such model"));
    }
    let chosen = std::fs::read_to_string(home().join("models").join("chosen")).unwrap_or_default();
    [chosen.trim(), "small", "base", "large-v3-turbo", "medium", "tiny"]
        .into_iter()
        .filter(|name| !name.is_empty())
        .find_map(find_model)
        .context(missing)
}

/// Copies of a model in the cache of the Hugging Face tools.
fn shared(name: &str) -> Vec<PathBuf> {
    let cache = std::env::var_os("HF_HOME")
        .map(PathBuf::from)
        .or_else(|| Some(std::env::home_dir()?.join(".cache").join("huggingface")))
        .unwrap_or_default();
    let versions = cache.join("hub").join(format!("models--openai--whisper-{name}")).join("snapshots");
    std::fs::read_dir(versions).into_iter().flatten().flatten().map(|entry| entry.path()).collect()
}

/// Gets one speech model. The big file is only kept if it is the expected one.
pub fn get_model(model: &Model) -> Result<PathBuf> {
    let dir = home().join("models").join(format!("whisper-{}", model.name));
    std::fs::create_dir_all(&dir)?;
    for file in MODEL_FILES {
        let target = dir.join(file);
        if target.is_file() {
            continue;
        }
        let url = format!("https://huggingface.co/{}/resolve/{}/{file}", model.repository, model.revision);
        let expected = (file == "model.safetensors").then_some(model.sha256);
        download(&url, &target, expected).with_context(|| format!("{file} could not be downloaded"))?;
    }
    Ok(dir)
}

fn download(url: &str, target: &Path, sha256: Option<&str>) -> Result<()> {
    let mut answer = ureq::get(url).call()?;
    let size: Option<u64> =
        answer.headers().get("content-length").and_then(|v| v.to_str().ok()).and_then(|v| v.parse().ok());
    let mut body = answer.body_mut().with_config().limit(8 << 30).reader();
    let partial = target.with_extension("part");
    let mut file = std::io::BufWriter::new(std::fs::File::create(&partial)?);
    let mut hash = Sha256::new();
    let mut block = vec![0u8; 1 << 20];
    let (mut done, mut shown) = (0u64, 0);
    loop {
        let n = body.read(&mut block)?;
        if n == 0 {
            break;
        }
        hash.update(&block[..n]);
        file.write_all(&block[..n])?;
        done += n as u64;
        if let Some(percent) =
            size.filter(|&s| s > 50 << 20).map(|s| done * 100 / s).filter(|&p| p >= shown + 10)
        {
            shown = percent;
            println!("  {percent} %");
        }
    }
    file.flush()?;
    drop(file);
    let found: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let short = size.is_some_and(|s| s != done);
    if short || sha256.is_some_and(|wanted| wanted != found) {
        let _ = std::fs::remove_file(&partial);
        if short {
            bail!("the download stopped too early");
        }
        bail!("this is not the expected file (checksum {found}), so it was deleted");
    }
    std::fs::rename(&partial, target)?;
    Ok(())
}

/// The command of this system's own package manager, or advice in words.
pub fn installer(program: &str) -> std::result::Result<Vec<&'static str>, String> {
    let ffmpeg = program == "ffmpeg";
    if cfg!(windows) {
        let id = if ffmpeg { "Gyan.FFmpeg" } else { "yt-dlp.yt-dlp" };
        let mut command = vec!["winget", "install", "--exact", "--id", id];
        command.extend(["--accept-source-agreements", "--accept-package-agreements"]);
        Ok(command)
    } else if cfg!(target_os = "macos") {
        Ok(vec!["brew", "install", if ffmpeg { "ffmpeg" } else { "yt-dlp" }])
    } else if ffmpeg {
        Err("install it with the package manager of your system, for example: sudo apt install ffmpeg".into())
    } else {
        Err("install it with: pipx install yt-dlp (the packages of most systems are too old)".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_needs_all_its_files() {
        let dir = crate::TestDir::new("model");
        for file in &MODEL_FILES[..3] {
            std::fs::write(dir.0.join(file), "{}").unwrap();
        }
        assert!(!complete(&dir.0));
        std::fs::write(dir.0.join(MODEL_FILES[3]), "").unwrap();
        assert!(complete(&dir.0));
    }

    #[test]
    fn models_are_pinned() {
        for model in &MODELS {
            assert_eq!(model.sha256.len(), 64, "{}", model.name);
            assert_eq!(model.revision.len(), 40, "{}", model.name);
        }
    }

    #[test]
    fn only_absolute_folders_are_searched() {
        assert!(folders().iter().all(|dir| dir.is_absolute()));
    }
}
