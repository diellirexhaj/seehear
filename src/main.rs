use anyhow::{Context as _, Result, bail};
use clap::{Args, Parser, Subcommand};
use seehear::ffmpeg::Crop;
use seehear::report::read_time;
use seehear::service::{Part, Service, tokens};
use seehear::{mcp, tools, watch};
use std::io::{IsTerminal as _, Write as _};
use std::path::PathBuf;
use std::time::Duration;

/// Eyes and ears for AI agents: watch a video or a link, and get the right
/// pictures, the words, the music and the sounds.
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    task: Task,
}

#[derive(Subcommand)]
enum Task {
    /// Watch a whole video: facts, timeline and sheets of pictures
    Watch {
        #[command(flatten)]
        video: Source,
        #[command(flatten)]
        part: Stretch,
        /// How many pictures at most (1 to 48)
        #[arg(long)]
        pictures: Option<usize>,
    },
    /// Look closer: sharp pictures of exact moments
    Look {
        #[command(flatten)]
        video: Source,
        /// A moment, in seconds or as 1:02.5; can be given several times
        #[arg(long, value_parser = moment)]
        at: Vec<f64>,
        #[command(flatten)]
        part: Stretch,
        /// Pictures between --from and --to
        #[arg(long)]
        count: Option<usize>,
        /// Part of the picture as x,y,width,height from 0 to 1
        #[arg(long, value_parser = crop)]
        crop: Option<Crop>,
    },
    /// Listen closer: words, beats, hits, and a picture of the sound
    Listen {
        #[command(flatten)]
        video: Source,
        #[command(flatten)]
        part: Stretch,
    },
    /// Run as MCP server, for agents
    Mcp,
    /// Show how to connect Claude, Codex, Cursor and others
    Connect,
    /// Get what is missing: FFmpeg, yt-dlp and a speech model
    Setup {
        /// Do not ask before downloading
        #[arg(long)]
        yes: bool,
        /// Speech model: base, small or large-v3-turbo. Without this, one that
        /// is already there is fine, else small, or base without a graphics card
        #[arg(long)]
        model: Option<String>,
    },
    /// Show what is there and what is missing
    Doctor,
    /// Delete downloaded videos and saved results
    Clean,
}

#[derive(Args)]
struct Source {
    /// Path of a file, or a link
    video: String,
    /// Folder for the pictures (default: next to the saved results)
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args)]
struct Stretch {
    /// Start, in seconds or as 1:02.5
    #[arg(long, value_parser = moment)]
    from: Option<f64>,
    /// End, in seconds or as 1:02.5
    #[arg(long, value_parser = moment)]
    to: Option<f64>,
}

fn moment(text: &str) -> Result<f64, String> {
    read_time(text).ok_or_else(|| "not a time, use seconds or 1:02.5".into())
}

fn crop(text: &str) -> Result<Crop, String> {
    let n: Vec<f64> = text.split(',').filter_map(|p| p.trim().parse().ok()).collect();
    let [x, y, w, h] = n[..] else { return Err("needs four numbers: x,y,width,height".into()) };
    Crop::new(x, y, w, h).map_err(|e| e.to_string())
}

fn main() {
    if let Err(e) = run(Cli::parse().task) {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run(task: Task) -> Result<()> {
    // On the command line there is no hurry.
    let patience = Duration::from_secs(24 * 3600);
    let mut service = Service::default();
    let mut tell = progress();
    match task {
        Task::Watch { video, part, pictures } => {
            let parts = service.watch(&video.video, pictures, (part.from, part.to), patience, &mut tell)?;
            show(parts, video.out, "watch")
        }
        Task::Look { video, at, part, count, crop } => {
            show(service.look(&video.video, &at, (part.from, part.to), count, crop)?, video.out, "look")
        }
        Task::Listen { video, part } => show(
            service.listen(&video.video, (part.from, part.to), patience, &mut tell)?,
            video.out,
            "listen",
        ),
        Task::Mcp => mcp::serve(std::io::stdin().lock(), std::io::stdout().lock()),
        Task::Connect => connect(),
        Task::Setup { yes, model } => setup(yes, model.as_deref()),
        Task::Doctor => doctor(),
        Task::Clean => {
            println!("{} saved videos deleted", watch::clean(true));
            Ok(())
        }
    }
}

/// A percentage in the terminal; nothing when the output goes to a program.
fn progress() -> impl FnMut(f64) {
    let person = std::io::stderr().is_terminal();
    move |share| {
        if person {
            eprint!("\r{:3.0} % ", share * 100.0);
            let _ = std::io::stderr().flush();
        }
    }
}

fn show(parts: Vec<Part>, out: Option<PathBuf>, name: &str) -> Result<()> {
    if std::io::stderr().is_terminal() {
        eprint!("\r      \r");
    }
    let dir = out.unwrap_or_else(|| tools::home().join("pictures"));
    let mut number = 0;
    for part in parts {
        match part {
            Part::Text(text) => println!("{}", text.trim_end()),
            Part::Jpeg { data, width, height } => {
                number += 1;
                std::fs::create_dir_all(&dir)?;
                let file = dir.join(format!("{name}-{number}.jpg"));
                std::fs::write(&file, data).with_context(|| format!("cannot write {}", file.display()))?;
                println!("[{}] {width}x{height}, about {} tokens", file.display(), tokens(width, height));
            }
        }
    }
    Ok(())
}

fn connect() -> Result<()> {
    let program = std::env::current_exe()?;
    let path = program.display().to_string();
    let entry = serde_json::json!({"mcpServers": {"seehear": {"command": path, "args": ["mcp"]}}});
    println!("Claude Code:\n  claude mcp add --scope user seehear -- \"{path}\" mcp\n");
    println!("Codex:\n  codex mcp add seehear -- \"{path}\" mcp\n");
    println!("Claude Desktop, Cursor and others, in their MCP settings file:");
    println!("{}", serde_json::to_string_pretty(&entry)?);
    println!("\nStart the agent again afterwards, then send it a link or a file and ask about it.");
    Ok(())
}

fn doctor() -> Result<()> {
    let line = |name: &str, what: &str, found: Result<String>| match found {
        Ok(at) => println!("ok       {name}: {at}"),
        Err(e) => println!("missing  {name} ({what}): {e:#}"),
    };
    line("FFmpeg", "opens videos", tools::ffmpeg().map(|p| p.path.display().to_string()));
    line("yt-dlp", "opens links", tools::ytdlp().map(|p| p.path.display().to_string()));
    line("Speech model", "writes down words", tools::speech_model().map(|p| p.display().to_string()));
    let place = if seehear::weights::on_card() { "the graphics card" } else { "the processor" };
    println!("Words are written down on {place}");
    Ok(())
}

fn agree(yes: bool, question: &str) -> Result<bool> {
    print!("{question} [y/N] ");
    std::io::stdout().flush()?;
    if yes {
        println!("yes");
        return Ok(true);
    }
    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer)?;
    Ok(matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes"))
}

fn setup(yes: bool, wanted: Option<&str>) -> Result<()> {
    let names: Vec<&str> = tools::MODELS.iter().map(|m| m.name).collect();
    let wish = wanted.unwrap_or_else(|| if seehear::weights::on_card() { "small" } else { "base" });
    let Some(model) = tools::MODELS.iter().find(|m| m.name == wish) else {
        bail!("there is no model {wish}. Choose one of: {}", names.join(", "));
    };
    for (name, there) in [("ffmpeg", tools::ffmpeg().is_ok()), ("yt-dlp", tools::ytdlp().is_ok())] {
        if there {
            println!("{name} is there");
            continue;
        }
        match tools::installer(name) {
            Err(advice) => println!("{name} is missing: {advice}"),
            Ok(command) => {
                if agree(yes, &format!("{name} is missing. Run `{}`?", command.join(" ")))? {
                    let status = std::process::Command::new(command[0]).args(&command[1..]).status();
                    if !status.with_context(|| format!("{} does not start", command[0]))?.success() {
                        println!("{name} could not be installed");
                    }
                }
            }
        }
    }
    let there = match wanted {
        Some(name) => tools::find_model(name),
        None => tools::speech_model().ok(),
    };
    if let Some(dir) = there {
        if let Some(name) = wanted {
            tools::choose_model(name)?;
        }
        println!("The speech model is there: {}", dir.display());
        return Ok(());
    }
    let question = format!(
        "Download the speech model {} ({} MB, {}) from huggingface.co?",
        model.name, model.megabytes, model.about
    );
    if agree(yes, &question)? {
        let dir = tools::get_model(model)?;
        tools::choose_model(model.name)?;
        println!("Done: {}", dir.display());
    }
    Ok(())
}
