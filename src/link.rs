//! Opens links with yt-dlp, which knows TikTok, Instagram, YouTube and many
//! other sites. Only what anyone can see without signing in, unless the user
//! gives it a cookie file.

use crate::tools;
use anyhow::{Context as _, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Stdio;

/// What the site says about a video.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct About {
    pub site: String,
    pub title: String,
    pub author: String,
    pub text: String,
    pub music: String,
    pub date: String,
    pub views: Option<u64>,
    pub likes: Option<u64>,
    pub comments: Option<u64>,
    pub shares: Option<u64>,
}

pub fn is_link(source: &str) -> bool {
    let lower = source.trim().to_ascii_lowercase();
    lower.starts_with("https://") || lower.starts_with("http://")
}

/// Downloads the video into this folder.
pub fn fetch(url: &str, dir: &Path) -> Result<(PathBuf, About)> {
    let program = tools::ytdlp()?;
    let ffmpeg = tools::ffmpeg()?;
    let mut command = program.command();
    // The settings of the user are not read: they could start other programs.
    command.args(["--ignore-config", "--no-playlist", "--no-progress", "--no-warnings", "--no-mtime"]);
    command.args(["--socket-timeout", "20", "--retries", "2", "--max-filesize", "1G"]);
    command.args(["--match-filters", "!is_live", "--write-info-json", "--ffmpeg-location"]).arg(&ffmpeg.path);
    // Full HD is more than an agent sees, and H.264 is the quickest to open.
    command.args([
        "-f",
        "b[vcodec^=h264]/b[vcodec^=avc1][height>=700]/bv*[vcodec^=avc1][height<=1920]+ba/b/bv*+ba",
    ]);
    if let Some(cookies) = std::env::var_os("SEEHEAR_COOKIES") {
        command.arg("--cookies").arg(cookies);
    }
    command.arg("-o").arg(dir.join("video.%(ext)s")).args([
        "--print",
        "after_move:filepath",
        "--",
        url.trim(),
    ]);
    let output = command.stdin(Stdio::null()).output().context("yt-dlp does not start")?;
    if !output.status.success() {
        bail!("{}", explain(&String::from_utf8_lossy(&output.stderr)));
    }
    let about = std::fs::read(dir.join("video.info.json"))
        .ok()
        .and_then(|json| serde_json::from_slice::<Value>(&json).ok())
        .map(|json| read_about(&json))
        .unwrap_or_default();
    let printed = String::from_utf8_lossy(&output.stdout);
    let printed = printed.lines().rev().map(|line| PathBuf::from(line.trim())).find(|p| p.is_file());
    let path = printed.or_else(|| video_in(dir)).context("the site gave no video for this link")?;
    Ok((path, about))
}

/// The finished video of an earlier download.
pub fn video_in(dir: &Path) -> Option<PathBuf> {
    std::fs::read_dir(dir).ok()?.flatten().map(|entry| entry.path()).find(|path| {
        path.file_stem().is_some_and(|stem| stem == "video")
            && path.extension().is_some_and(|e| e != "part" && e != "json" && e != "ytdl")
    })
}

fn read_about(json: &Value) -> About {
    let text = |names: &[&str]| {
        let found = names.iter().filter_map(|name| json[name].as_str()).find(|s| !s.trim().is_empty());
        found.unwrap_or_default().trim().to_owned()
    };
    let date = text(&["upload_date"]);
    let title = text(&["title"]);
    let music = match (text(&["track"]), text(&["artist"])) {
        (track, artist) if !track.is_empty() && !artist.is_empty() => format!("{track} by {artist}"),
        (track, _) => track,
    };
    let about = text(&["description"]);
    About {
        // "Generic" is what yt-dlp calls a page it does not know.
        site: match text(&["extractor_key"]).as_str() {
            "Generic" => text(&["webpage_url_domain"]),
            known => known.to_owned(),
        },
        author: text(&["uploader", "channel", "uploader_id"]),
        // Short videos often have the same text twice.
        text: if about == title { String::new() } else { about },
        title,
        music,
        date: match date.len() {
            8 if date.is_ascii() => format!("{}-{}-{}", &date[..4], &date[4..6], &date[6..]),
            _ => String::new(),
        },
        views: json["view_count"].as_u64(),
        likes: json["like_count"].as_u64(),
        comments: json["comment_count"].as_u64(),
        shares: json["repost_count"].as_u64(),
    }
}

/// Turns the messages of yt-dlp into something one can act on.
fn explain(error: &str) -> String {
    let last =
        error.lines().rev().find(|l| l.contains("ERROR")).or_else(|| error.lines().last()).unwrap_or("");
    let last = last.trim().trim_start_matches("ERROR: ");
    let lower = last.to_ascii_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| lower.contains(w));
    let advice = if has(&["ip address is blocked"]) {
        "The site does not give out this video here: it may be deleted, private, or blocked in your country. If you can still see it in the app, save it and give me the file"
    } else if has(&["login", "log in", "sign in", "cookies", "private", "not comfortable", "rate-limit"]) {
        "The site only shows this to people who are signed in. Save the video on your phone or computer and give me the file instead"
    } else if has(&["unsupported url", "no video", "there is no video"]) {
        "There is no video behind this link. Picture posts are not supported"
    } else if has(&["403", "unable to extract", "impersonat", "unexpected response", "status code"]) {
        "The site has probably changed. Update yt-dlp and try again, or save the video and give me the file"
    } else if has(&["unavailable", "removed", "404", "does not exist"]) {
        "The video is gone, or not available in this country"
    } else {
        "The link could not be opened"
    };
    let detail: String = last.chars().take(300).collect();
    format!("{advice}. (yt-dlp: {detail})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn links_and_files_are_told_apart() {
        assert!(is_link(" https://www.tiktok.com/@a/video/1"));
        assert!(is_link("HTTP://example.com/a.mp4"));
        assert!(!is_link("C:\\videos\\https.mp4"));
        assert!(!is_link("--exec=calc"));
        assert!(!is_link("file:///etc/passwd"));
    }

    #[test]
    fn reads_what_the_site_says() {
        let json = serde_json::json!({
            "extractor_key": "TikTok", "title": "Coffee tips #coffee", "description": "Coffee tips #coffee",
            "uploader": "barista", "upload_date": "20261201", "view_count": 1200, "like_count": 34,
            "track": "Lo-fi", "artist": "Someone",
        });
        let about = read_about(&json);
        assert_eq!((about.site.as_str(), about.author.as_str()), ("TikTok", "barista"));
        assert_eq!((about.text.as_str(), about.date.as_str()), ("", "2026-12-01"));
        assert_eq!((about.music.as_str(), about.views, about.shares), ("Lo-fi by Someone", Some(1200), None));
    }

    #[test]
    fn errors_say_what_to_do() {
        let private = "WARNING: x\nERROR: [Instagram] abc: Requested content is not available, rate-limit reached or login required";
        assert!(explain(private).starts_with("The site only shows this to people who are signed in"));
        assert!(explain("ERROR: Unsupported URL: https://example.com").starts_with("There is no video"));
        let refused = "ERROR: [TikTok] 1: Your IP address is blocked from accessing this post";
        assert!(explain(refused).starts_with("The site does not give out this video here"));
        assert!(explain("").starts_with("The link could not be opened"));
    }
}
