//! Watches a whole video. FFmpeg makes the video, so everything in it is
//! known. Needs FFmpeg, so it only runs when asked for:
//! `cargo test --test whole -- --ignored`

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Ten seconds: a new colour every second, and a beep on every half second
/// (120 per minute) from the start to the end.
fn make_video(dir: &Path) -> PathBuf {
    let path = dir.join("known.mp4");
    let ffmpeg = std::env::var("SEEHEAR_FFMPEG").unwrap_or_else(|_| "ffmpeg".into());
    let colours = ["red", "blue", "yellow", "black", "white", "green", "orange", "navy", "pink", "gray"];
    let mut command = Command::new(ffmpeg);
    command.args(["-v", "error", "-y"]);
    for colour in colours {
        command.args(["-f", "lavfi", "-i", &format!("color={colour}:s=360x640:r=30:d=1")]);
    }
    let beeps = "aevalsrc='0.6*sin(2*PI*90*mod(t,0.5))*exp(-25*mod(t,0.5))':s=44100:d=10";
    command.args(["-f", "lavfi", "-i", beeps]);
    command.args(["-filter_complex", "concat=n=10:v=1:a=0[v]", "-map", "[v]", "-map", "10:a"]);
    let status =
        command.args(["-pix_fmt", "yuv420p"]).arg(&path).status().expect("FFmpeg is needed for this test");
    assert!(status.success());
    path
}

fn seehear(home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_seehear"))
        .args(args)
        .env("SEEHEAR_HOME", home)
        // No speech model, also not one that lies around on this computer.
        .env("HF_HOME", home)
        .env_remove("SEEHEAR_MODEL")
        .output()
        .unwrap()
}

#[test]
#[ignore = "needs FFmpeg"]
fn a_whole_video_is_understood() {
    let dir = std::env::temp_dir().join(format!("seehear-whole-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let video = make_video(&dir);
    let (home, video) = (dir.join("home"), video.to_str().unwrap().to_owned());
    let out = dir.join("out").to_str().unwrap().to_owned();

    let watched = seehear(&home, &["watch", &video, "--out", &out]);
    let text = String::from_utf8_lossy(&watched.stdout);
    assert!(watched.status.success(), "{}", String::from_utf8_lossy(&watched.stderr));
    for part in [
        "upright 360x640",
        "Cutting: 9 cuts",
        "beat of 120 BPM",
        "9 of 9 cuts fall on the beat",
        "seehear setup",
    ] {
        assert!(text.contains(part), "{part} is missing in\n{text}");
    }
    let sheet = std::fs::read(Path::new(&out).join("watch-1.jpg")).unwrap();
    assert_eq!(&sheet[..2], &[0xff, 0xd8]);

    let looked = seehear(&home, &["look", &video, "--at", "0:02.5", "--crop", "0,0,1,0.5", "--out", &out]);
    assert!(String::from_utf8_lossy(&looked.stdout).contains("at 0:02.5"));
    let listened = seehear(&home, &["listen", &video, "--from", "2", "--to", "4", "--out", &out]);
    let text = String::from_utf8_lossy(&listened.stdout);
    let beats = text.lines().find_map(|line| line.strip_prefix("Beats in seconds: ")).expect("no beats");
    let beats: Vec<f64> = beats.split(' ').map(|beat| beat.parse().unwrap()).collect();
    assert!((3..=5).contains(&beats.len()), "{beats:?}");
    assert!(beats.iter().all(|at| (at * 2.0 - (at * 2.0).round()).abs() < 0.06), "{beats:?}");

    let late = seehear(&home, &["look", &video, "--at", "60"]);
    assert!(!late.status.success());
    assert!(String::from_utf8_lossy(&late.stderr).contains("after the end"));
    let _ = std::fs::remove_dir_all(&dir);
}
