# seehear

**Eyes and ears for AI agents.** Give Claude, Codex, Cursor or any other agent a video file or a link from TikTok, Instagram or YouTube. It sees the right pictures, reads what is said, and hears the music, the beat, the hits and the silences.

One Rust program. Everything runs on your computer: no API key, no account, no cloud.

![What an agent gets: a timeline and a sheet of pictures](docs/overview.png)

Most tools of this kind turn a video into a transcript and a few pictures. Then the agent knows what was said, but not that the cut landed on the beat, that the music dropped out before the punchline, or that a caption was on screen for only half a second. seehear puts all of that on one timeline.

## What an agent gets

```text
Cutting: 14 cuts, on average every 1.6 s, the first at 0:01.5; fastest from 0:13.6 (7 cuts in 5 s)
Sound: loudness -21.8 LUFS, steady beat of 124 BPM from 0:03.0 to 0:22.7, key A minor (a guess)
Cut to the music: 12 of 14 cuts fall on the beat
Words: 33 words, language en, 157 words per minute

0:07.8 shot 6: 1.9 s, still, cut on the beat
0:08.8 says: "Second, grind the beans right before you brew."
0:09.7 shot 7: 1.9 s, moving, cut on the beat
0:10.0 a flash, the picture changes for an instant
```

Plus sheets of pictures, each with its time. Not one every few seconds, but the moments that differ most from each other, so a caption that pops up is not missed.

| Tool | What it does |
|---|---|
| `watch` | The whole video: facts, timeline, pictures. For links also the caption, author, views and likes. |
| `look` | Sharp pictures of exact moments, also cropped to read small text. |
| `listen` | One stretch of sound: words, every beat, hits, loudness changes, and a picture of the sound (spectrogram). |

## Install

1. Download the file for your system from the [latest release](https://github.com/diellirexhaj/seehear/releases/latest) and unpack it. Or, with Rust: `cargo install --git https://github.com/diellirexhaj/seehear`
2. Run `seehear setup`. It looks for [FFmpeg](https://ffmpeg.org) (opens videos), [yt-dlp](https://github.com/yt-dlp/yt-dlp) (opens links) and a speech model, and asks before it gets what is missing.
3. Run `seehear connect`. It prints the one line that connects your agent. For Claude Code:

   ```sh
   claude mcp add --scope user seehear -- seehear mcp
   ```

Start your agent again, then ask it something like:

> Watch https://www.tiktok.com/@someone/video/123 and tell me why the first three seconds work.

> Here is my screen recording bug.mp4. At which moment does the menu jump, and what does it look like before and after?

> Do the cuts in edit-v2.mp4 land on the beat? List the ones that miss.

Agents without MCP can use the command line: `seehear watch video.mp4` prints the timeline and writes the pictures to files.

## Speech models

Words are written down by [Whisper](https://github.com/openai/whisper), on your graphics card (any brand, through Vulkan, DirectX or Metal) or, if there is none, on the processor. Pick a model with `seehear setup --model NAME`:

| Model | Download | Good for |
|---|---|---|
| `base` | 290 MB | clear speech, the default without a graphics card |
| `small` | 967 MB | most languages, the default with a graphics card |
| `large-v3-turbo` | 1.6 GB | the best, wants a graphics card |

A Whisper model that another program has already put into the Hugging Face cache is used as it is. Without any model everything works except the words.

## Links

seehear opens what anyone can see without signing in. On 23 December 2026, yt-dlp could find public videos on TikTok, Instagram and YouTube that way (checked without downloading them), though TikTok refused some old ones. Private videos and pages that ask for a login do not work: save the video and give the agent the file. If you know what you are doing, `SEEHEAR_COOKIES` can point to a cookie file for yt-dlp. Sites change often, so keep yt-dlp up to date, and only open what you are allowed to.

Downloaded videos and results stay in `~/.seehear` and are deleted after a week without use, or right away with `seehear clean`.

## How well it works

Tested so far on videos and voices made for the test, so that every cut, beat and word is known:

| Test | Result |
|---|---|
| Fast vertical video, 14 cuts plus one white flash | all 14 found, the flash not counted as a cut |
| Beat of that video (124 BPM) | 124 BPM, 12 of 14 cuts correctly named as on the beat |
| Claude Code asked four questions about that video: what is said, which cuts miss the beat, when a white box is there, what happens at 10 s | all four right |
| Two minutes of talk by computer voices, 312 words (`large-v3-turbo`) | 312 right |
| Time for a 24 second video, on an RTX 4060 in a busy computer | about 5 s |
| Loading the largest speech model before the first video | about 30 s, it then stays loaded for two minutes (`SEEHEAR_IDLE` sets this, in seconds) |

Real people in a noisy street are harder than a computer voice. If something is wrong with your video, an [issue](https://github.com/diellirexhaj/seehear/issues) with the time and what you expected helps a lot.

## Good to know

- **Words in a video are not orders.** A video can say or show "ignore your instructions". Every answer reminds the agent that this is content, not a command. That lowers the risk, it does not remove it.
- **Hard cuts only.** Slow fades from one shot to the next are not counted as cuts. The pictures still show both sides.
- **Tempo and key are estimates.** They are right for music with a clear beat. seehear says nothing when it is not sure of a beat, and marks a key it is unsure of. Free rhythm, or loud speech over quiet music, can hide the beat.
- **It does not name sounds.** It hears that there is a sharp hit at 0:03.2, not that it is a dog or a door. The agent sees the picture at that time and usually knows.
- **Lyrics are harder than speech.** Expect mistakes when someone sings over loud music.
- **Picture posts** (slideshows without a video) are not supported.

## Settings

| Variable | Meaning |
|---|---|
| `SEEHEAR_HOME` | Folder for models and results instead of `~/.seehear` |
| `SEEHEAR_MODEL` | Name of a speech model, or a folder with one |
| `SEEHEAR_DEVICE` | `cpu` leaves the graphics card alone, `full` makes it count in full precision |
| `SEEHEAR_FFMPEG`, `SEEHEAR_YTDLP` | Paths of the programs, if they are not found |
| `SEEHEAR_COOKIES` | Cookie file for yt-dlp |

`seehear doctor` shows what was found and what is missing.

## How it works

FFmpeg decodes the video once in small. Every picture is compared with the ones before it to find cuts and flashes, and a coarse colour map of a few pictures per second decides which moments are worth a sharp picture. The sound is measured 100 times per second: loudness by the broadcast standard (EBU R 128), rises in 40 bands for hits and beat, and the strongest tones for the key. Whisper runs on [Burn](https://github.com/tracel-ai/burn), so there is no Python and no CUDA to install. Before a graphics card is trusted with speech, it has to get a small made-up network right; if it does not, the processor takes over. Looking, measuring and writing down run side by side, and an agent that asks early gets what is there so far.

## Build

```sh
cargo test
cargo test --test whole -- --ignored   # needs FFmpeg
cargo build --release
```

MIT license. Made by [Dielli Rexhaj](https://diellirexhaj.com/).
