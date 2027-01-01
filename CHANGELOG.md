# Changelog

## Unreleased

- The speech model now gives its memory back when it is not in use. Before, every open program kept several gigabytes until it was closed.
- It leaves after two minutes without a video, no longer five. `SEEHEAR_IDLE` sets the time in seconds.

## 0.1.0

First release.

- `watch`, `look` and `listen` for video and sound files and for links, as an MCP server and on the command line.
- Cuts, flashes, movement, and the pictures that differ most from each other.
- Loudness, silences, tempo and beats, key, hits, level changes, a picture of the sound, and how many cuts fall on the beat.
- Words with times, written down by Whisper on the graphics card or the processor.
- `setup`, `connect`, `doctor` and `clean`.
