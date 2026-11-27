# Repository Guidelines

## Project Structure & Module Organization
- `video-wall.py` — the whole tool (single-file CLI).
- `test_video_wall.py` — pytest unit tests for the pure helpers.
- `README.md` — options, controls and architecture for humans; this file only adds
  what an agent needs. Do not copy the option table here.
- Dev environment: `shell.nix` (ffmpeg, python3, pygame, pytest, ruff) and `.envrc`
  (`use nix` for direnv).

## Commands
- `direnv allow` — load the nix shell (or `nix-shell` for a one-off shell).
- `python3 video-wall.py <folder>` — run the wall, e.g.
  `python3 video-wall.py ~/videos --count 9 --grid 3x3`.
- `ruff check .` — lint.
- `python3 -m pytest` — unit tests; no display, no ffmpeg, no sound needed.
- Smoke test: `python3 video-wall.py ./clips -n 4 --no-audio --hwaccel off`.

Runtime dependencies: `ffmpeg`, `ffprobe` in `PATH`; `ffplay` only for audio.

## Architecture
```
per tile: ffmpeg (decode + scale/pad) ──rawvideo pipe──▶ pygame compositor ──▶ window
per tile: ffmpeg (audio)              ──wav pipe─────▶ ffplay -nodisp -vn (sound server mixes)
```

### VideoWindow
- One `PipelineConfig` is built in `main()` and reused; `cfg.tiles` is mutated in place on
  replace/seek. `VideoWindow(cfg, pool, start_pct, end_pct)` owns the window and one ffmpeg
  per tile.
- Runtime state per tile lives in `TilePlayback` (procs, buffer, surface, audio clock).
- Tile stdout pipes are non-blocking and widened with `F_SETPIPE_SZ`; `_pump_frames(due)`
  assembles whole frames and keeps the newest, dropping stale ones.
- `frames_to_show()` is the pure pacing decision (audio clock vs. wall clock); keep it pure
  and tested. `_present_frame()` only moves bytes.
- Replacing/seeking a tile calls `_start_tile(i)`; other tiles are untouched.
- ffplay is SIGSTOPped at spawn and released on that tile's first frame
  (`_video_gate_open`), then the video waits for its clock.

### Models and builders
- `VideoMeta`, `HwAccelConfig`, `PipelineConfig`, `TileState`, `TilePlayback` dataclasses.
- `ffmpeg_head()` + `ffmpeg_input()` are the shared argv prelude; use them, do not
  re-spell `-hide_banner -loglevel … -ss … -i …`.
- `build_tile_video_cmd`, `build_tile_audio_cmd`, `tile_filter_chain`, `audio_tile_for`.

## Invariants & Tips
- Subprocess: never `shell=True`; always argv lists.
- Metadata: `_metadata_cache` is filled by `ffprobe` at startup and **never inside the
  render loop**. Replacements use `cached_is_valid()`, which assumes an unprobed file is
  good and lets the decoder reject it. Failed probes are not cached.
- Decoder exit: `returncode == 0` means end of file → show the frames still in the pipe and
  move the tile to another random file (no ban). Non-zero → ban the file, except when
  hardware decode is on: then switch to software and retry the same file once.
  Banning must not empty the pool: `_pick_replacement` clears the ban set when every
  candidate is banned.
- Selection: prefer unused, then different, then the same file; `random.sample`-style
  shuffled choice, never mutation of the pool. `--seed` must stay deterministic, so probe
  results are consumed in candidate order, not completion order.
- Seeking: `normalize_seek` / `random_seek`; respect `--loop` (both video and audio get
  `-stream_loop -1`).
- Audio: one ffmpeg→ffplay chain per tile; the sound server mixes. `TilePlayback.clock()`
  returns None when muted, trackless, ffplay died, or no status line for
  `AUDIO_CLOCK_STALE` → wall-clock pacing. In `--audio-mode one` the chain moves to the
  next tile with a track if its owner loses audio (`_ensure_one_audio_tile`).
- Pipe sizing: a raw cell frame is far larger than the 64 KB default; read whole frames.
- Teardown: `kill_proc` uses SIGKILL (children are stateless; graceful waits felt slow).
- Display scaling: `_draw` scales to *fit* and centres, reusing `self.scaled`; never scale
  a frame straight to the window size.
- Input: no `pygame.key.set_repeat` — held keys must not spawn decoders.

## Testing Guidelines
- Pure logic (seek, grid, keys, pacing, argv) must have a test in `test_video_wall.py`;
  pre-fill `_metadata_cache` instead of running ffprobe.
- Everything else needs a manual run: a desktop session (X11/Wayland) and a local folder.
- Headless servers error out cleanly; use `SDL_VIDEODRIVER=dummy` only to exercise the
  process/pacing logic, never to judge rendering.

## Commit & Pull Request Guidelines
- Commits: short, imperative mood ("Add …", "Fix …"), scoped changes.
- PRs: concise description, rationale, usage, before/after behaviour.
- Screenshots or a short recording when the UI changes.

## Performance Tuning
- Always rawvideo pipe (no encode overhead).
- `--hwaccel auto` for hardware decode; it falls back to software on failure.
- `--audio-mode one` or `--no-audio` cut the process count.
- Lower `--audio-rate` (44100/32000), smaller cells, or fewer tiles on weak machines.
