"""Unit tests for the pure parts of video-wall.py.

Run with ``python3 -m pytest``. The module file has a dash in its name, so it
is loaded by path. Nothing here starts a decoder or opens a window: metadata is
pre-filled into the probe cache instead of running ffprobe.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).with_name("video-wall.py")
_spec = importlib.util.spec_from_file_location("video_wall", MODULE_PATH)
assert _spec is not None and _spec.loader is not None
vw = importlib.util.module_from_spec(_spec)
sys.modules["video_wall"] = vw
_spec.loader.exec_module(vw)


def probe(path: Path, duration: float = 10.0, has_audio: bool = True) -> Path:
    """Pretend ffprobe already ran for this path and cache the result."""
    vw._metadata_cache[path] = vw.VideoMeta(duration, has_audio, True, "h264")
    return path


def make_cfg(tiles: list, **overrides) -> vw.PipelineConfig:
    fields = {
        "tiles": tiles,
        "rows": 1,
        "cols": len(tiles),
        "cell_w": 64,
        "cell_h": 36,
        "loop": False,
        "volume": 0.5,
        "hwaccel": vw.HwAccelConfig(),
        "verbose": False,
        "no_audio": False,
        "audio_mode": "mix",
        "audio_tile": 0,
        "audio_rate": 48000,
        "border": 0,
        "fullscreen": False,
    }
    fields.update(overrides)
    return vw.PipelineConfig(**fields)


# ----- Seeking -----


@pytest.mark.parametrize(
    "position, loop, expected",
    [
        (5.0, False, 5.0),
        (-2.0, False, 0.0),
        (50.0, False, 7.0),  # clamped to duration - 3
        (12.0, True, 2.0),  # wrapped around the 10 s file
    ],
)
def test_normalize_seek(tmp_path, position, loop, expected):
    path = probe(tmp_path / "a.mp4")
    assert vw.normalize_seek(path, position, loop) == pytest.approx(expected)


def test_normalize_seek_without_duration_leaves_position_alone(tmp_path):
    path = tmp_path / "a.mp4"
    vw._metadata_cache[path] = vw.VideoMeta(None, False, True, None)
    assert vw.normalize_seek(path, 4.0, False) == pytest.approx(4.0)


# ----- Grid -----


@pytest.mark.parametrize(
    "text, expected",
    [("3x3", (3, 3)), ("3X2", (3, 2)), (" 2x4 ", (2, 4)), (None, None)],
)
def test_parse_grid(text, expected):
    assert vw.parse_grid(text) == expected


@pytest.mark.parametrize("text", ["3*3", "0x2", "5x4", "3", "axb"])
def test_parse_grid_rejects_bad_input(text):
    with pytest.raises(SystemExit):
        vw.parse_grid(text)


@pytest.mark.parametrize(
    "count, expected", [(1, (1, 1)), (4, (2, 2)), (5, (2, 3)), (9, (3, 3))]
)
def test_compute_grid(count, expected):
    assert vw.compute_grid(count, None) == expected


# ----- Keyboard -----


def test_tile_index_for_key():
    keys = vw.pygame
    assert vw.tile_index_for_key(keys.K_1) == 0
    assert vw.tile_index_for_key(keys.K_9) == 8
    assert vw.tile_index_for_key(keys.K_0) == 9
    assert vw.tile_index_for_key(keys.K_a) == 10
    assert vw.tile_index_for_key(keys.K_f) == 15
    assert vw.tile_index_for_key(keys.K_g) is None
    assert vw.tile_index_for_key(keys.K_SPACE) is None


# ----- Frame pacing -----


@pytest.mark.parametrize(
    "clock, consumed, due, expected",
    [
        (None, 0, 3, 3),  # no audio: follow the wall clock
        (None, 0, 0, 0),  # no audio and nothing due
        (0.0, 0, 0, 1),  # first frame as soon as the audio clock is live
        (2.0, 0, 0, 61),  # 60 frames behind the clock: read them all
        (2.0, 60, 0, 1),  # in sync: one frame
        (1.0, 90, 5, 0),  # clock behind the picture: wait for the audio
    ],
)
def test_frames_to_show(clock, consumed, due, expected):
    assert vw.frames_to_show(clock, consumed, due) == expected


# ----- ffmpeg command builders -----


def test_loop_flag_loops_video_and_audio(tmp_path):
    path = probe(tmp_path / "a.mp4")
    cfg = make_cfg([vw.TileState(path, 1.0)], loop=True)
    assert "-stream_loop" in vw.build_tile_video_cmd(cfg, 0)
    assert "-stream_loop" in vw.build_tile_audio_cmd(cfg, 0)


def test_no_loop_means_no_stream_loop(tmp_path):
    path = probe(tmp_path / "a.mp4")
    cfg = make_cfg([vw.TileState(path, 1.0)])
    assert "-stream_loop" not in vw.build_tile_video_cmd(cfg, 0)
    assert "-stream_loop" not in vw.build_tile_audio_cmd(cfg, 0)


def test_audio_mode_one_follows_the_tile_that_has_sound(tmp_path):
    silent = tmp_path / "silent.mp4"
    vw._metadata_cache[silent] = vw.VideoMeta(10.0, False, True, "h264")
    loud = probe(tmp_path / "loud.mp4")
    cfg = make_cfg(
        [vw.TileState(silent, 0.0), vw.TileState(loud, 0.0)],
        audio_mode="one",
        audio_tile=0,
    )
    assert vw.audio_tile_for(cfg) == 1
    assert vw.build_tile_audio_cmd(cfg, 0) is None
    assert vw.build_tile_audio_cmd(cfg, 1) is not None


def test_muted_never_builds_an_audio_command(tmp_path):
    path = probe(tmp_path / "a.mp4")
    assert vw.build_tile_audio_cmd(make_cfg([vw.TileState(path, 0.0)], no_audio=True), 0) is None


# ----- Metadata cache -----

def test_failed_probe_is_not_cached(tmp_path, monkeypatch):
    path = tmp_path / "blip.mp4"
    vw._metadata_cache.pop(path, None)
    monkeypatch.setattr(vw, "run_cmd", lambda argv: "")
    assert vw.get_metadata(path).has_video is False
    assert path not in vw._metadata_cache  # retried next time


def test_unknown_file_is_tried_not_probed(tmp_path):
    assert vw.cached_is_valid(tmp_path / "never-probed.mp4") is True


def test_cached_probe_decides_for_known_files(tmp_path):
    audio_only = tmp_path / "audio-only.mp4"
    vw._metadata_cache[audio_only] = vw.VideoMeta(10.0, True, False, None)
    assert vw.cached_is_valid(audio_only) is False


# ----- Decoder exit handling (no display needed) -----


class FakeProc:
    def __init__(self, returncode: int):
        self.returncode = returncode

    def poll(self):
        return self.returncode


class StubWindow:
    """Just enough of VideoWindow for _recycle_dead_tiles."""

    frame_size = 10

    def __init__(self, cfg, tile):
        self.cfg = cfg
        self.playback = [tile]
        self.replaced: list[tuple[int, Path | None]] = []
        self.started: list[int] = []

    def _replace_tile(self, index, ban=None):
        self.replaced.append((index, ban))

    def _start_tile(self, index):
        self.started.append(index)

    def _read_frames(self, tile, want):
        pass


def recycle(cfg, returncode, buffered_frames=0):
    tile = vw.TilePlayback(video=FakeProc(returncode))
    tile.buffer = bytearray(buffered_frames * StubWindow.frame_size)
    stub = StubWindow(cfg, tile)
    vw.VideoWindow._recycle_dead_tiles(stub)
    return stub


def test_clean_exit_moves_on_without_banning(tmp_path):
    path = probe(tmp_path / "a.mp4")
    stub = recycle(make_cfg([vw.TileState(path, 0.0)]), returncode=0)
    assert stub.replaced == [(0, None)]
    assert stub.started == []


def test_crash_bans_the_file(tmp_path):
    path = probe(tmp_path / "a.mp4")
    stub = recycle(make_cfg([vw.TileState(path, 0.0)]), returncode=1)
    assert stub.replaced == [(0, path)]


def test_crash_with_hwaccel_falls_back_to_software(tmp_path):
    path = probe(tmp_path / "a.mp4")
    cfg = make_cfg([vw.TileState(path, 0.0)], hwaccel=vw.HwAccelConfig(mode="cuda"))
    stub = recycle(cfg, returncode=1)
    assert cfg.hwaccel.mode is None  # software for the rest of the run
    assert stub.started == [0]  # same file, retried
    assert stub.replaced == []  # and not banned


def test_buffered_frames_are_shown_before_moving_on(tmp_path):
    path = probe(tmp_path / "a.mp4")
    stub = recycle(make_cfg([vw.TileState(path, 0.0)]), returncode=0, buffered_frames=3)
    assert stub.replaced == []
    assert stub.started == []
