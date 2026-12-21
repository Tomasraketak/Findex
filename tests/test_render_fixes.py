"""Opravy a rozšíření střihu: přesné délky, řez + přechod, obličej v ořezu, dlouhé titulky, dělení a kopie."""

import json
import subprocess
import threading
import time

import pytest
from PIL import Image

from findex import video_render as vr
from findex.config import FindexConfig
from findex.db import FindexDB
from findex.env_check import find_ffmpeg_executable

FFMPEG = find_ffmpeg_executable()
needs_ffmpeg = pytest.mark.skipif(not FFMPEG, reason="chybí ffmpeg")


def _item(name, a, b, media_type="video", media_id=1, **effects):
    eff = vr.normalize_clip_effects(effects)
    return {
        "media_id": media_id, "rel_path": name, "filename": name, "source_id": 1, "media_type": media_type, "in_sec": a, "out_sec": b,
        "length_sec": vr.effective_clip_length(a, b, eff), "effects": eff, "width": 320, "height": 180, "duration_sec": 4,
    }


def _frames(path):
    res = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"], capture_output=True, text=True)
    return int(res.stderr.rsplit("frame=", 1)[1].split()[0])


@pytest.fixture
def archive(tmp_path):
    arch = tmp_path / "a"
    arch.mkdir()
    subprocess.run([
        FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=29.97:d=4", "-f", "lavfi", "-i", "sine=d=4",
        "-shortest", "-pix_fmt", "yuv420p", str(arch / "v.mp4"),
    ], check=True)
    return arch, FindexConfig(archive_root=str(arch), data_dir=str(tmp_path / "data"))


def _render(cfg, items, out, **settings):
    project = {"id": 1, "name": "x", "items": items, "settings": {"aspect_ratio": "16:9", **settings}, "overlays": [], "voiceovers": []}
    return vr.render_project_video(cfg, None, project, out, quality="preview", height=144, subtitles=False)


def test_frame_plan_does_not_accumulate_rounding():
    items = [{"length_sec": 0.777, "effects": {}} for _ in range(100)]
    assert sum(n for n, _ in vr.frame_plan(items, 30)) == round(77.7 * 30)
    items[3]["effects"] = {"transition": "fade", "transition_sec": 0.3}
    plan = vr.frame_plan(items, 30)
    assert plan[3][1] == 9
    assert sum(n - ov for n, ov in plan) == round((77.7 - 0.3) * 30)


@needs_ffmpeg
def test_cut_followed_by_transition_has_exact_length(archive, tmp_path):
    _, cfg = archive
    items = [
        _item("v.mp4", 0, 0.71), _item("v.mp4", 1, 1.73), _item("v.mp4", 1, 2, transition="radial"),
        _item("v.mp4", 0, 1, transition="fade", reverse=True, rotate=90, flip_h=True, vignette=True, sharpen=0.5, denoise=True),
        _item("v.mp4", 3.5, 4.5, audio_fade_in=0.2, audio_fade_out=0.2),
    ]
    out = tmp_path / "o.mp4"
    res = _render(cfg, items, out, fade_out_sec=0.3, normalize_audio=True)
    _, total = vr.clip_timeline_positions(items)
    assert not res["skipped"]
    assert _frames(out) == round(total * 30) == round(res["duration_sec"] * 30)


@needs_ffmpeg
def test_missing_clip_keeps_timeline_and_photo_follows_exif(archive, tmp_path):
    arch, cfg = archive
    im = Image.new("RGB", (300, 200), (200, 30, 30))
    im.paste((0, 0, 255), (0, 0, 300, 100))
    ex = im.getexif()
    ex[0x112] = 6  # po otočení je modrá vpravo
    im.save(arch / "p.jpg", exif=ex, quality=95)
    out = tmp_path / "o.mp4"
    res = _render(cfg, [_item("neni.mp4", 0, 1), _item("p.jpg", 0, 1, "photo")], out)
    assert res["clips"] == 1 and "neni.mp4" in res["skipped"][0]
    assert _frames(out) == 60
    subprocess.run([FFMPEG, "-v", "error", "-y", "-ss", "1.5", "-i", str(out), "-frames:v", "1", str(tmp_path / "f.png")], check=True)
    frame = Image.open(tmp_path / "f.png").convert("RGB")
    left, right = frame.getpixel((20, 72)), frame.getpixel((frame.width - 20, 72))
    assert left[0] > 150 > left[2] and right[2] > 150 > right[0]


@needs_ffmpeg
def test_stop_kills_ffmpeg_and_keeps_previous_video(archive, tmp_path):
    _, cfg = archive
    out = tmp_path / "o.mp4"
    out.write_bytes(b"predchozi")
    stop = threading.Event()
    stop.set()
    with pytest.raises(InterruptedError):
        vr.render_project_video(cfg, None, {"id": 1, "name": "x", "items": [_item("v.mp4", 0, 2)]}, out, stop_event=stop, subtitles=False)
    assert out.read_bytes() == b"predchozi"
    threading.Timer(0.3, stop.set).start()
    stop.clear()
    t = time.monotonic()
    with pytest.raises(InterruptedError):
        vr._run([FFMPEG, "-v", "error", "-re", "-f", "lavfi", "-i", "testsrc2=d=30", "-f", "null", "-"], stop=stop)
    assert time.monotonic() - t < 5


def test_face_lands_in_the_middle_of_the_crop():
    # Video 1920×1080 do 1080×1920: po zvětšení je široké 3413 px a vidět je z něj 1080
    x, y = vr.face_crop_position((0.7, 0.3), (1920, 1080), 1080, 1920)
    width = 1920 * 1920 / 1080
    assert abs(x * (width - 1080) + 540 - 0.7 * width) < 3
    assert vr.face_crop_position((0.02, 0.3), (1920, 1080), 1080, 1920)[0] == 0.0
    assert vr.face_crop_position((0.7, 0.3), (1920, 1080), 1080, 1920, flip_h=True)[0] == pytest.approx(1 - x, abs=0.002)
    assert vr.face_crop_position((0.5, 0.2), (1080, 1920), 1920, 1080)[1] < 0.3  # portrét na šířku neuřízne hlavu


def test_long_subtitle_is_split_not_truncated():
    text = " ".join(f"slovo{i}" for i in range(30))
    cues = vr.split_long_cues([{"start": 1.0, "end": 11.0, "text": text}], 24)
    assert " ".join(c["text"] for c in cues) == text
    assert cues[0]["start"] == 1.0 and cues[-1]["end"] == pytest.approx(11.0)
    assert all(len(c["lines"]) <= 2 for c in cues)
    for style in ("reels_bold", "karaoke"):
        ass = vr.build_ass_content(1080, 1920, vr.normalize_project_settings({"subtitle_style": style}), [], [{"start": 1, "end": 11, "text": text}])
        assert "slovo29" in ass.lower() and "WrapStyle: 0" in ass


def test_split_and_duplicate(tmp_path):
    db = FindexDB(tmp_path / "f.db")
    mid = db.upsert_media({
        "source_id": 1, "rel_path": "v.mp4", "folder": "", "filename": "v.mp4", "media_type": "video", "file_size": 1, "mtime": 1.0,
        "duration_sec": 20.0, "status": "ok",
    })
    pid = db.create_clip_project("Test")
    first, last = db.add_clip_items(pid, [
        {"media_id": mid, "in_sec": 2, "out_sec": 8, "effects": {"speed": 2.0, "transition": "fade", "audio_fade_out": 0.5}},
        {"media_id": mid, "in_sec": 10, "out_sec": 12},
    ])
    a, b = db.split_clip_item(first, 1.0)
    items = db.get_clip_project(pid)["items"]
    assert [i["id"] for i in items] == [a, b, last]
    assert [(i["in_sec"], i["out_sec"]) for i in items[:2]] == [(2.0, 4.0), (4.0, 8.0)]
    assert items[0]["effects"]["transition"] == "fade" and items[1]["effects"]["transition"] == "none"
    assert items[0]["effects"]["audio_fade_out"] == 0 and items[1]["effects"]["audio_fade_out"] == 0.5
    with pytest.raises(ValueError):
        db.split_clip_item(a, 0.05)
    dup = db.duplicate_clip_item(a)
    assert [i["id"] for i in db.get_clip_project(pid)["items"]] == [a, dup, b, last]
    copy = db.duplicate_clip_project(pid)
    assert len(db.get_clip_project(copy)["items"]) == 4 and db.get_clip_project(copy)["name"] == "Test (kopie)"
    assert db.undo_clip_project(pid) == "Zdvojení záběru"
    assert db.undo_clip_project(pid) == "Rozdělení záběru"
    restored = db.get_clip_project(pid)["items"]
    assert [i["id"] for i in restored] == [a, last] and restored[0]["out_sec"] == 8.0
    json.dumps(restored)
