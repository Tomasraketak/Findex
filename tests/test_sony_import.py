"""Import z karty Sony A6300: fotky (JPG + RAW) z DCIM i videa z PRIVATE a MP_ROOT, miniatury ne, karta beze změny."""

from __future__ import annotations

import pytest

from findex import phone_import as pm
from tests.test_phone_import import _snapshot, _wait, _write, env  # noqa: F401

FILES = {
    "DCIM/100MSDCF/DSC00001.JPG": b"jpg" * 900,
    "DCIM/100MSDCF/DSC00001.ARW": b"arw" * 9000,
    "DCIM/10160812/DSC00002.JPG": b"jp2" * 901,
    "PRIVATE/M4ROOT/CLIP/C0001.MP4": b"xavc" * 9000,
    "PRIVATE/AVCHD/BDMV/STREAM/00000.MTS": b"avchd" * 7000,
    "MP_ROOT/100ANV01/MAH00001.MP4": b"mp4" * 5000,
}
JUNK = ["PRIVATE/M4ROOT/THMBNL/C0001T01.JPG", "PRIVATE/M4ROOT/CLIP/C0001M01.XML", "PRIVATE/M4ROOT/MEDIAPRO.XML",
        "PRIVATE/AVCHD/BDMV/INDEX.BDM", "MP_ROOT/100ANV01/MAH00001.THM", "MP_ROOT/100ANV01/MAH00001.JPG", "PRIVATE/SONY/SONYCARD.IND"]


@pytest.fixture()
def card(tmp_path):
    root = tmp_path / "karta"
    for rel, data in FILES.items():
        _write(root / rel, data)
    for rel in JUNK:
        _write(root / rel, b"junk")
    return root


@pytest.mark.parametrize("picked", ["", "DCIM", "PRIVATE/M4ROOT/CLIP"])
def test_whole_card_is_offered_whatever_folder_was_picked(env, card, picked):  # noqa: F811
    env["job"].scan({"kind": "fs", "path": str(card / picked)})
    st = _wait(env["job"])
    assert st["camera"] is True and st["device"] == "Fotoaparát Sony"
    assert st["summary"]["photos"] == 3 and st["summary"]["raw"] == 1 and st["summary"]["videos"] == 3
    notes = {g["folder"]: g["note"] for g in st["folders"]}
    assert "XAVC S" in notes["PRIVATE/M4ROOT/CLIP"] and "AVCHD" in notes["PRIVATE/AVCHD/BDMV/STREAM"]
    assert st["loc_offer"] is None


def test_import_copies_everything_once_and_keeps_card(env, card):  # noqa: F811
    job, dest, before = env["job"], env["dest"], _snapshot(card)
    for expected in (len(FILES), 0):
        job.scan({"kind": "fs", "path": str(card)})
        _wait(job)
        job.start(str(dest), scan_root=str(env["disk"]))
        st = _wait(job)
        assert st["stage"] == "done" and st["copied"] == expected and st["errors"] == 0, st
    assert _snapshot(card) == before
    got = {p.name: p.read_bytes() for p in dest.rglob("*") if p.is_file()}
    assert got == {rel.rsplit("/", 1)[-1]: data for rel, data in FILES.items()}
    assert (dest / "2024/2024-08/C0001.MP4").is_file()

    # Po naformátování karty foťák čísluje znovu od C0001: jiné video se stejným jménem nic nepřepíše
    _write(card / "PRIVATE/M4ROOT/CLIP/C0001.MP4", b"nove" * 9000, 1723457410.0 + 86400)
    job.scan({"kind": "fs", "path": str(card)})
    _wait(job)
    job.start(str(dest), scan_root=str(env["disk"]))
    assert _wait(job)["copied"] == 1
    assert (dest / "2024/2024-08/C0001.MP4").read_bytes() == FILES["PRIVATE/M4ROOT/CLIP/C0001.MP4"]
    assert (dest / "2024/2024-08/C0001_1.MP4").read_bytes() == b"nove" * 9000


def test_proxies_are_not_preselected_and_wrong_folder_is_refused(env, card):  # noqa: F811
    _write(card / "PRIVATE/M4ROOT/SUB/C0001S03.MP4", b"proxy" * 100)
    env["job"].scan({"kind": "fs", "path": str(card)})
    pre = {g["folder"]: g["preselect"] for g in _wait(env["job"])["folders"]}
    assert pre.pop("PRIVATE/M4ROOT/SUB") is False and all(pre.values())
    with pytest.raises(pm.PhoneImportError, match="Sony"):
        env["job"].scan({"kind": "fs", "path": str(env["disk"]), "camera_expected": True})


def test_phone_import_ignores_raw_and_card_pulled_out_stops(env, card, monkeypatch):  # noqa: F811
    _write(env["phone"] / "DCIM/Camera/IMG_1.dng", b"dng")
    env["job"].scan({"kind": "fs", "path": str(env["phone"])})
    st = _wait(env["job"])
    assert st["camera"] is False and st["summary"]["files"] == 5

    env["job"].scan({"kind": "fs", "path": str(card)})
    _wait(env["job"])
    card.rename(card.with_name("vytazena"))
    env["job"].start(str(env["dest"]), scan_root=str(env["disk"]))
    st = _wait(env["job"])
    assert st["stage"] == "error" and "odpojily" in st["error"]
