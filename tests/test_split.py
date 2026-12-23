import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import split_photos as sp  # noqa: E402

EXAMPLES = ROOT / "examples"
COUNTS = {"album1": 6, "album2": 5, "album3": 3, "album4": 4, "album5": 5, "album6": 5}


def load(name):
    return np.asarray(Image.open(EXAMPLES / f"{name}.jpg").convert("RGB"))


def overlap(a, b, shape):
    one = cv2.fillConvexPoly(np.zeros(shape[:2], np.uint8), a.round().astype(np.int32), 1)
    two = cv2.fillConvexPoly(np.zeros(shape[:2], np.uint8), b.round().astype(np.int32), 1)
    return (one & two).sum() / (one | two).sum()


def made_page(color, border, tilt, gap):
    """A 2 x 3 page of real photos at known places."""
    rng = np.random.default_rng(1)
    source = load("album1")
    prints = [sp.trim_border(sp.crop(source, quad)) for quad in sp.find_photos(source)]
    height, width, cell_w, cell_h = 1200, 1600, 480, 520
    page, corners = np.full((height, width, 3), color, np.float32), []
    for index, photo in enumerate(prints):
        scale = 0.86 if tilt else 1
        w, h = int((cell_w - gap) * scale), int((cell_h - gap) * scale)
        photo = cv2.resize(photo, (w - 2 * border, h - 2 * border), interpolation=cv2.INTER_AREA)
        photo = cv2.copyMakeBorder(photo, *[border] * 4, cv2.BORDER_CONSTANT, value=(243, 240, 232))
        angle = np.deg2rad(tilt if index % 2 else -tilt)
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        center = [80 + cell_w * (index % 3 + 0.5), 80 + cell_h * (index // 3 + 0.5)]
        quad = np.float32(np.float32([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2 @ turn.T + center)
        matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), quad)
        cover = cv2.warpPerspective(np.ones((h, w), np.float32), matrix, (width, height))[..., None]
        page = page * (1 - cover) + cv2.warpPerspective(photo.astype(np.float32), matrix, (width, height)) * cover
        corners.append(quad)
    return np.clip(page + rng.normal(0, 3, page.shape), 0, 255).astype(np.uint8), corners


@pytest.mark.parametrize("name,count", COUNTS.items())
def test_real_album_pages(name, count):
    assert len(sp.find_photos(load(name))) == count


def test_reading_order():
    centers = [quad.mean(axis=0) for quad in sp.find_photos(load("album1"))]
    assert [c[1] < 600 for c in centers] == [True] * 3 + [False] * 3
    assert centers[0][0] < centers[1][0] < centers[2][0] and centers[3][0] < centers[4][0] < centers[5][0]


@pytest.mark.parametrize("color,border,tilt,gap", [
    ((40, 38, 36), 18, 0, 50),     # black page, white borders
    ((120, 96, 70), 14, 7, 30),    # brown page, crooked prints
    ((128, 128, 124), 0, 4, 40),   # gray page, no borders
    ((250, 250, 250), 16, 4, 50),  # white borders on a white scanner bed
    ((40, 38, 36), 14, 0, 6),      # 6 pixels between the prints
])
def test_corners_are_found(color, border, tilt, gap):
    page, corners = made_page(color, border, tilt, gap)
    found = sp.find_photos(page)
    assert len(found) == len(corners)
    for truth, quad in zip(corners, found):
        assert overlap(truth, quad, page.shape) > 0.9


def test_blank_page_has_no_photos():
    noise = np.random.default_rng(0).normal(0, 3, (900, 1200, 3))
    for color in (250, 40, 128):
        assert sp.find_photos(np.clip(color + noise, 0, 255).astype(np.uint8)) == []


def test_trim_border_cuts_borders_and_leaves_others_alone():
    page = load("album1")
    bordered = sp.crop(page, sp.find_photos(page)[1])
    trimmed = sp.trim_border(bordered)
    assert trimmed.shape[0] < 0.95 * bordered.shape[0] and trimmed.shape[1] < 0.95 * bordered.shape[1]
    assert np.median(trimmed[:5]) < 120  # dark leaves now, not white paper
    page = load("album6")
    for quad in sp.find_photos(page):
        photo = sp.crop(page, quad)
        assert sp.trim_border(photo).shape == photo.shape


def test_command_line(tmp_path, capsys):
    scans, out = tmp_path / "scans", tmp_path / "photos"
    (scans / "more").mkdir(parents=True)
    page = Image.open(EXAMPLES / "album4.jpg").convert("RGB")
    page.save(scans / "a.jpg", dpi=(600, 600), quality=95)
    page.save(scans / "more" / "a.jpg", quality=95)  # same name in another folder
    gray = np.asarray(page.convert("L")).astype(np.uint16) * 257
    Image.fromarray(gray).save(scans / "deep.tif")  # 16-bit gray
    before = (scans / "a.jpg").read_bytes()
    assert sp.main([str(scans), "-o", str(out), "--json", str(tmp_path / "report.json")]) == 0
    assert len(list(out.glob("*.jpg"))) == 12
    assert Image.open(out / "a_01.jpg").info["dpi"] == (600, 600)
    assert 60 < np.asarray(Image.open(out / "deep_01.jpg")).mean() < 200
    assert [len(entry["photos"]) for entry in json.loads((tmp_path / "report.json").read_text())] == [4, 4, 4]
    assert (scans / "a.jpg").read_bytes() == before
    # A second run does not replace anything unless told to.
    assert sp.main([str(scans / "a.jpg"), "-o", str(out)]) == 1
    assert "--overwrite" in capsys.readouterr().err
    assert sp.main([str(scans / "a.jpg"), "-o", str(out), "--overwrite"]) == 0
