# /// script
# requires-python = ">=3.10"
# dependencies = ["opencv-python-headless>=4.8", "pillow>=10", "numpy>=1.24"]
# ///
"""Split scanned album pages into separate, straightened photos.

    python split_photos.py scans/ -o photos/

Everything runs on your computer. The scans themselves are never changed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

__version__ = "0.1.0"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
DETECT_SIZE = 1200  # detection runs on a copy this long; cropping uses the full scan
MIN_FILL = 0.80     # share of its own rectangle a shape must cover to count as a photo
MAX_ASPECT = 5.0    # longer and thinner than this is a ruler or a strip of page, not a photo


# ---------- finding the photos ----------

def page_colors(lab: np.ndarray) -> list[np.ndarray]:
    """Two guesses at the page color: the most common color, and the color along the edges."""
    small = lab[::3, ::3].reshape(-1, 3)
    bins = (small // 8).astype(np.int32)
    keys = bins[:, 0] * 1024 + bins[:, 1] * 32 + bins[:, 2]
    values, counts = np.unique(keys, return_counts=True)
    common = np.median(small[keys == values[counts.argmax()]], axis=0)
    band = max(2, min(lab.shape[:2]) // 60)
    edges = np.concatenate([lab[:band].reshape(-1, 3), lab[-band:].reshape(-1, 3),
                            lab[:, :band].reshape(-1, 3), lab[:, -band:].reshape(-1, 3)])
    edge = np.median(edges, axis=0)
    return [common] if np.linalg.norm(common - edge) < 6 else [common, edge]


def foregrounds(lab: np.ndarray, page: np.ndarray):
    """Pixels that do not look like the page, at a strict and then a sensitive threshold.

    Yields pairs: the plain color difference, and a cleaned-up mask with outlines added and small gaps closed.
    """
    smooth = cv2.GaussianBlur(lab, (3, 3), 0)
    sharp_distance = np.linalg.norm(lab.astype(np.float32) - page, axis=2)
    distance = np.linalg.norm(smooth.astype(np.float32) - page, axis=2)
    otsu, _ = cv2.threshold(np.clip(distance, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresholds = [float(np.clip(otsu * 0.6, 9, 24))]
    # Paper grain and uneven light set the lowest usable threshold: a white border on a white
    # scanner bed is only a few steps away from the page.
    near_page = distance[distance < 24]
    if near_page.size:
        thresholds.append(float(np.clip(3 * np.median(near_page), 5, 24)))
    outlines = (cv2.Canny(smooth[:, :, 0], 30, 90) > 0).astype(np.uint8)
    for threshold in thresholds:
        mask = (distance > threshold).astype(np.uint8) | outlines
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        yield (sharp_distance > threshold).astype(np.uint8), cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def photo_corners(contour: np.ndarray, page_area: float, min_area: float) -> np.ndarray | None:
    """The four corners of a shape, or None when it is not shaped like a photo."""
    rect = cv2.minAreaRect(contour)
    width, height = rect[1]
    area = width * height
    if not min_area * page_area <= area <= 0.95 * page_area:
        return None
    if max(width, height) > MAX_ASPECT * min(width, height) or cv2.contourArea(contour) < MIN_FILL * area:
        return None
    # Four corners of its own keep the perspective of a page shot with a phone; otherwise the rectangle.
    hull = cv2.convexHull(contour)
    quad = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True).reshape(-1, 2)
    if len(quad) != 4 or cv2.contourArea(quad) < 0.97 * cv2.contourArea(hull):
        quad = cv2.boxPoints(rect)
    return fit_sides(contour.reshape(-1, 2).astype(np.float32), order_corners(quad.astype(np.float32)))


def fit_sides(outline: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Lay a straight line along each side of the print; the corners are where the lines cross."""
    reach = 0.03 * float(np.linalg.norm(quad[2] - quad[0]))
    lines = []
    for start, end in zip(quad, np.roll(quad, -1, axis=0)):
        length = float(np.linalg.norm(end - start))
        along = (end - start) / max(length, 1e-6)
        offset = outline - start
        position, away = offset @ along, np.abs(offset @ np.array([-along[1], along[0]]))
        near = outline[(position > 0.08 * length) & (position < 0.92 * length) & (away < reach)]
        if len(near) < 10:
            return quad
        vx, vy, x, y = cv2.fitLine(near, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append(np.cross([x, y, 1.0], [x + vx, y + vy, 1.0]))
    fitted = []
    for corner, before, after in zip(quad, [lines[3], *lines[:3]], lines):
        x, y, w = np.cross(before, after)
        point = np.array([x / w, y / w]) if abs(w) > 1e-6 else corner
        fitted.append(point if np.linalg.norm(point - corner) < reach else corner)
    return np.float32(fitted)


def order_corners(quad: np.ndarray) -> np.ndarray:
    """Top-left, top-right, bottom-right, bottom-left."""
    center = quad.mean(axis=0)
    quad = quad[np.argsort(np.arctan2(quad[:, 1] - center[1], quad[:, 0] - center[0]))]
    return np.roll(quad, -int(quad.sum(axis=1).argmin()), axis=0)


def shapes(mask: np.ndarray, color: np.ndarray, min_area: float, depth: int = 0) -> list[np.ndarray]:
    """Photo-shaped regions. A frame around the page is opened up; photos that touch are pulled apart."""
    contours, tree = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    page_area = float(mask.size)
    found: list[np.ndarray] = []

    def children(index: int) -> list[int]:
        out, child = [], tree[0][index][2]
        while child != -1:
            out.append(child)
            child = tree[0][child][0]
        return out

    def visit(index: int) -> None:
        contour = contours[index]
        if cv2.contourArea(contour) < min_area * page_area * 0.7:
            return
        corners = photo_corners(contour, page_area, min_area)
        if corners is not None:
            # Prints laid edge to edge also form one neat rectangle, so look for gaps before accepting it.
            parts = pull_apart(contour, color, min_area, depth) if depth == 0 else []
            whole = len(parts) < 2 or sum(map(cv2.contourArea, parts)) < 0.85 * cv2.contourArea(contour)
            found.extend([corners] if whole else parts)
            return
        inside = [grandchild for hole in children(index) for grandchild in children(hole)]
        before = len(found)
        for grandchild in inside:
            visit(grandchild)
        if len(found) == before and depth < 3:
            found.extend(pull_apart(contour, color, min_area, depth))

    if tree is not None:
        for index in range(len(contours)):
            if tree[0][index][3] == -1:
                visit(index)
    return found


def pull_apart(contour: np.ndarray, color: np.ndarray, min_area: float, depth: int) -> list[np.ndarray]:
    """Thin a shape until the bridge between touching photos breaks, then grow the pieces back."""
    region = cv2.drawContours(np.zeros_like(color), [contour], -1, 1, cv2.FILLED)
    # Start from the color difference alone, so a gap of a few pixels between two prints is still open.
    solid = np.zeros_like(color)
    cv2.drawContours(solid, cv2.findContours(color & region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, 1, cv2.FILLED)
    kernel = np.ones((8 * depth + 5, 8 * depth + 5), np.uint8)
    count, labels = cv2.connectedComponents(cv2.erode(solid, kernel))
    pieces: list[np.ndarray] = []
    for label in range(1, count):
        piece = cv2.dilate((labels == label).astype(np.uint8), kernel) & solid
        if piece.sum() >= 0.5 * min_area * piece.size:
            pieces.extend(shapes(piece, piece, min_area, depth + 1))
    return pieces


def find_photos(image: np.ndarray, min_area: float = 0.01) -> list[np.ndarray]:
    """Corners of every photo on an RGB page, in reading order, in the page's own pixels."""
    scale = min(1.0, DETECT_SIZE / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    best: list[np.ndarray] = []
    best_area = 0.0
    for page in page_colors(lab):
        for color, mask in foregrounds(lab, page):
            quads = [q for q in shapes(mask, color, min_area) if has_detail(small, q)]
            area = sum(map(cv2.contourArea, quads))
            # Most photos wins. On a tie, clearly larger outlines do, because they include the white
            # borders, unless bare page is inside them (handwriting next to a print that got joined to it).
            larger = area > 1.04 * best_area and all(filled(mask, quad) > 0.97 for quad in quads)
            if len(quads) > len(best) or (len(quads) == len(best) and larger):
                best, best_area = quads, area
    return reading_order([quad / scale for quad in best])


def filled(mask: np.ndarray, quad: np.ndarray) -> float:
    """Share of a quadrilateral that lies on one solid shape."""
    inside = cv2.fillConvexPoly(np.zeros_like(mask), quad.round().astype(np.int32), 1)
    solid = np.zeros_like(mask)
    outer = cv2.findContours(mask & inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(solid, outer, -1, 1, cv2.FILLED)
    return float(solid.sum()) / max(1.0, float(inside.sum()))


def has_detail(image: np.ndarray, quad: np.ndarray) -> bool:
    """False for blank paper: a label, a patch of light, an empty mount."""
    return float(cv2.cvtColor(crop(image, quad, inset=0.15), cv2.COLOR_RGB2GRAY).std()) > 8


def reading_order(quads: list[np.ndarray]) -> list[np.ndarray]:
    """Rows from top to bottom, each from left to right. Photos share a row when they mostly overlap in height."""
    def same_row(a: np.ndarray, b: np.ndarray) -> bool:
        overlap = min(a[:, 1].max(), b[:, 1].max()) - max(a[:, 1].min(), b[:, 1].min())
        return overlap > 0.5 * min(np.ptp(a[:, 1]), np.ptp(b[:, 1]))

    rows: list[list[np.ndarray]] = []
    for quad in sorted(quads, key=lambda q: q[:, 1].mean()):
        if rows and same_row(rows[-1][0], quad):
            rows[-1].append(quad)
        else:
            rows.append([quad])
    return [quad for row in rows for quad in sorted(row, key=lambda q: q[:, 0].mean())]


# ---------- cutting them out ----------

def crop(image: np.ndarray, quad: np.ndarray, inset: float = 0.004) -> np.ndarray:
    """Cut one photo out and straighten it. `inset` shaves off the sliver of page along the edge."""
    top_left, top_right, bottom_right, bottom_left = quad
    width = max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left))
    height = max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right))
    shave = inset * min(width, height)
    out_w, out_h = max(1, round(width - 2 * shave)), max(1, round(height - 2 * shave))
    target = np.float32([[-shave, -shave], [out_w + shave, -shave],
                         [out_w + shave, out_h + shave], [-shave, out_h + shave]])
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), target)
    return cv2.warpPerspective(image, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def trim_border(photo: np.ndarray, limit: float = 0.15) -> np.ndarray:
    """Remove the plain light border of a print. When in doubt (no border, or a pale sky) nothing is cut."""
    gray = cv2.GaussianBlur(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    paper = gray > np.percentile(gray, 98) - 35

    def depth(lines: np.ndarray) -> int | None:
        """Lines of border on the top side: 0 when there is none, None when it runs into a bright sky."""
        most = int(len(lines) * limit)
        edge = lines.shape[1] // 8
        plain = lines[:most, edge:-edge].mean(axis=1) > 0.6
        start = next((i for i in range(most // 4) if plain[i]), None)
        if start is None:
            return 0
        end = next((i for i in range(start, most) if not plain[i]), None)
        return None if end is None else (end + max(1, len(lines) // 200) if end - start >= 3 else 0)

    sides = [depth(paper), depth(paper[::-1]), depth(paper.T), depth(paper.T[::-1])]
    known = [side for side in sides if side]
    # A real border runs along all four sides and is about equally wide; a pale sky is not.
    if 0 in sides or len(known) < 2 or max(known) > 2.5 * min(known) + 4:
        return photo
    top, bottom, left, right = (min(known) if side is None else side for side in sides)
    height, width = gray.shape
    return photo[top:height - bottom, left:width - right]


# ---------- files ----------

def draw_preview(image: np.ndarray, quads: list[np.ndarray]) -> np.ndarray:
    page = image.copy()
    line = max(2, max(page.shape[:2]) // 350)
    for number, quad in enumerate(quads, 1):
        cv2.polylines(page, [quad.round().astype(np.int32)], True, (230, 60, 40), line, cv2.LINE_AA)
        x, y = quad[0].round().astype(int)
        size = line * 0.45
        (text_w, text_h), _ = cv2.getTextSize(str(number), cv2.FONT_HERSHEY_SIMPLEX, size, line)
        cv2.rectangle(page, (x, y), (x + text_w + 6 * line, y + text_h + 6 * line), (230, 60, 40), cv2.FILLED)
        cv2.putText(page, str(number), (x + 3 * line, y + text_h + 3 * line), cv2.FONT_HERSHEY_SIMPLEX, size,
                    (255, 255, 255), line, cv2.LINE_AA)
    return page


def save(pixels: np.ndarray, path: Path, source: Image.Image) -> None:
    options = {"icc_profile": source.info["icc_profile"]} if source.info.get("icc_profile") else {}
    if min(source.info.get("dpi", (0, 0))) > 1:  # some files carry a meaningless 1 x 1
        options["dpi"] = source.info["dpi"]
    if path.suffix == ".jpg":
        options.update(quality=95, subsampling=0)
    Image.fromarray(pixels).save(path, **options)


def to_rgb(source: Image.Image) -> np.ndarray:
    if source.mode.startswith("I"):  # 16-bit gray: Pillow would clip it to white instead of scaling it
        return np.repeat((np.asarray(source).astype(np.float32) / 257).clip(0, 255).round().astype(np.uint8)[..., None], 3, axis=2)
    return np.asarray(source.convert("RGB"))


def split_file(path: Path, out: Path, args: argparse.Namespace, prefix: str) -> dict:
    with Image.open(path) as opened:
        # An RGB profile stays valid for RGB pixels; a gray or CMYK one would not.
        source = ImageOps.exif_transpose(opened)
        if opened.mode not in ("RGB", "RGBA"):
            source.info.pop("icc_profile", None)
        image = to_rgb(source)
    quads = find_photos(image, args.min_area / 100)
    names = [f"{prefix}_{number:02d}.{args.format}" for number in range(1, len(quads) + 1)]
    if not args.dry_run:
        taken = [name for name in names if (out / name).exists()]
        if taken and not args.overwrite:
            raise FileExistsError(f"{taken[0]} is already in {out} (use --overwrite to replace it)")
        out.mkdir(parents=True, exist_ok=True)
        for name, quad in zip(names, quads):
            photo = crop(image, quad)
            if args.trim_border:
                photo = trim_border(photo)
            save(photo, out / name, source)
    if args.preview:
        out.mkdir(parents=True, exist_ok=True)
        Image.fromarray(draw_preview(image, quads)).save(out / f"{prefix}_preview.jpg", quality=88)
    return {"page": str(path), "photos": [{"file": name, "corners": quad.round(1).tolist()}
                                          for name, quad in zip(names, quads)]}


def collect(inputs: list[Path], out: Path) -> list[Path]:
    pages: list[Path] = []
    for item in inputs:
        if item.is_dir():
            pages += sorted(p for p in item.rglob("*") if p.suffix.lower() in EXTENSIONS
                            and not p.name.startswith(".") and out.resolve() not in p.resolve().parents)
        elif item.is_file():
            pages.append(item)
        else:
            raise SystemExit(f"Not found: {item}")
    return list(dict.fromkeys(pages))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="split-photos", description="Split scanned album pages into separate, straightened photos.")
    parser.add_argument("inputs", nargs="+", type=Path, help="scans, or folders of scans")
    parser.add_argument("-o", "--out", type=Path, default=Path("photos"), help="where the photos go (default: photos/)")
    parser.add_argument("--format", choices=["jpg", "png", "tif"], default="jpg", help="output format (default: jpg, quality 95)")
    parser.add_argument("--trim-border", action="store_true", help="also cut off the white border of each print")
    parser.add_argument("--preview", action="store_true", help="save each page with the photos outlined and numbered")
    parser.add_argument("--dry-run", action="store_true", help="only report what would be cut out")
    parser.add_argument("--json", type=Path, metavar="FILE", help="write the corners of every photo to a JSON file")
    parser.add_argument("--min-area", type=float, default=1.0, metavar="PERCENT", help="smallest photo, in percent of the page (default: 1)")
    parser.add_argument("--overwrite", action="store_true", help="replace photos from an earlier run")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    pages = collect(args.inputs, args.out)
    if not pages:
        print("No scans found.", file=sys.stderr)
        return 1
    report, problems, used = [], 0, set()
    for page in pages:
        prefix, copy = page.stem, 2
        while prefix.lower() in used:  # two folders can both hold a page1.jpg
            prefix, copy = f"{page.stem}-{copy}", copy + 1
        used.add(prefix.lower())
        try:
            result = split_file(page, args.out, args, prefix)
        except (OSError, ValueError, cv2.error) as error:
            print(f"{page}: {error}", file=sys.stderr)
            problems += 1
            continue
        report.append(result)
        count = len(result["photos"])
        print(f"{page}: {count} photo{'' if count == 1 else 's'}" + ("" if count else "  <- nothing found, check this page"))
        problems += count == 0
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
