# Split scanned photos

**Turn one scanned album page into separate, straightened photos.** Point it at a folder of scans; it finds every print on each page, cuts it out, corrects the tilt and saves it as its own file. It runs on your computer, and nothing is uploaded.

![An album page with six outlined photos on the left, the six separate photos on the right](docs/split.jpg)

## Quick start

```bash
pip install git+https://github.com/colorize-photos/split-scanned-photos
split-photos scans/ -o photos/
```

With [uv](https://docs.astral.sh/uv/) there is nothing to install. Download `split_photos.py` and run `uv run split_photos.py scans/ -o photos/`.

## What it does

- **Splits whole pages.** Works on black, brown, gray and white pages, and on a white scanner bed.
- **Straightens each photo.** Tilt and the slant of a page shot with a phone are corrected from the edges of the print.
- **Separates prints that nearly touch.** A gap of a few pixels is enough.
- **Skips captions, rulers and empty pages.**
- **Keeps your scans safe.** The originals are only read, and existing files are not replaced unless you pass `--overwrite`. The resolution (DPI) and an RGB color profile are carried over.

## Options

| Option | What it does |
| --- | --- |
| `-o`, `--out` | Folder for the photos (default `photos/`) |
| `--preview` | Also save each page with the photos outlined and numbered, to check the result quickly |
| `--trim-border` | Also cut off the white border of each print; prints without a clear border are left alone |
| `--format jpg\|png\|tif` | Output format (default JPG at quality 95) |
| `--dry-run` | Only report how many photos would be cut out |
| `--json FILE` | Write the four corners of every photo to a JSON file |
| `--min-area` | Smallest photo to accept, in percent of the page (default 1) |

It reads JPG, PNG, TIFF, WebP and BMP. Pages where nothing was found are listed, and the exit code is then 1.

You can also use it from Python:

```python
import numpy as np
from PIL import Image
from split_photos import crop, find_photos

page = np.asarray(Image.open("page.jpg").convert("RGB"))
photos = [crop(page, corners) for corners in find_photos(page)]
```

## How well it works

On the six real album pages in [`examples/`](examples/SOURCES.md) it finds all 28 photos, with no false hits. These pages were also used while building it, so expect some misses on your own.

To measure the edges, we placed 30 photos per case on made-up pages where the right corners are known. A photo counts when its outline overlaps the true one by more than 90%.

| Page | Correct |
| --- | --- |
| Black page, prints with or without white borders | 60 of 60 |
| Brown or gray page, crooked prints | 60 of 60 |
| Prints 6 pixels apart | 30 of 30 |
| White scanner bed, prints with white borders | 30 of 30 |
| White scanner bed, prints without borders | 26 of 30 |
| Phone photo of a black page | 30 of 30 |
| Phone photo of a cream page, prints without borders | 23 of 30 |

A 6704 × 5026 pixel scan takes under a second on a recent Mac.

### Where it fails

- **A pale sky on a pale page.** When the edge of a photo has the same color as the page, that part can be cut off. Put a sheet of dark paper behind the prints when you scan.
- **Overlapping prints** come out as one photo.
- **Sideways photos stay sideways.** It corrects tilt, but does not know which way is up.
- **16-bit scans are saved as 8-bit.**

Run with `--preview` first and look through the pages before you rely on the result.

## From album page to finished photo

1. **Scan** at 600 DPI, several prints at a time.
2. **Split** the pages with this script.
3. **Colorize or restore** the ones you care about. We make [Colorize Photos](https://colorize.photos), which adds color to black and white pictures online. Previews are free and have a watermark; clean files are paid. The colors are an AI's guess, not a record of the real ones.

![Mulberry Street in New York about 1900, before and after colorizing](docs/colorized.jpg)

*Mulberry Street, New York, about 1900. Library of Congress. Right: colorized with DDColor, the model behind Colorize Photos.*

Don't want to use the command line? The website can also split an album page in your browser.

## Contributing

A page that goes wrong is the most useful thing you can send. Open an issue with the scan, or with the `--preview` image if the photos are private. Run the tests with `pip install -e ".[test]" && pytest`.

## License

[MIT](LICENSE). The sample pages are in the public domain; see [their sources](examples/SOURCES.md).
