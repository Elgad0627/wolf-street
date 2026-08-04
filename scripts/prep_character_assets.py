"""
One-time asset prep: crop the wide source illustrations down to a tight
head/shoulders square, key the white canvas out to transparency, and
resize for the compact avatar treatment used in the desk UI.

Run manually when public/assets/*.png changes:
    python scripts/prep_character_assets.py
"""
from pathlib import Path
from PIL import Image

SRC = Path(__file__).resolve().parent.parent / "public" / "assets"
DEST = Path(__file__).resolve().parent.parent / "web" / "static" / "assets"
NAMES = ["fox", "eagle", "bear", "cheetah", "owl", "wolf"]
OUT_SIZE = 240
WHITE_THRESHOLD = 244
HEAD_SLICE_FRACTION = 0.36
TOP_PADDING_FRAC = 0.10
BOTTOM_PADDING_FRAC = 0.06


def bbox_of_content(im: Image.Image, y0: int = 0, y1: int | None = None):
    w, h = im.size
    px = im.load()
    y1 = h if y1 is None else y1
    minx, miny, maxx, maxy = w, h, 0, 0
    for y in range(y0, y1, 3):
        for x in range(0, w, 3):
            r, g, b, a = px[x, y]
            if a > 10 and not (r > WHITE_THRESHOLD and g > WHITE_THRESHOLD and b > WHITE_THRESHOLD):
                minx, maxx = min(minx, x), max(maxx, x)
                miny, maxy = min(miny, y), max(maxy, y)
    return minx, miny, maxx, maxy


def key_out_white(im: Image.Image) -> Image.Image:
    im = im.convert("RGBA")
    data = im.getdata()
    out = []
    for r, g, b, a in data:
        if r > WHITE_THRESHOLD and g > WHITE_THRESHOLD and b > WHITE_THRESHOLD:
            out.append((r, g, b, 0))
        else:
            # soften edge pixels near-white to avoid a hard halo
            whiteness = min(r, g, b)
            if whiteness > 225:
                fade = max(0, 255 - whiteness) / (255 - 225)
                out.append((r, g, b, int(a * fade)))
            else:
                out.append((r, g, b, a))
    im.putdata(out)
    return im


def process(name: str):
    im = Image.open(SRC / f"{name}.png").convert("RGBA")
    full_minx, full_miny, full_maxx, full_maxy = bbox_of_content(im)
    slice_y1 = full_miny + int((full_maxy - full_miny) * HEAD_SLICE_FRACTION)
    hminx, hminy, hmaxx, hmaxy = bbox_of_content(im, full_miny, slice_y1)

    center_x = (hminx + hmaxx) / 2
    head_h = hmaxy - hminy
    top = int(hminy - head_h * TOP_PADDING_FRAC)
    bottom = int(hmaxy + head_h * BOTTOM_PADDING_FRAC)
    side = bottom - top
    left = int(center_x - side / 2)
    right = left + side

    w, h = im.size
    left, right = max(0, left), min(w, right)
    top, bottom = max(0, top), min(h, bottom)

    cropped = im.crop((left, top, right, bottom))
    keyed = key_out_white(cropped)
    resized = keyed.resize((OUT_SIZE, OUT_SIZE), Image.LANCZOS)

    DEST.mkdir(parents=True, exist_ok=True)
    out_path = DEST / f"{name}.png"
    resized.save(out_path)
    print(f"{name}: crop=({left},{top},{right},{bottom}) -> {out_path}")


if __name__ == "__main__":
    for n in NAMES:
        process(n)
