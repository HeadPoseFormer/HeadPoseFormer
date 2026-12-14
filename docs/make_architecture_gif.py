#!/usr/bin/env python
"""make_architecture_gif.py — animated walk-through of the HeadPoseFormer architecture figure for the README.

    python docs/make_architecture_gif.py            # writes docs/images/architecture.gif

Steps through the architecture drawing (docs/images/architecture.png, rendered from
results/figures/fig_architecture.pdf), highlighting one stage at a time with a caption.
Needs Pillow only.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "images" / "architecture.png"
TARGET = HERE / "images" / "architecture.gif"
WIDTH = 900                       # output width in pixels
ACCENT = (214, 69, 65)            # highlight colour (the red used for HeadPoseFormer in the paper's plots)

# (outline box, regions to reveal, caption), in source-image pixels; regions follow the drawing's layout
STAGES = [
    ((95, 52, 386, 356), [(60, 0, 425, 50), (95, 50, 386, 356)], "1 · Input: the newest 100 of the 400 head orientations (1 s at 100 Hz)"),
    ((392, 52, 1082, 382), [(430, 0, 1082, 50), (392, 50, 1082, 382)], "2 · Heading-invariant features: angular velocity, tilt, speed, acceleration (99 × 10)"),
    ((60, 518, 472, 818), None, "3 · Motion tokens: 19 patch tokens of 50 ms + 1 readout token"),
    ((486, 482, 594, 806), None, "4 · Encoder: 3 pre-norm transformer blocks, 4 heads, width 64"),
    ((600, 478, 892, 672), None, "5 · Forecast head: the readout predicts corrections c_h for 20 horizons"),
    ((600, 700, 892, 822), None, "6 · Velocity prior: learned gains on the latest angular velocity"),
    ((950, 590, 1210, 766), None, "7 · Output: 20 future orientations (200 ms) from one stateless ONNX call"),
]
FINALE = "HeadPoseFormer · 122k parameters · 2.2 M MACs · 0.25 ms per forecast on one CPU thread"


def font(size, bold=False):
    names = ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "Arial Bold.ttf" if bold else "Arial.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def frame(base, faded, box, regions, caption, strength=1.0):
    """The drawing with everything outside `regions` faded, a glow around `box` and a caption bar."""
    img = faded.copy()
    if box is not None:
        for region in regions or [box]:
            crop = base.crop(region)
            if strength < 1.0:
                crop = Image.blend(faded.crop(region), crop, strength)
            img.paste(crop, region[:2])
        glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(glow)
        pad = 10
        draw.rounded_rectangle((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), radius=18,
                               outline=ACCENT + (int(220 * strength),), width=7)
        glow = glow.filter(ImageFilter.GaussianBlur(4))
        img = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")
        ImageDraw.Draw(img).rounded_rectangle((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad),
                                              radius=18, outline=ACCENT, width=3)
    bar_h = 96
    canvas = Image.new("RGB", (img.width, img.height + bar_h), "white")
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.line((40, img.height + 8, img.width - 40, img.height + 8), fill=(225, 225, 225), width=2)
    size = 30
    while size > 16:                                            # shrink the caption until it fits
        f = font(size, bold=box is None)
        w = draw.textlength(caption, font=f)
        if w <= img.width - 60:
            break
        size -= 1
    draw.text(((img.width - w) / 2, img.height + 32), caption, fill=(30, 30, 30), font=f)
    return canvas.resize((WIDTH, round(canvas.height * WIDTH / canvas.width)), Image.LANCZOS)


def main():
    base = Image.open(SOURCE).convert("RGB")
    faded = Image.blend(base, Image.new("RGB", base.size, "white"), 0.78)
    frames, durations = [], []
    for box, regions, caption in STAGES:
        for s in (0.35, 0.7):                                   # short fade-in
            frames.append(frame(base, faded, box, regions, caption, s)); durations.append(70)
        frames.append(frame(base, faded, box, regions, caption)); durations.append(1700)
    frames.append(frame(base, base, None, None, FINALE)); durations.append(3200)
    # one shared palette, built from the full-colour finale plus a faded frame, so small coloured strokes survive
    sample = Image.new("RGB", (frames[0].width, frames[0].height * 2))
    sample.paste(frames[-1], (0, 0)); sample.paste(frames[2], (0, frames[0].height))
    palette = sample.quantize(colors=256, method=Image.Quantize.FASTOCTREE)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(TARGET, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False)
    print(f"wrote {TARGET} ({TARGET.stat().st_size / 1024:.0f} KiB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
