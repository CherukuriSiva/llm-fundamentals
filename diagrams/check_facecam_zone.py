"""Report which corners of every PNG in diagrams/ are free for the OBS face camera.

A corner is "free" when almost no non-white pixels fall in it. The corner is
the right 25% of the width and the top or bottom 26.7% of the height (480x288
px of a 1920x1080 frame), so it works for any image size.

Run from the project root:  python diagrams/check_facecam_zone.py
"""

from pathlib import Path

import matplotlib.image as mpimg

DIAGRAMS = Path(__file__).resolve().parent


def ink_fraction(pixels, rows: slice, cols: slice) -> float:
    region = pixels[rows, cols, :3]
    return float((region.min(axis=2) < 0.92).mean())


def corner_report(path: Path, threshold: float = 0.002) -> tuple[bool, bool]:
    pixels = mpimg.imread(path)
    h, w = pixels.shape[:2]
    cols = slice(int(w * 0.75), w)
    bottom = ink_fraction(pixels, slice(int(h * 0.733), h), cols) <= threshold
    top = ink_fraction(pixels, slice(0, int(h * 0.267)), cols) <= threshold
    return bottom, top


def main() -> None:
    print(f"{'image':42} {'size':>11}  bottom-right  top-right")
    for path in sorted(DIAGRAMS.glob("*.png")) + sorted(DIAGRAMS.glob("video/*.png")):
        h, w = mpimg.imread(path).shape[:2]
        bottom, top = corner_report(path)
        print(f"{str(path.relative_to(DIAGRAMS)):42} {w:>5}x{h:<5}  {'free' if bottom else 'BUSY':^12}  {'free' if top else 'BUSY':^9}")


if __name__ == "__main__":
    main()
