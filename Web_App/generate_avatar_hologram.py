from pathlib import Path
import numpy as np
from PIL import Image
import imageio.v2 as iio

BASE_DIR = Path(__file__).resolve().parent
FRAMES_DIR = BASE_DIR / "assets" / "hologram_avatar"
FRAME_PATHS = [
    FRAMES_DIR / "1.png",
    FRAMES_DIR / "2.png",
    FRAMES_DIR / "3.png",
]
OUTPUT_PATH = BASE_DIR / "assets" / "avatar_hologram.mp4"

FPS = 24
DURATION_SEC = 6.0
CYCLE_STEPS_PER_SEC = 8.0

CANVAS_WIDTH = 1280
CANVAS_HEIGHT = 720

LAYOUT_SIZE = min(CANVAS_WIDTH, CANVAS_HEIGHT)
ORIGIN_X = (CANVAS_WIDTH - LAYOUT_SIZE) // 2
ORIGIN_Y = (CANVAS_HEIGHT - LAYOUT_SIZE) // 2

SPRITE_SCALE = 0.34
SPRITE_MAX_SIZE = max(80, int(LAYOUT_SIZE * SPRITE_SCALE))
EDGE_PADDING = max(10, int(LAYOUT_SIZE * 0.02))


def build_pyramid_frame(pil_frame: Image.Image) -> np.ndarray:
    canvas = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), (0, 0, 0))
    scaled = pil_frame.copy()
    scaled.thumbnail((SPRITE_MAX_SIZE, SPRITE_MAX_SIZE), Image.Resampling.LANCZOS)

    top_img = scaled.rotate(0, expand=True)
    top_pos = (
        ORIGIN_X + (LAYOUT_SIZE - top_img.width) // 2,
        ORIGIN_Y + EDGE_PADDING,
    )

    right_img = scaled.rotate(-90, expand=True)
    right_pos = (
        ORIGIN_X + LAYOUT_SIZE - EDGE_PADDING - right_img.width,
        ORIGIN_Y + (LAYOUT_SIZE - right_img.height) // 2,
    )

    bottom_img = scaled.rotate(180, expand=True)
    bottom_pos = (
        ORIGIN_X + (LAYOUT_SIZE - bottom_img.width) // 2,
        ORIGIN_Y + LAYOUT_SIZE - EDGE_PADDING - bottom_img.height,
    )

    left_img = scaled.rotate(90, expand=True)
    left_pos = (
        ORIGIN_X + EDGE_PADDING,
        ORIGIN_Y + (LAYOUT_SIZE - left_img.height) // 2,
    )

    for img, pos in [
        (top_img, top_pos),
        (right_img, right_pos),
        (bottom_img, bottom_pos),
        (left_img, left_pos),
    ]:
        if img.mode == "RGBA":
            canvas.paste(img, pos, mask=img.split()[3])
        else:
            canvas.paste(img.convert("RGB"), pos)

    return np.array(canvas)


def main():
    for p in FRAME_PATHS:
        if not p.exists():
            raise FileNotFoundError(f"Missing frame: {p}")

    pil_frames = [Image.open(p).convert("RGBA") for p in FRAME_PATHS]
    pyramid_frames = [build_pyramid_frame(f) for f in pil_frames]

    num_frames = int(np.ceil(DURATION_SEC * FPS))
    talk_pattern = [0, 1, 2, 1]
    talk_step = 0.0

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT_PATH.exists():
        OUTPUT_PATH.unlink()

    writer = iio.get_writer(
        str(OUTPUT_PATH),
        fps=FPS,
        codec="libx264",
        pixelformat="yuv420p",
    )
    try:
        for _ in range(num_frames):
            pattern_idx = int(talk_step) % len(talk_pattern)
            frame_idx = talk_pattern[pattern_idx]
            writer.append_data(pyramid_frames[frame_idx])
            talk_step += CYCLE_STEPS_PER_SEC / FPS
    finally:
        writer.close()

    print("DONE:", OUTPUT_PATH, OUTPUT_PATH.stat().st_size)


if __name__ == "__main__":
    main()