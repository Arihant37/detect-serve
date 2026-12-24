"""Draws this project's architecture diagram and whiteboard explainer video with Pillow.

    pip install pillow imageio-ffmpeg
    python docs/make_diagrams.py            # docs/architecture.png and docs/explainer.mp4
    python docs/make_diagrams.py --png      # picture only

Edit TITLE, NODES and STEPS below when the pipeline changes. The narration uses the built-in
Windows voice; on other systems the video is silent and keeps its on-screen captions.
"""
import math
import os
import random
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 15
BOX_W, BOX_H = 220, 86
INK, PAPER = (35, 38, 45), (253, 253, 250)
COLOURS = {"blue": (30, 100, 200), "green": (25, 130, 70), "red": (190, 50, 45),
           "orange": (190, 110, 0), "black": INK}
DOCS = Path(__file__).resolve().parent


def font(size):
    for name in ("Inkfree.ttf", "segoepr.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def wobble(points, seed, amount=1.6):
    """Turn straight segments into slightly shaky, hand-drawn ones (same shake every frame)."""
    rng, out = random.Random(seed), []
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        steps = max(2, int(math.dist((x1, y1), (x2, y2)) / 14))
        for i in range(steps):
            t = i / steps
            out.append((x1 + (x2 - x1) * t + rng.uniform(-amount, amount),
                        y1 + (y2 - y1) * t + rng.uniform(-amount, amount)))
    out.append(points[-1])
    return out


def stroke(d, points, colour, progress, width=4):
    """Draw the first `progress` (0..1) of a line. Returns the pen position while drawing."""
    n = max(2, int(len(points) * progress))
    if progress <= 0:
        return None
    d.line(points[:n], fill=colour, width=width, joint="curve")
    return points[n - 1] if progress < 1 else None


def edge_point(node, toward):
    """Where the line from a box's centre to `toward` leaves the box."""
    cx, cy = NODES[node][0], NODES[node][1]
    dx, dy = toward[0] - cx, toward[1] - cy
    s = min((BOX_W / 2 + 6) / abs(dx) if dx else 9e9, (BOX_H / 2 + 6) / abs(dy) if dy else 9e9)
    return cx + dx * s, cy + dy * s


def draw_node(d, key, progress):
    x, y, label, colour = NODES[key]
    l, t, r, b = x - BOX_W / 2, y - BOX_H / 2, x + BOX_W / 2, y + BOX_H / 2
    colour = COLOURS[colour]
    pen = stroke(d, wobble([(l, t), (r, t), (r + 2, b), (l, b + 2), (l - 1, t - 3)], key), colour,
                 min(1, progress / 0.6))
    text_part = max(0, (progress - 0.45) / 0.55)
    if text_part:
        lines = label.split("\n")
        shown, f = int(len(label) * text_part), font(27)
        for i, line in enumerate(lines):
            full = d.textlength(line, font=f)
            d.text((x - full / 2, y - 17 * len(lines) + 34 * i), line[:max(0, shown)], font=f, fill=colour)
            shown -= len(line) + 1
    return pen


def draw_edge(d, edge, progress):
    a, b = edge[0], edge[1]
    via = list(edge[2]) if len(edge) > 2 else []
    start = edge_point(a, via[0] if via else NODES[b][:2])
    end = edge_point(b, via[-1] if via else NODES[a][:2])
    path = wobble([start, *via, end], a + b)
    pen = stroke(d, path, INK, progress, 3)
    if progress >= 1:
        px, py = via[-1] if via else start
        angle = math.atan2(end[1] - py, end[0] - px)
        for side in (2.6, -2.6):
            d.line([end, (end[0] + 16 * math.cos(angle + side), end[1] + 16 * math.sin(angle + side))],
                   fill=INK, width=3)
    return pen


def wrap(d, text, f, width):
    lines, line = [], ""
    for word in text.split():
        if line and d.textlength(f"{line} {word}", font=f) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + [line]


def frame(step, progress, caption=True):
    """Everything before `step` fully drawn, `step` drawn up to `progress`."""
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    f = font(44)
    d.text(((W - d.textlength(TITLE, font=f)) / 2, 18), TITLE, font=f, fill=INK)
    pen = None
    for i, (_, nodes, edges) in enumerate(STEPS[: step + 1]):
        items = [("edge", e) for e in edges] + [("node", n) for n in nodes]
        for j, (kind, item) in enumerate(items):
            p = 1 if i < step else max(0, min(1, progress * len(items) - j))
            if p:
                pen = (draw_edge if kind == "edge" else draw_node)(d, item, p) or pen
    if pen:
        d.ellipse([pen[0] - 7, pen[1] - 7, pen[0] + 7, pen[1] + 7], fill=(230, 80, 60))
    if caption:
        cf = font(28)
        for i, line in enumerate(wrap(d, STEPS[step][0], cf, W - 120)):
            d.text(((W - d.textlength(line, font=cf)) / 2, 622 + 34 * i), line, font=cf, fill=(80, 80, 90))
    return img


def narrate(text, path):
    """Speak `text` into a wav file with the Windows voice. Returns False if unavailable."""
    if os.name != "nt":
        return False
    script = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
              " $f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(22050,"
              " [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono);"
              " $s.SetOutputToWaveFile($env:OUT, $f); $s.Speak($env:SAY); $s.Dispose()")
    done = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True,
                          env={**os.environ, "SAY": text, "OUT": str(path)})
    return done.returncode == 0 and path.exists()


def video(out):
    import imageio_ffmpeg

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sound, lengths = bytearray(), []
        for i, (text, _, _) in enumerate(STEPS):
            wav, pcm = tmp / f"{i}.wav", b""
            if narrate(text, wav):
                with wave.open(str(wav)) as w:
                    pcm = w.readframes(w.getnframes())
            spoken = len(pcm) / 44100
            frames = math.ceil((max(spoken, len(text) / 17 if not pcm else 0, 2.5) + 0.7) * FPS)
            lengths.append(frames)
            sound += pcm + bytes(2 * (round(frames / FPS * 22050) - len(pcm) // 2))
        with wave.open(str(tmp / "all.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(22050)
            w.writeframes(bytes(sound))
        writer = imageio_ffmpeg.write_frames(str(out), (W, H), fps=FPS, audio_path=str(tmp / "all.wav"),
                                             audio_codec="aac", quality=6, macro_block_size=8)
        writer.send(None)
        for i, frames in enumerate(lengths):
            drawing = min(frames * 2 // 3, 4 * FPS)
            held = None
            for k in range(frames):
                if k < drawing:
                    writer.send(frame(i, (k + 1) / drawing).tobytes())
                else:
                    held = held or frame(i, 1).tobytes()
                    writer.send(held)
        writer.close()
    return sum(lengths) / FPS


def main():
    frame(len(STEPS) - 1, 1, caption=False).crop((0, 0, W, 620)).save(DOCS / "architecture.png")
    if "--png" not in sys.argv:
        print(f"video: {video(DOCS / 'explainer.mp4'):.0f} seconds")


TITLE = "DetectServe: object detection as a web service"
NODES = {
    "img": (140, 220, "image upload", "black"),
    "check": (420, 220, "validate type\nand size", "red"),
    "pre": (700, 220, "resize and pad", "blue"),
    "model": (1020, 220, "YOLOX-s on\nonnxruntime", "orange"),
    "post": (1020, 440, "decode and NMS", "blue"),
    "json": (700, 440, "JSON boxes", "green"),
    "pic": (700, 560, "annotated image", "green"),
    "int8": (400, 440, "int8 version:\nabout 2x faster", "orange"),
}
STEPS = [
    ("You send a photo to the web service.", ["img"], []),
    ("The service first checks that it really is an image and is not too large.", ["check"], [("img", "check")]),
    ("The image is resized and passed to a pretrained YOLOX small model.", ["pre", "model"],
     [("check", "pre"), ("pre", "model")]),
    ("Overlapping boxes are removed, and you get back either JSON or the picture with boxes drawn.",
     ["post", "json", "pic"], [("model", "post"), ("post", "json"), ("post", "pic")]),
    ("The compressed eight bit model was about two times faster on a laptop processor.", ["int8"], []),
    ("It lost under one point of accuracy on five hundred test images. The Docker image has not been built yet.", [], []),
]


if __name__ == "__main__":
    main()
