"""Exact copy of the reference 'SOUND HUNT / Whose bat are you hearing?' reel.

render(num, out, seed, L=None) -> answer string (cell number 1..12 whose bat is audible).
The video is a seamless loop: every ball's bounce period is snapped so it completes a
whole number of bounces over the clip, the audio is rendered circularly (hit tails wrap
to the start), and the clip ends exactly one frame before it would repeat frame 0.
12 static batters; a red ball bounces on each bat at its own rhythm. Only the
answer cell's bounce makes the "tock" sound.
"""
import math
import os
import subprocess
import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1080, 1920
FPS = 30
DURATION = 10.0
SS = 3  # supersampling for the static layer

BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# screen (884x1920 phone) -> reel (1080x1920)
K = 1 / 0.903
OX = 45.6

def rx(x):
    return (x + OX) * K

def ry(y):
    return y * K

BG = (8, 12, 24)
CELL_FILL = (14, 26, 46)
CELL_BORDER = (44, 54, 76)
BALL = (226, 57, 49)
SKIN = (224, 168, 126)
BAT = (226, 174, 100)
LEGS = (232, 236, 244)
NUMCOL = (219, 228, 250)
SUBCOL = (255, 186, 80)
FOOTCOL = (222, 230, 244)

SHIRTS = [(227, 128, 239), (76, 150, 255), (255, 171, 55),
          (32, 190, 221), (255, 106, 91), (115, 194, 98)]

CELL_X = [68, 321, 574]
CELL_Y = [430, 646, 862, 1078]
CELL_W, CELL_H = 240, 203

# fitted from the reference: (bounce period s, bounce height px, reference phase)
BALLS = [(0.60, 67, 0.89), (0.90, 87, 0.52), (0.50, 61, 0.39), (0.99, 93, 0.81),
         (0.75, 77, 0.94), (0.99, 94, 0.12), (0.55, 65, 0.84), (0.80, 80, 0.68),
         (0.95, 90, 0.81), (0.65, 71, 0.77), (0.85, 83, 0.57), (0.70, 74, 0.09)]
FLOOR = 108.0      # ball centre y (cell coords, screen px) when touching the bat
BALL_X = 177.0
BALL_R = 11.5


def _font(size):
    return ImageFont.truetype(BOLD, int(round(size * SS)))


def build_static():
    im = Image.new("RGB", (W * SS, H * SS), BG)
    d = ImageDraw.Draw(im)

    def P(x, y):  # screen coords -> supersampled reel coords
        return (rx(x) * SS, ry(y) * SS)

    def poly(pts, col):
        d.polygon([P(*p) for p in pts], fill=col)

    def thick(p0, p1, wid, col):
        (x0, y0), (x1, y1) = p0, p1
        dx, dy = x1 - x0, y1 - y0
        n = math.hypot(dx, dy)
        nx, ny = -dy / n * wid / 2, dx / n * wid / 2
        poly([(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)], col)

    # texts
    f = _font(66 * K)
    d.text(P(442, 329), "SOUND HUNT", font=f, fill=(255, 255, 255), anchor="ms")
    f = _font(30 * K)
    d.text(P(442, 387), "Whose bat are you hearing?", font=f, fill=SUBCOL, anchor="ms")
    d.text(P(441, 1333), "Sound ON. Comment 1-12!", font=f, fill=FOOTCOL, anchor="ms")

    fn = _font(33 * K)
    for i in range(12):
        cx0 = CELL_X[i % 3]
        cy0 = CELL_Y[i // 3]
        col = SHIRTS[i % 6]
        # cell
        x0, y0 = P(cx0, cy0)
        x1, y1 = P(cx0 + CELL_W, cy0 + CELL_H)
        r = 13 * K * SS
        d.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=CELL_BORDER)
        b = 2 * K * SS
        d.rounded_rectangle([x0 + b, y0 + b, x1 - b, y1 - b], radius=r - b, fill=CELL_FILL)

        def Q(x, y):
            return (cx0 + x, cy0 + y)

        # legs
        thick(Q(97, 152), Q(85.4, 184.3), 12.7, LEGS)
        thick(Q(103, 152), Q(114, 184), 12.7, LEGS)
        # body (rounded rect)
        bx0, by0 = P(*Q(80.7, 95))
        bx1, by1 = P(*Q(116, 153))
        d.rounded_rectangle([bx0, by0, bx1, by1], radius=11 * K * SS, fill=col)
        # head
        hx, hy = Q(98.4, 75)
        rr = 17.5
        d.ellipse([P(hx - rr, hy - rr), P(hx + rr, hy + rr)], fill=SKIN)
        cut = cy0 + 73.6
        half = math.sqrt(rr * rr - (hy - cut) ** 2)
        a1 = math.atan2(cut - hy, -half)          # left end of chord (angle ~ 180+)
        a2 = math.atan2(cut - hy, half)           # right end of chord
        pts = [(hx + rr * math.cos(a1 + (a2 - a1) * k / 40), hy + rr * math.sin(a1 + (a2 - a1) * k / 40))
               for k in range(41)]
        poly(pts, col)
        poly([(hx - rr - 0.8, cut - 1.3), (hx + rr + 0.8, cut - 1.3), (hx + rr + 0.8, cut + 0.2), (hx - rr - 0.8, cut + 0.2)], col)
        # arm + bat
        thick(Q(102.7, 111.7), Q(133.4, 123.3), 7.5, SKIN)
        poly([Q(131, 120), Q(200.7, 121.7), Q(200.7, 136), Q(131, 130)], BAT)
        # number
        d.text(P(*Q(213, 36.5)), str(i + 1), font=fn, fill=NUMCOL, anchor="ms")

    im = im.resize((W, H), Image.LANCZOS)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def synth_audio(times, dur, sr=44100, seed=0):
    """periodic track of length dur: hit tails running past the end wrap to the start."""
    rng = np.random.RandomState(seed)
    n = int(round(dur * sr))
    out = np.zeros(n, np.float32)
    L = int(0.25 * sr)
    t = np.arange(L) / sr
    att = 1 - np.exp(-t / 0.0006)
    tone = 0.8 * (0.55 * np.sin(2 * np.pi * 520 * t) * np.exp(-t / 0.024)
            + 0.22 * np.sin(2 * np.pi * 1152 * t) * np.exp(-t / 0.016)
            + 0.10 * np.sin(2 * np.pi * 2310 * t) * np.exp(-t / 0.010))
    noise = rng.randn(L)
    # crude low-pass (~6 kHz) and high-pass (~1.5 kHz) on the noise
    k = np.ones(3) / 3
    noise = np.convolve(noise, k, mode="same")
    noise = noise - np.convolve(noise, np.ones(12) / 12, mode="same")
    click = noise * np.exp(-t / 0.009) * 0.45
    hit = ((tone + click) * att).astype(np.float32)
    hit *= 0.95 / np.abs(hit).max()
    for tm in times:
        i = int(round(tm * sr)) % n
        idx = (i + np.arange(len(hit))) % n
        np.add.at(out, idx, hit)
    return np.clip(out, -1, 1), sr


def render(num, out, seed, L=None, ending=True):
    """`ending` is accepted for API compatibility and ignored: no reveal, the clip loops."""
    nfr = int(round((float(L) if L else DURATION) * FPS))
    dur = nfr / FPS                      # exact loop length (frame nfr == frame 0)
    rng = np.random.RandomState(seed * 1000 + num)
    order = rng.permutation(12)  # cell i gets ball params BALLS[order[i]]
    params = []
    for i in range(12):
        P_, Hh, ph = BALLS[order[i]]
        nb = max(1, int(round(dur / P_)))   # whole number of bounces per loop
        params.append((dur / nb, Hh, ph))
    phases = rng.rand(12)
    answer = int(rng.randint(12))

    static = build_static()

    def ball_y(i, t):
        P_, Hh, _ = params[i]
        u = (t / P_ + phases[i]) % 1.0
        return FLOOR - Hh * (1 - (2 * u - 1) ** 2)

    # bounce (contact) times of the answer cell inside [0, dur)
    P_a = params[answer][0]
    nb_a = int(round(dur / P_a))
    hits = [((k - phases[answer]) * P_a) % dur for k in range(nb_a)]

    audio, sr = synth_audio(hits, dur, seed=seed)
    wav_path = out + ".tmp.wav"
    with wave.open(wav_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.round(audio * 32767).astype(np.int16).tobytes())

    cmd = ["ffmpeg", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", wav_path,
           "-c:v", "libx264", "-preset", "medium", "-profile:v", "high", "-crf", "16", "-pix_fmt", "yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2", "-t", "%.6f" % dur,
           "-movflags", "+faststart", out]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    ball_col = (BALL[2], BALL[1], BALL[0])
    for f in range(nfr):
        t = f / FPS
        fr = static.copy()
        for i in range(12):
            cx = rx(CELL_X[i % 3] + BALL_X)
            cy = ry(CELL_Y[i // 3] + ball_y(i, t))
            cv2.circle(fr, (int(round(cx * 16)), int(round(cy * 16))), int(round(BALL_R * K * 16)),
                       ball_col, -1, cv2.LINE_AA, 4)
        pr.stdin.write(fr.tobytes())
    pr.stdin.close()
    pr.wait()
    os.remove(wav_path)
    return str(answer + 1)


if __name__ == "__main__":
    import sys
    print(render(3, sys.argv[1] if len(sys.argv) > 1 else "/tmp/refs/sound_sample.mp4", 5))
