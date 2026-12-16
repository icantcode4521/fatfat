"""Tan (parchment) puzzle Shorts, the channel format. 1080x1920, 30 fps, 6 s seamless loop + soft tick sound.
Usage: python3 make_tan.py <type> <n> <seed> <out.mp4> [hook-index]
types: clock arrow cloud pulse bulb. n = number shown in "puzzle N of 100".
Writes <out>.answer.txt with the odd cell (e.g. D4). Reference style: parchment paper, Lora italic titles,
black hand-inked icons, letter/number grid, 'puzzle N of 100', 'comment the square'.
"""
import numpy as np, cv2, math, sys, random, subprocess, wave, struct, os
from PIL import Image, ImageDraw, ImageFont
W, H, FPS, L = 1080, 1920, 30, 6.0
G = '/usr/share/fonts/truetype/google-fonts/'
def F(name, s): return ImageFont.truetype(G + name, s)
INK = (28, 22, 18); GREY = (120, 112, 100); RED = (190, 45, 35)
SPEC = {
 'clock': dict(cols=10, rows=10, px=97, py=97, hooks=[("one clock is running", "backwards", ""), ("one clock is running", "BACKWARDS", "red"), ("one clock is telling", "the wrong time", "")], sub="can you find it?"),
 'arrow': dict(cols=10, rows=10, px=97, py=97, hooks=[("one arrow is spinning", "the wrong way", ""), ("one arrow is spinning", "the WRONG way", "red"), ("one of these arrows", "is a rebel", "")], sub="can you find it?"),
 'cloud': dict(cols=6, rows=7, px=130, py=137, hooks=[("which cloud", "never rains?", ""), ("one cloud", "never rains", ""), ("which cloud stays", "bone dry?", "")], sub="can you find it?"),
 'pulse': dict(cols=8, rows=8, px=112, py=112, hooks=[("which circle", "never pulses?", ""), ("one circle is", "not breathing", ""), ("find the circle that", "stays still", "")], sub="can you find it?"),
 'bulb': dict(cols=8, rows=8, px=112, py=112, hooks=[("which bulb", "never lights up?", ""), ("one bulb is", "always dark", ""), ("find the bulb that", "never glows", "")], sub="can you find it?"),
}
def paper():
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    top = np.array((200, 196, 185), np.float32); mid = np.array((238, 231, 219), np.float32); bot = np.array((228, 220, 207), np.float32)
    k = np.clip(y / 0.32, 0, 1)[..., None]
    img = np.where(y[..., None] < 0.32, top * (1 - k) + mid * k, mid * (1 - (y[..., None] - 0.32) / 0.68) + bot * ((y[..., None] - 0.32) / 0.68))
    img = img * np.ones((1, W, 1), np.float32)
    rng = np.random.RandomState(3)
    n = cv2.GaussianBlur(rng.randn(H, W).astype(np.float32), (0, 0), 1.2) * 2.2
    img += n[..., None]
    xx = np.linspace(-1, 1, W, dtype=np.float32)[None, :]; yy = np.linspace(-1, 1, H, dtype=np.float32)[:, None]
    v = 1 - 0.07 * (xx ** 2 + yy ** 2)
    return np.clip(img * v[..., None], 0, 255).astype(np.uint8)
def static_layer(t, n, hook):
    sp = SPEC[t]; im = Image.fromarray(paper()); d = ImageDraw.Draw(im)
    l1, l2, hl = sp['hooks'][hook % len(sp['hooks'])]
    ft = F('Lora-Italic-Variable.ttf', 96)
    def fit(txt, f, maxw=980):
        s = f.size
        while f.getlength(txt) > maxw and s > 40: s -= 2; f = F('Lora-Italic-Variable.ttf', s)
        return f
    d.text((W // 2, 245), l1, font=fit(l1, ft), fill=INK, anchor='mm')
    if hl == 'red' and any(c.isupper() for c in l2):
        words = l2.split(' '); f2 = fit(l2, ft); total = f2.getlength(l2); x = W / 2 - total / 2
        for w in words:
            col = RED if w.isupper() else INK
            d.text((x, 365), w, font=f2, fill=col, anchor='lm'); x += f2.getlength(w + ' ')
    else:
        d.text((W // 2, 365), l2, font=fit(l2, ft), fill=INK, anchor='mm')
    d.text((W // 2, 480), sp['sub'], font=F('Lora-Italic-Variable.ttf', 48), fill=GREY, anchor='mm')
    cols, rows, px, py = sp['cols'], sp['rows'], sp['px'], sp['py']
    gx0 = (W - cols * px) // 2 + 20; gy0 = 600 + (0 if rows >= 10 else 20)
    sp['gx0'], sp['gy0'] = gx0, gy0
    for c in range(cols): d.text((gx0 + c * px + px // 2, gy0 - 28), chr(65 + c), font=F('Lora-Variable.ttf', 34), fill=GREY, anchor='mm')
    for r in range(rows): d.text((gx0 - 56, gy0 + r * py + py // 2 + 4), str(r + 1), font=F('Lora-Variable.ttf', 36), fill=GREY, anchor='mm')
    fy = gy0 + rows * py + 36
    d.line((W // 2 - 200, fy, W // 2 + 200, fy), fill=(150, 142, 130), width=2)
    d.text((W // 2, fy + 66), f"puzzle {n} of 100", font=F('Lora-Italic-Variable.ttf', 62), fill=INK, anchor='mm')
    d.text((W // 2, fy + 132), "comment the square", font=F('Lora-Italic-Variable.ttf', 46), fill=GREY, anchor='mm')
    d.text((W // 2, fy + 196), "a new puzzle every day", font=F('Lora-Italic-Variable.ttf', 36), fill=(140, 132, 120), anchor='mm')
    return np.array(im), sp
S = 8
def P(x): return int(round(x * S))
def line(img, a, b, w, col=INK):
    cv2.line(img, (P(a[0]), P(a[1])), (P(b[0]), P(b[1])), col, w, cv2.LINE_AA, 3)
def circ(img, c, r, col, th):
    cv2.circle(img, (P(c[0]), P(c[1])), P(r), col, th, cv2.LINE_AA, 3)
def clock(img, cx, cy, tt, ph, dirn):
    r = 40
    circ(img, (cx, cy), r, INK, 3)
    for k in range(12):
        a = k * math.pi / 6; line(img, (cx + math.sin(a) * (r - 2), cy - math.cos(a) * (r - 2)), (cx + math.sin(a) * (r - 7), cy - math.cos(a) * (r - 7)), 2)
    am = ph[0] + dirn * 2 * math.pi * 2 * tt / L; ah = ph[1] + dirn * 2 * math.pi * 1 * tt / L
    line(img, (cx, cy), (cx + math.sin(am) * r * 0.74, cy - math.cos(am) * r * 0.74), 3)
    line(img, (cx, cy), (cx + math.sin(ah) * r * 0.5, cy - math.cos(ah) * r * 0.5), 5)
    cv2.circle(img, (P(cx), P(cy)), P(3.2), INK, -1, cv2.LINE_AA, 3)
def arrow(img, cx, cy, a, ln=58):
    dx, dy = math.sin(a), -math.cos(a); tail = (cx - dx * ln / 2, cy - dy * ln / 2); head = (cx + dx * ln / 2, cy + dy * ln / 2)
    line(img, tail, head, 5)
    for s in (-1, 1):
        b = a + math.pi + s * 0.5; line(img, head, (head[0] + math.sin(b) * 17, head[1] - math.cos(b) * 17), 5)
def cloud(img, cx, cy, col=INK):
    for ox, oy, rr in ((-20, 4, 20), (0, -8, 26), (21, 3, 21)):
        cv2.circle(img, (P(cx + ox), P(cy + oy)), P(rr), col, -1, cv2.LINE_AA, 3)
    cv2.rectangle(img, (P(cx - 20), P(cy + 4)), (P(cx + 21), P(cy + 24)), col, -1, cv2.LINE_AA, 3)
    cv2.ellipse(img, (P(cx - 20), P(cy + 14)), (P(20), P(10)), 0, 0, 360, col, -1, cv2.LINE_AA, 3)
    cv2.ellipse(img, (P(cx + 21), P(cy + 14)), (P(21), P(10)), 0, 0, 360, col, -1, cv2.LINE_AA, 3)
def build(t, n, seed, hook):
    rnd = random.Random(seed)
    base, sp = static_layer(t, n, hook)
    cols, rows, px, py, gx0, gy0 = sp['cols'], sp['rows'], sp['px'], sp['py'], sp['gx0'], sp['gy0']
    oc, orow = rnd.randrange(cols), rnd.randrange(rows)
    ph = {(c, r): (rnd.uniform(0, 6.283), rnd.uniform(0, 6.283), rnd.uniform(0, 1)) for c in range(cols) for r in range(rows)}
    def frame(i):
        tt = i / FPS; img = base.copy()
        big = cv2.resize(img, None, fx=1, fy=1)  # drawing uses shift for subpixel AA directly on img
        for r in range(rows):
            for c in range(cols):
                cx = gx0 + c * px + px / 2; cy = gy0 + r * py + py / 2; p = ph[(c, r)]; odd = (c == oc and r == orow)
                if t == 'clock': clock(img, cx, cy, tt, p, -1 if odd else 1)
                elif t == 'arrow':
                    a = (r + c) * 0.34 + 0.2 + (-1 if odd else 1) * 2 * math.pi * tt / L; arrow(img, cx, cy, a)
                elif t == 'cloud':
                    cloud(img, cx, cy - 22)
                    if not odd:
                        u = (tt / L * 2 + p[2]) % 1.0
                        if u < 0.65:
                            for k in range(3):
                                f = ((tt / L * 6 + p[2] * 3 + k * 0.33) % 1.0)
                                x = cx + (k - 1) * 15; y = cy + 8 + f * 40
                                col = tuple(int(INK[j] * (1 - 0.5 * f) + 225 * 0.5 * f) for j in range(3))
                                line(img, (x, y), (x, y + 9), 5, col)
                elif t == 'pulse':
                    rr = 36 if odd else 36 * (0.62 + 0.38 * (0.5 + 0.5 * math.sin(2 * math.pi * (tt / L * 2 + p[2]))))
                    circ(img, (cx, cy), rr, INK, 4); cv2.circle(img, (P(cx), P(cy)), P(4), INK, -1, cv2.LINE_AA, 3)
                elif t == 'bulb':
                    on = (not odd) and math.sin(2 * math.pi * (tt / L * 2 + p[2])) > -0.25
                    if on:
                        cv2.circle(img, (P(cx), P(cy - 4)), P(30), (110, 205, 245), -1, cv2.LINE_AA, 3)
                    circ(img, (cx, cy - 4), 24, INK, 4); cv2.rectangle(img, (P(cx - 10), P(cy + 18)), (P(cx + 10), P(cy + 32)), INK, -1, cv2.LINE_AA, 3)
        return img
    return frame, f"{chr(65 + oc)}{orow + 1}"
def tick_wav(path):
    sr = 44100; n = int(sr * L); a = np.zeros(n, np.float32)
    for k in range(int(L * 2)):
        s = int(k * 0.5 * sr); m = int(sr * 0.03)
        tt = np.arange(m) / sr; a[s:s + m] += (np.sin(2 * np.pi * 1900 * tt) * np.exp(-tt * 140) * 0.5).astype(np.float32)
    w = wave.open(path, 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
    w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes()); w.close()
if __name__ == '__main__':
    t, n, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    hook = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    frame, ans = build(t, n, seed, hook)
    tmpv = out + '.v.mp4'; tw = out + '.tick.wav'; tick_wav(tw)
    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '19', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', tmpv], stdin=subprocess.PIPE)
    for i in range(int(L * FPS)): p.stdin.write(frame(i).tobytes())
    p.stdin.close(); p.wait()
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmpv, '-i', tw, '-c:v', 'copy', '-c:a', 'aac', '-b:a', '128k', '-shortest', out], check=True)
    os.remove(tmpv); os.remove(tw); open(out + '.answer.txt', 'w').write(ans); print(out, 'answer', ans)
