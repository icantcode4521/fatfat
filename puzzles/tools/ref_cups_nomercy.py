"""Exact copy of the 'NO MERCY / KEEP YOUR EYES ON GOLD' cups reference (spotquestt style).
render(num, out, seed, L=None) -> answer string (cup number 1-12, row-major, 3 columns x 4 rows).
Loops seamlessly: frame 0 is the gold cup starting to lift out of the settled grid, the last frame is the frame on
which the last cup settles back into the grid (identical to the pre-lift grid), so platform looping has no seam.
No answer reveal; no holds/duplicate frames; length 178 frames = 5.93 s (ends on the frame the last cup settles), 1080x1920, 30 fps.  Everything is drawn in 'screen' coordinates measured on the 884x1920 recording and mapped to
the 1080x1920 reel with reel_x=(sx+45.6)/0.903, reel_y=sy/0.903."""
import numpy as np, cv2, math, os, subprocess, wave, tempfile, random, hashlib
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
K = 1 / 0.903
LAST_HASHES = []   # md5 of every rendered frame of the last render() (for duplicate-frame checks)
INTER = '/usr/share/fonts/opentype/inter/'


def R(x, y):
    return (x + 45.6) * K, y * K


# ---------------------------------------------------------------- layout (screen coords of the white top-ellipse centre)
COLX = [185.0, 440.0, 695.0]
ROWY = [606.0, 802.0, 998.0, 1194.0]
CELL = [(COLX[c], ROWY[r]) for r in range(4) for c in range(3)]          # cell index = r*3+c  (0..11)
RING_C = (440.0, 900.0)
RING_R = 275.0
RING_CELLS = [3, 0, 1, 2, 5, 8, 11, 10, 9, 6]    # clockwise from left: r2c1,r1c1,r1c2,r1c3,r2c3,r3c3,r4c3,r4c2,r4c1,r3c1
CELL_SLOT = {c: i for i, c in enumerate(RING_CELLS)}
RING_A0 = -162.0
RING_STEP = 36.0


def wb_of(cy):             # bottom width (screen px) of the cup whose top centre is at cy
    return 133.0 + 0.0716 * (cy - 606.0)


def ring_pos(ang):
    a = math.radians(ang)
    return RING_C[0] + RING_R * math.cos(a), RING_C[1] + RING_R * math.sin(a)


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


# ---------------------------------------------------------------- cup sprite
def build_cup():
    ss, Wd, Hd, ox, oy, S = 3, 480, 520, 240, 100, 400.0
    ys, xs = np.mgrid[0:Hd * ss, 0:Wd * ss].astype(np.float32)
    x = (xs / ss - ox) / S
    y = (ys / ss - oy) / S
    del xs, ys
    hw = 0.32 + 0.18 * np.clip(y, 0, 0.64) / 0.64
    cone = (y >= 0) & (y <= 0.64) & (np.abs(x) <= hw)
    ew = 0.5 * np.sqrt(np.clip(1 - ((y - 0.64) / 0.30) ** 2, 0, 1))
    low = (y > 0.64) & (np.abs(x) <= ew)
    body = cone | low
    hweff = np.where(y <= 0.64, hw, 0.5)
    q = np.clip((x / hweff + 1) / 2, 0, 1)
    qs = [0.0] + list(np.linspace(0.03, 0.97, 32)) + [1.0]
    Ls = [96, 126, 142, 160, 182, 212, 205, 190, 179, 175, 171, 165, 160, 159, 162, 167, 172, 180, 187, 180, 170, 167,
          163, 155, 149, 143, 137, 129, 122, 114, 106, 97, 88, 62]
    Lm = np.interp(q, qs, Ls).astype(np.float32)
    m = np.interp(y / 0.64, [0, .62, .94, 3], [1, 1, .72, .72]).astype(np.float32)
    Lm = Lm * m
    rgb = np.stack([Lm, Lm * 1.035, Lm * 1.10], -1)
    rgb = np.clip(rgb, 0, 255)
    alpha = body.astype(np.float32)
    # bottom rim light line (lower half of bottom ellipse)
    rr = np.sqrt((x / 0.495) ** 2 + ((y - 0.64) / 0.293) ** 2)
    rim = (y >= 0.62) & (np.abs(rr - 1) < 0.016) & (alpha > 0)
    rimcol = np.array([188, 191, 200], np.float32)
    rgb[rim] = rimcol
    # top ellipse
    e = np.sqrt((x / 0.32) ** 2 + (y / 0.205) ** 2)
    top = e <= 1
    rimv = np.clip((e - 0.90) / 0.10, 0, 1)[..., None]
    rgb[top] = ((1 - rimv) * np.array([250, 249, 252], np.float32) + rimv * np.array([196, 199, 208], np.float32))[top]
    inner = e <= 0.90
    rgb[inner] = (255, 253, 255)
    ring = (np.abs(e - 0.83) < 0.012)
    rgb[ring] = (226, 227, 234)
    outl = (np.abs(e - 1) < 0.012)
    rgb[outl] = 0.45 * rgb[outl] + 0.55 * np.array([96, 102, 114], np.float32)
    alpha = np.maximum(alpha, top.astype(np.float32))
    pm = rgb * alpha[..., None]
    pm = cv2.resize(pm, (Wd, Hd), interpolation=cv2.INTER_AREA)
    al = cv2.resize(alpha, (Wd, Hd), interpolation=cv2.INTER_AREA)
    return pm, al, ox, oy, S


def build_shadow():
    Wd, Hd, ox, oy, S = 640, 640, 320, 140, 400.0
    ys, xs = np.mgrid[0:Hd, 0:Wd].astype(np.float32)
    x = (xs - ox) / S
    y = (ys - oy) / S
    e = (x / 0.56) ** 2 + ((y - 0.68) / 0.36) ** 2
    a = (e <= 1).astype(np.float32)
    a = cv2.GaussianBlur(a, (0, 0), 0.10 * S)
    return a, ox, oy, S


def blit_pm(dst, pm, al, cx, cy, scale):
    """premultiplied sprite blit; (cx,cy) = position of the sprite origin in dst."""
    h, w = al.shape
    nw, nh = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
    p2 = cv2.resize(pm, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    a2 = cv2.resize(al, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return p2, a2, nw, nh


def comp(dst, p2, a2, x0, y0):
    nh, nw = a2.shape
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(W, x0 + nw), min(H, y0 + nh)
    if xb <= xa or yb <= ya:
        return
    sp = p2[ya - y0:yb - y0, xa - x0:xb - x0]
    sa = a2[ya - y0:yb - y0, xa - x0:xb - x0, None]
    roi = dst[ya:yb, xa:xb]
    roi[:] = roi * (1 - sa) + sp


def build_ball():
    n = 160
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float32)
    x = (xs - n / 2) / (n / 2)
    y = (ys - n / 2) / (n / 2)
    r = np.sqrt(x * x + y * y)
    inside = np.clip((1 - r) * (n / 2) / 1.5, 0, 1)
    d = np.sqrt((x + 0.30) ** 2 + (y + 0.35) ** 2)
    t = np.clip(d / 1.25, 0, 1)
    c0 = np.array([255, 222, 100], np.float32)
    c1 = np.array([238, 170, 28], np.float32)
    c2 = np.array([178, 108, 6], np.float32)
    col = np.where(t[..., None] < 0.5, c0 + (c1 - c0) * (t[..., None] / 0.5), c1 + (c2 - c1) * ((t[..., None] - 0.5) / 0.5))
    return col * inside[..., None], inside


def build_glow():
    n = 400
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float32)
    r = np.sqrt(((xs - n / 2) / (n / 2)) ** 2 + ((ys - n / 2) / (n / 2)) ** 2)
    a = np.exp(-(r / 0.42) ** 2) * 0.60
    a[r > 1] = 0
    return a


# ---------------------------------------------------------------- background + text
BG_Y = [0, 120, 400, 540, 680, 820, 960, 1100, 1240, 1380, 1520, 1660, 1735]
BG_C = [(20, 28, 36), (23, 32, 40), (39, 49, 62), (46, 59, 70), (51, 67, 81), (57, 71, 86), (57, 73, 87), (54, 68, 83),
        (48, 62, 76), (41, 54, 66), (33, 43, 55), (26, 34, 45), (22, 30, 40)]


def build_bg(rng):
    ys = np.arange(H) / K                      # screen y of every reel row
    cols = np.stack([np.interp(ys, BG_Y, [c[i] for c in BG_C]) for i in range(3)], -1) / 0.96   # (H,3)
    xs = np.arange(W) / K - 45.6                # screen x of every reel column
    dx = np.abs(xs - 442.0)
    h = 1 - 0.4 * (dx / 440.0) ** 1.7
    bg = cols[:, None, :] * h[None, :, None]
    bg += rng.normal(0, 0.8, (H, W, 1))
    return bg.astype(np.float32)


def text_layer():
    lay = Image.new('L', (W, H), 0)
    d = ImageDraw.Draw(lay)

    def fit(txt, fontfile, target_w_screen, cap_screen):
        size = 100
        for _ in range(8):
            f = ImageFont.truetype(INTER + fontfile, size)
            bb = f.getbbox(txt)
            size = size * (target_w_screen * K) / (bb[2] - bb[0])
        return ImageFont.truetype(INTER + fontfile, int(round(size)))
    return lay, d, fit


def build_text_rgba():
    out = np.zeros((H, W, 4), np.float32)
    # NO MERCY
    f1 = ImageFont.truetype(INTER + 'Inter-ExtraBold.otf', 100)
    f1s = None
    def draw_center(txt, font, cx_s, base_s, fill):
        lay = Image.new('L', (W, H), 0)
        d = ImageDraw.Draw(lay)
        w = d.textlength(txt, font=font)
        x = (cx_s + 45.6) * K - w / 2
        d.text((x, base_s * K), txt, font=font, fill=255, anchor='ls')
        return np.asarray(lay, np.float32) / 255.0
    return draw_center


# ---------------------------------------------------------------- audio
def synth_audio(events, n_loop, sr=44100, seed=0):
    """n_loop samples; synthesised with a 1.5 s overhang whose tail is wrapped onto the start, so the
    audio is circular (no click / no cut-off thump at the loop point)."""
    rng = np.random.RandomState(seed + 7)
    n = n_loop + int(1.5 * sr)
    y = np.zeros(n, np.float32)
    t_all = np.arange(n) / sr

    def add(t0, sig):
        i = int(t0 * sr)
        j = min(n, i + len(sig))
        if i < n:
            y[i:j] += sig[:j - i]

    def tone(f, d, dec, amp, harm=((1, 1), (2, .35), (3, .12))):
        t = np.arange(int(d * sr)) / sr
        s = sum(g * np.sin(2 * np.pi * f * h * t) for h, g in harm)
        return (s * np.exp(-t * dec) * np.minimum(1, t / 0.003) * amp).astype(np.float32)

    def thump(f0, f1, d, amp):
        t = np.arange(int(d * sr)) / sr
        f = f1 + (f0 - f1) * np.exp(-t * 28)
        ph = 2 * np.pi * np.cumsum(f) / sr
        return (np.sin(ph) * np.exp(-t * (6 / d)) * np.minimum(1, t / 0.002) * amp).astype(np.float32)

    def swoosh(d, f0, f1, amp):
        from scipy.signal import butter, lfilter
        m = int(d * sr)
        nz = rng.randn(m)
        out = np.zeros(m)
        seg = 8
        for k in range(seg):
            a, b = k * m // seg, (k + 1) * m // seg
            fc = f0 + (f1 - f0) * (k + .5) / seg
            bb, aa = butter(2, [max(80, fc * .6) / (sr / 2), min(sr / 2 - 100, fc * 1.5) / (sr / 2)], btype='band')
            out[a:b] = lfilter(bb, aa, nz)[a:b]
        env = np.sin(np.pi * np.arange(m) / m) ** 1.5
        return (out * env * amp / (np.abs(out).max() + 1e-9)).astype(np.float32)

    for kind, t0, *p in events:
        if kind == 'ding':
            add(t0, tone(667, 1.0, 5.0, 0.30, ((1, 1), (2, .5), (3, .15))))
            add(t0, swoosh(0.22, 900, 2200, 0.10))
        elif kind == 'lower':
            add(t0, swoosh(0.4, 500, 250, 0.16))
        elif kind == 'land':
            add(t0, thump(190, 95, 0.22, 0.55))
            add(t0, swoosh(0.08, 1400, 900, 0.10))
        elif kind == 'tick':
            add(t0, tone(678, 0.22, 11.0, 0.36))
            add(t0, thump(160, 110, 0.16, 0.38))
        elif kind == 'swap':
            add(t0, swoosh(0.28, 450, 1250, 0.18))
            add(t0, thump(130, 90, 0.14, 0.34))
            add(t0 + 0.24, tone(560, 0.12, 30.0, 0.20, ((1, 1), (2, .3))))
            add(t0 + 0.25, thump(140, 100, 0.12, 0.28))
        elif kind == 'ring':
            add(t0, swoosh(0.55, 350, 1700, 0.26))
            add(t0, tone(300, 0.5, 4.0, 0.0))
            add(t0 + 0.44, thump(150, 70, 0.4, 0.55))
        elif kind == 'spin':
            add(t0, swoosh(0.95, 500, 900, 0.20))
        elif kind == 'back':
            add(t0, swoosh(0.5, 1000, 400, 0.18))
            add(t0 + p[0] - 0.03, thump(150, 85, 0.3, 0.55))
            add(t0 + p[0] - 0.03, tone(520, 0.3, 14.0, 0.14))
    loop = y[:n_loop].copy()
    tail = y[n_loop:]
    loop[:len(tail)] += tail             # circular wrap of the decaying tail
    pk = np.abs(loop).max()
    loop = loop / pk * 0.78
    return np.round(loop * 32767).astype(np.int16)


# ---------------------------------------------------------------- main
def render(num, out, seed, L=None, ending=True):
    """`ending` is accepted for backwards compatibility and ignored (no answer reveal any more)."""
    rnd = random.Random(seed * 131 + num * 7919)
    rng = np.random.RandomState(seed + num)
    bg = build_bg(rng)
    # text
    draw_center = build_text_rgba()
    ft = ImageFont.truetype(INTER + 'Inter-ExtraBold.otf', TITLE_SIZE)
    fs = ImageFont.truetype(INTER + 'Inter-Bold.otf', SUB_SIZE)
    title = draw_center('NO MERCY', ft, 441, TITLE_BASE, 255)
    sh = cv2.GaussianBlur(np.roll(title, int(4 * K), axis=0), (0, 0), 6 * K) * 0.55
    bg *= (1 - sh[..., None])
    bg = bg * (1 - title[..., None]) + 255.0 * title[..., None]
    # subtitle: white part + gold part
    d0 = ImageDraw.Draw(Image.new('L', (1, 1)))
    tw1 = d0.textlength('KEEP YOUR EYES ON ', font=fs)
    tw2 = d0.textlength('GOLD', font=fs)
    left = (441 + 45.6) * K - (tw1 + tw2) / 2
    lay1 = Image.new('L', (W, H), 0)
    ImageDraw.Draw(lay1).text((left, SUB_BASE * K), 'KEEP YOUR EYES ON ', font=fs, fill=255, anchor='ls')
    lay2 = Image.new('L', (W, H), 0)
    ImageDraw.Draw(lay2).text((left + tw1, SUB_BASE * K), 'GOLD', font=fs, fill=255, anchor='ls')
    a1 = np.asarray(lay1, np.float32) / 255
    a2 = np.asarray(lay2, np.float32) / 255
    sh = cv2.GaussianBlur(np.roll(np.maximum(a1, a2), int(3 * K), axis=0), (0, 0), 4 * K) * 0.5
    bg *= (1 - sh[..., None])
    bg = bg * (1 - a1[..., None]) + 255.0 * a1[..., None]
    gold = np.array([246, 187, 60], np.float32)
    bg = bg * (1 - a2[..., None]) + gold * a2[..., None]
    bg = np.clip(bg, 0, 255)

    # digits
    fd = ImageFont.truetype(INTER + 'Inter-Black.otf', DIGIT_SIZE)
    digits = {}
    for ch in '321':
        a = draw_center(ch, fd, 441, DIGIT_BASE, 255)
        s = cv2.GaussianBlur(np.roll(a, int(5 * K), axis=0), (0, 0), 7 * K) * 0.6
        digits[ch] = (a, s)

    cup_pm, cup_al, cox, coy, CS = build_cup()
    sh_al, sox, soy, SS = build_shadow()
    ball_rgb, ball_a = build_ball()
    glow_a = build_glow()

    # ---- puzzle logic
    ball = rnd.randrange(12)                  # cup id that hides the ball (initial cell = id)
    NB = [[] for _ in range(12)]
    for a in range(12):
        for b in range(12):
            if a != b and max(abs(a // 3 - b // 3), abs(a % 3 - b % 3)) == 1:
                NB[a].append(b)
    cells = list(range(12))                   # cells[cup] = cell
    cell_cup = list(range(12))
    swaps = []
    states = [list(cells)]
    used = set()
    for k in range(5):
        if k in (0, 2, 4):
            a = cells[ball]
        else:
            a = rnd.randrange(12)
        b = rnd.choice(NB[a])
        for _ in range(50):                   # never repeat a cell pair (identical cups -> identical frames)
            if (min(a, b), max(a, b)) not in used:
                break
            if k not in (0, 2, 4):
                a = rnd.randrange(12)
            b = rnd.choice(NB[a])
        used.add((min(a, b), max(a, b)))
        ca, cb = cell_cup[a], cell_cup[b]
        swaps.append((ca, cb, a, b))
        cells[ca], cells[cb] = b, a
        cell_cup[a], cell_cup[b] = cb, ca
        states.append(list(cells))
    spin_k = rnd.choice([2, 3, 4, 6, 7, 8])
    final = list(cells)
    for cup in range(12):
        c = cells[cup]
        if c in CELL_SLOT:
            final[cup] = RING_CELLS[(CELL_SLOT[c] + spin_k) % 10]
    answer = str(final[ball] + 1)
    # independent trace of the ball: follow the swaps cell by cell, then the ring spin
    pos = ball
    for (ca, cb, a, b) in swaps:
        pos = b if pos == a else (a if pos == b else pos)
    if pos in CELL_SLOT:
        pos = RING_CELLS[(CELL_SLOT[pos] + spin_k) % 10]
    assert pos == final[ball], 'ball trace mismatch'

    # ---- timeline (seconds) -- contiguous phases, no holds (every frame moves; no duplicate frames)
    T_LOW0, T_LOW1 = 0.9, 1.35
    DIGITS = [(1.35, 1.83, '3'), (1.83, 2.18, '2'), (2.18, 2.45, '1')]
    SW0, SW_GAP, SW_D = 2.45, 0.30, 0.30
    T_RING0, T_RING_D = SW0 + 5 * SW_GAP, 0.45
    T_SPIN0, T_SPIN_D = T_RING0 + T_RING_D, 1.0 + 0.25 / FPS   # quarter-frame offset: no frame repeats the start-of-spin ring
    T_BACK0 = T_SPIN0 + T_SPIN_D
    T_END = round((T_BACK0 + 0.5) * FPS) / FPS          # last cup settles exactly on a frame
    T_BACK_D = T_END - T_BACK0
    T_UP0, T_UP_D = -1.0 / FPS, 0.40     # loop opening: gold cup rises out of the settled grid

    def cell_xy(c):
        return CELL[c]

    def cup_state(cup, t):
        """returns (x, y_ground, lift)"""
        if cup == ball:
            lift = 1.0 - smooth((t - T_LOW0) / (T_LOW1 - T_LOW0))
            if t < T_LOW0:
                lift = ease_out((t - T_UP0) / T_UP_D)
        else:
            lift = 0.0
        # swaps
        k_done = 0
        for k in range(5):
            if t >= SW0 + k * SW_GAP + SW_D:
                k_done = k + 1
        cell = states[k_done][cup]
        x, y = cell_xy(cell)
        if k_done < 5 and t >= SW0 + k_done * SW_GAP and t < SW0 + k_done * SW_GAP + SW_D:
            ca, cb, a, b = swaps[k_done]
            if cup in (ca, cb):
                s = smooth((t - (SW0 + k_done * SW_GAP)) / SW_D)
                src = cell_xy(a if cup == ca else b)
                dst = cell_xy(b if cup == ca else a)
                dx, dy = dst[0] - src[0], dst[1] - src[1]
                dist = math.hypot(dx, dy)
                nx, ny = dy / dist, -dx / dist
                sgn = 1.0 if cup == ca else -1.0
                # the cup moving 'forward' arcs one way, the other arcs the opposite way
                if (dx, dy) < (0, 0):
                    pass
                amp = 0.30 * dist * math.sin(math.pi * s)
                # make the arcing direction consistent: A (first cup) always passes on the upper/right side
                x = src[0] + dx * s + nx * amp
                y = src[1] + dy * s + ny * amp
        # ring phases
        if t >= T_RING0:
            c = states[5][cup]
            if c in CELL_SLOT:
                slot = CELL_SLOT[c]
                ang0 = RING_A0 + RING_STEP * slot
                cx0, cy0 = cell_xy(c)
                if t < T_RING0 + T_RING_D:
                    u = (t - T_RING0) / T_RING_D
                    f = 0.8 * ease_out(u) + 0.2 * u
                    rx, ry = ring_pos(ang0)
                    x, y = cx0 + (rx - cx0) * f, cy0 + (ry - cy0) * f
                elif t < T_BACK0:
                    u = (t - T_SPIN0) / T_SPIN_D
                    f = 0.8 * smooth(u) + 0.2 * u
                    x, y = ring_pos(ang0 + RING_STEP * spin_k * f)
                else:
                    u = min(1.0, (t - T_BACK0) / T_BACK_D)
                    f = 0.8 * smooth(u) + 0.2 * u
                    rx, ry = ring_pos(ang0 + RING_STEP * spin_k)
                    fx, fy = cell_xy(final[cup])
                    x, y = rx + (fx - rx) * f, ry + (fy - ry) * f
            else:
                x, y = cell_xy(c)
        return x, y, lift

    # ---- audio
    ev = [('ding', 0.05), ('lower', T_LOW0 + 0.05), ('land', T_LOW1)]
    for (a, b, ch) in DIGITS:
        ev.append(('tick', a))
    for k in range(5):
        ev.append(('swap', SW0 + k * SW_GAP))
    ev += [('ring', T_RING0), ('spin', T_SPIN0), ('back', T_BACK0, T_BACK_D)]
    nfr = NFR_OVERRIDE or (int(round(T_END * FPS)) + 1)   # last frame = the frame on which the last cup settles
    pcm = synth_audio(ev, nfr * 44100 // FPS, seed=seed)
    tmp = tempfile.mkdtemp()
    wav = os.path.join(tmp, 'a.wav')
    with wave.open(wav, 'wb') as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(44100); wf.writeframes(pcm.tobytes())

    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
           '-i', wav, '-c:v', 'libx264', '-preset', 'medium', '-profile:v', 'high', '-crf', '16', '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-c:a', 'aac', '-b:a', '192k', '-ar', '44100', '-ac', '2',
           '-shortest', '-movflags', '+faststart', out]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    bgf = bg
    LAST_HASHES.clear()
    for fi in range(nfr):
        t = fi / FPS
        frame = bgf.copy()
        sts = [(cup,) + cup_state(cup, t) for cup in range(12)]
        order = sorted(sts, key=lambda s: s[2])
        # ground shadows
        for cup, x, y, lift in order:
            wbs = wb_of(y)
            sc = wbs * K / CS * (1 + 0.25 * lift)
            px, py = R(x, y)
            p, a, nw, nh = blit_pm(None, np.zeros((1, 1, 3), np.float32), sh_al, 0, 0, sc)
            a = a * (0.62 - 0.22 * lift)
            ox_, oy_ = int(round(px - sox * sc)), int(round(py - soy * sc))
            comp(frame, np.zeros((nh, nw, 3), np.float32), a, ox_, oy_)
        for cup, x, y, lift in order:
            wbs = wb_of(y)
            px, py = R(x, y)
            gs = wbs * K / CS
            if cup == ball and lift > 0.02:
                # glow + ball
                pulse = 0.78 + 0.22 * math.sin(2 * math.pi * t / 0.85)
                gsz = wbs * K * 1.9
                gx, gy = px, py + 0.5 * wbs * K
                ga = cv2.resize(glow_a, (int(gsz), int(gsz)), interpolation=cv2.INTER_LINEAR) * (pulse * min(1.0, lift * 1.3))
                col = np.zeros((ga.shape[0], ga.shape[1], 3), np.float32); col[...] = (255, 165, 25)
                comp(frame, col * ga[..., None], ga, int(gx - gsz / 2), int(gy - gsz / 2))
            if cup == ball:
                bsz = int(round(0.40 * wbs * K))
                bs = cv2.resize(ball_rgb, (bsz, bsz), interpolation=cv2.INTER_AREA)
                ba = cv2.resize(ball_a, (bsz, bsz), interpolation=cv2.INTER_AREA)
                bx, by = px, py + 0.50 * wbs * K
                comp(frame, bs * ba[..., None], ba, int(round(bx - bsz / 2)), int(round(by - bsz / 2)))
            sc = gs * (1 + 0.06 * lift)
            lift_px = lift * 71.0 * (wbs / 133.0) * K
            p, a, nw, nh = blit_pm(None, cup_pm, cup_al, 0, 0, sc)
            comp(frame, p, a, int(round(px - cox * sc)), int(round(py - lift_px - coy * sc)))
        # countdown digit
        for (a0, a1, ch) in DIGITS:
            if a0 <= t < a1:
                s = t - a0
                # pop in, then keep settling 1.10 -> 1.0 over the whole display time (no frozen frames)
                scl = 0.55 + 0.55 * ease_out(s / 0.10) if s < 0.10 else (1.10 - 0.10 * (s - 0.10) / (a1 - a0 - 0.10))
                al, shd = digits[ch]
                if abs(scl - 1) > 0.01:
                    M = cv2.getRotationMatrix2D((540.0, DIGIT_CY * K), 0, scl)
                    al = cv2.warpAffine(al, M, (W, H), flags=cv2.INTER_LINEAR)
                    shd = cv2.warpAffine(shd, M, (W, H), flags=cv2.INTER_LINEAR)
                op = min(1.0, s / 0.06)
                frame *= (1 - shd[..., None] * op)
                frame = frame * (1 - al[..., None] * op) + 255.0 * al[..., None] * op
        fb = np.clip(frame, 0, 255).astype(np.uint8).tobytes()
        LAST_HASHES.append(hashlib.md5(fb).hexdigest())
        pr.stdin.write(fb)
    pr.stdin.close()
    pr.wait()
    return answer


NFR_OVERRIDE = None   # debug only
TITLE_SIZE = 106
TITLE_BASE = 303
SUB_SIZE = 44
SUB_BASE = 376
DIGIT_SIZE = 162
DIGIT_BASE = 1550
DIGIT_CY = 1495

if __name__ == '__main__':
    import sys
    print(render(3, sys.argv[1] if len(sys.argv) > 1 else '/tmp/refs/cups_nomercy_sample.mp4', 5))
