"""Exact copy of the 'Wait for the third bounce' ring-disc reference (9.47 s, no loop, no puzzle -> answer '-').
render(num, out, seed, L=None) -> '-'
Orthographic 3D look (as in the reference): concentric dotted rings, per-ring bouncing, floor shadow, light switches on at bounce 2."""
import numpy as np, cv2, subprocess, wave, os, tempfile

W, H_, FPS = 1080, 1920, 30
NF = 284                      # 9.4667 s
K = 1 / 0.903                 # screen -> reel scale
def PX(sx): return (sx + 45.6) * K
def PY(sy): return sy * K

# ---- geometry (screen coordinates of the reference, 884x1920) ----
CX = 442.0; FLOOR_Y = 1306.0          # ring centre y when a ring sits on the floor
RAT = 0.487                           # ground-plane squash (view elevation)
NR = 30; DR = 12.53                   # rings i=0..30, radial spacing (each ring = 2 touching bead rows)
APEX = 647.0
OR_CX, OR_CY, OR_A, OR_B = 442.0, 1312.0, 401.0, 187.0   # orange disc top surface
LIGHT_DX, LIGHT_DY = 0.53, 0.14       # shadow offset per unit height

def ring_height(u, f, damp=True):
    """height (screen px) above floor of rings u (array 0..1) at frame f (30fps float)."""
    u = np.asarray(u, float)
    lp = _G.get('loop')
    if lp is not None and f >= lp[0]:
        return np.full_like(u, launch_h(f, lp))
    if f <= 40:
        t = f / 30.0
        y = 677 + 148 * t + 0.5 * 485 * t * t
        return np.full_like(u, max(0.0, FLOOR_Y - y))
    if f <= 88:
        return np.full_like(u, APEX * (1 - ((f - 64) / 24.0) ** 2))
    if f <= 112:
        return np.full_like(u, APEX * (1 - ((f - 112) / 24.0) ** 2))
    c3, r, P = ring_params(u)
    out = np.empty_like(u)
    fall = f < c3
    out[fall] = APEX * (1 - ((f - 112) / (c3[fall] - 112)) ** 2)
    rest = (~fall) & (f < r)
    out[rest] = 0.0
    for idx in np.nonzero(f >= r)[0]:
        out[idx] = bounce_h(r[idx], P[idx], f, damp)
    return np.maximum(out, 0)

# ---- ending: after the original (cut-off) section the bounces lose energy and every ring comes to rest ----
T_CUT = 284          # original length in frames; everything before is untouched
QH = 0.22            # height ratio per bounce after the cut (period ratio sqrt(QH))
AMIN = 4.0           # bounces smaller than this (px) count as 'at rest'

def ring_params(u):
    u = np.asarray(u, float)
    c3 = 112 + 12.4 / np.sqrt(1 - 0.733 * u)
    return c3, c3 + 15 * u * (1 - u), 36 + 12 * u

def damped_chain(r, P):
    """list of (start, period, amp) for the damped bounces after the cut, and the settle frame"""
    j0 = int(np.ceil((T_CUT - r) / P))
    s = r + j0 * P
    ch = []
    a, p = APEX * QH, P * np.sqrt(QH)
    while a >= AMIN:
        ch.append((s, p, a))
        s += p; a *= QH; p *= np.sqrt(QH)
    return ch, s

def bounce_h(r, P, f, damp=True):
    d = f - r
    j = int(np.floor(d / P))
    s = r + j * P
    if s < T_CUT or not damp:
        ph = d - j * P
        return APEX * (1 - ((ph - P / 2) / (P / 2)) ** 2)
    ch, end = damped_chain(r, P)
    for (s0, p, a) in ch:
        if s0 <= f < s0 + p:
            return a * (1 - ((f - s0 - p / 2) / (p / 2)) ** 2)
    return 0.0

# ---- loop: the moment the last ring comes to rest the whole disc springs back up as one piece and falls
# into the opening pose (height and downward speed of frame 0), so the last frame flows straight into frame 0 ----
H0 = FLOOR_Y - 677.0          # height at frame 0
V0 = 148.0 / FPS              # downward speed at frame 0 (px/frame)
LAUNCH = 26                   # frames from the last landing to the wrap

def loop_params():
    ls = settle_frame()
    n = int(np.ceil(ls)) + LAUNCH
    D = n - ls
    lo, hi = 0.01, 50.0       # gravity (px/frame^2) so that rise + fall-to-H0 lasts exactly D frames
    for _ in range(200):
        g = 0.5 * (lo + hi)
        ha = H0 + V0 * V0 / (2 * g)
        if np.sqrt(2 * ha / g) + V0 / g > D: lo = g
        else: hi = g
    ha = H0 + V0 * V0 / (2 * g)
    return ls, n, g, ha

def launch_h(f, lp):
    ls, n, g, ha = lp
    tr = np.sqrt(2 * ha / g)
    return max(0.0, ha - 0.5 * g * (f - ls - tr) ** 2)

def settle_frame():
    return max(damped_chain(ring_params(i / NR)[1], ring_params(i / NR)[2])[1] for i in range(NR + 1))

# ---- static layers ----
def _ellipse_mask(cx, cy, a, b, ss=3):
    m = np.zeros((H_ * ss // 4, W * ss // 4), np.uint8)  # not used
    return m

def build_static():
    S = {}
    y0, y1 = 1200, 1760
    S['roi'] = (y0, y1)
    ss = 4
    def emask(cx, cy, a, b):
        m = np.zeros(((y1 - y0) * ss, W * ss), np.uint8)
        cv2.ellipse(m, (int(round(PX(cx) * ss)), int(round((PY(cy) - y0) * ss))),
                    (int(round(a * K * ss)), int(round(b * K * ss))), 0, 0, 360, 255, -1, cv2.LINE_8)
        return cv2.resize(m, (W, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    top = emask(OR_CX, OR_CY, OR_A, OR_B)
    inner = emask(OR_CX, OR_CY, OR_A - 3.2, OR_B - 3.2)
    side = emask(OR_CX, OR_CY + 14, OR_A, OR_B)
    S['top'], S['rim'], S['side'] = top, np.clip(top - inner, 0, 1), np.clip(side - top, 0, 1)
    S['top_in'] = inner
    # soft dark glow below the slab
    glow = cv2.GaussianBlur(emask(OR_CX, OR_CY + 22, OR_A + 2, OR_B + 2), (0, 0), 9)
    S['glow'] = np.clip(glow - top - side, 0, 1)
    return S

def unit_dots():
    """dots: each ring i is two touching bead rows (R-2.9, R+2.9)"""
    ang, ridx, rad = [], [], []
    for i in range(NR + 1):
        R = DR * i
        if i == 0:
            ang.append(np.zeros(1)); ridx.append(np.zeros(1, int)); rad.append(np.zeros(1)); continue
        for dr in (-2.9, 2.9):
            Rk = R + dr
            n = int(round(2 * np.pi * Rk / 5.6))
            th = np.arange(n) * 2 * np.pi / n
            ang.append(th); ridx.append(np.full(n, i)); rad.append(np.full(n, Rk))
    return np.concatenate(ang), np.concatenate(ridx), np.concatenate(rad)

def lerp(a, b, t):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return a + (b - a) * np.asarray(t)[..., None] if np.ndim(t) else a + (b - a) * t

def title_layer():
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (W, 420), (0, 0, 0))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 56)
    txt = 'Wait for the third bounce'
    bb = d.textbbox((0, 0), txt, font=f)
    tw = bb[2] - bb[0]
    sc_font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 57)
    bb = d.textbbox((0, 0), txt, font=sc_font)
    x = (W - (bb[2] - bb[0])) / 2 - bb[0] + 0.5
    # ink top (ascender) at reel y=200.4
    y = 200.4 - bb[1]
    d.text((x, y), txt, font=sc_font, fill=(246, 246, 248))
    return np.array(im)

def draw_indicators(img, n_on):
    ss = 8
    cy = PY(301.5); r = 22 * K
    for k, sx in enumerate((371.5, 442.0, 513.0)):
        cx = PX(sx)
        on = k < n_on
        fill = (14, 161, 236) if on else (88, 85, 94)
        edge = (150, 205, 245) if on else (128, 125, 131)
        cv2.circle(img, (int(cx * ss), int(cy * ss)), int(r * ss), edge, -1, cv2.LINE_AA, 3)
        cv2.circle(img, (int(cx * ss), int(cy * ss)), int((r - 2.4) * ss), fill, -1, cv2.LINE_AA, 3)
        hl = (230, 245, 255) if on else (150, 148, 156)
        cv2.ellipse(img, (int((cx - r * 0.38) * ss), int((cy - r * 0.55) * ss)), (int(r * 0.2 * ss), int(r * 0.11 * ss)),
                    -30, 0, 360, hl, -1, cv2.LINE_AA, 3)

def synth_audio(SR=44100, dur=NF / FPS, ending=False, launch=None):
    n = int(dur * SR + SR * 0.2)
    y = np.zeros(n)
    def blip(t0, f, amp, tau=0.013):
        i0 = int(t0 * SR); m = int(0.12 * SR)
        if i0 + m > n: m = n - i0
        if m <= 0: return
        t = np.arange(m) / SR
        env = np.exp(-t / tau) * np.minimum(1, t / 0.0012)
        y[i0:i0 + m] += amp * env * np.sin(2 * np.pi * f * t)
    blip(40 / 30, 392, 0.95, 0.016)
    blip(88 / 30, 392, 0.95, 0.016)
    # ring contacts after the third bounce: one blip per ring, pitch falls with ring size (882 -> 193 Hz)
    for i in range(0, NR + 1, 2):
        u = i / NR
        f = 882 * (193 / 882) ** u
        f = 440 * 2 ** (np.round(12 * np.log2(f / 440) / 2) * 2 / 12)
        c3 = 112 + 12.4 / np.sqrt(1 - 0.733 * u); r = c3 + 15 * u * (1 - u); P = 36 + 12 * u
        blip(c3 / FPS, f, 0.9)
        k = 1
        while True:
            tf = (r + k * P) / FPS
            if tf > min(dur, NF / FPS) + 0.05: break
            blip(tf, f, 0.9)
            k += 1
        if ending:
            # the damped landings after the cut: quieter as the bounces shrink
            ch, _ = damped_chain(r, P)
            land = [(c[0] + c[1], c[2]) for c in ch]
            for tl, am in land:
                if tl / FPS > NF / FPS + 0.05 - 0.0 and tl / FPS < dur:
                    blip(tl / FPS, f, 0.9 * (am / APEX) ** 0.2)
    if launch is not None:
        # the kick that springs the whole disc back up (same voice as the disc's first landings)
        blip(launch / FPS, 392, 0.95, 0.016)
    y = y[:int(round(dur * SR))]
    y = np.tanh(y * 1.0) * 0.95
    # declick both ends (2 ms) so the loop seam is clean; both ends are silent anyway
    k = int(0.002 * SR); r = np.linspace(0, 1, k)
    y[:k] *= r; y[-k:] *= r[::-1]
    return y, SR

_G = {}

def _setup():
    G = _G
    G['S'] = build_static()
    ang, ridx, rad = unit_dots()
    uu = ridx / NR
    G['ridx'] = ridx; G['Rr'] = rad
    face = np.clip(lerp((160, 230, 224), (24, 132, 196), np.minimum(1, uu * 1.5) ** 0.9), 0, 255)
    G['face'] = [tuple(int(v) for v in c) for c in face]
    G['rimc'] = [tuple(int(v * 0.36) for v in c) for c in face]
    hi = np.clip(lerp((240, 255, 255), (125, 228, 255), uu), 0, 255)
    G['hi'] = [tuple(int(v) for v in c) for c in hi]
    G['cos'], G['sin'] = np.cos(ang), np.sin(ang)
    static = np.zeros((H_, W, 3), np.uint8)
    static[:420] = title_layer()
    G['static'] = static

def frame_core(f, damp=True):
    G = _G; S = G['S']
    y0, y1 = S['roi']
    ridx, Rr = G['ridx'], G['Rr']
    dim_top, lit_top = np.array((69, 30, 15.)), np.array((255, 132, 75.))
    dim_rim, lit_rim = np.array((120, 60, 40.)), np.array((255, 205, 155.))
    dim_side, lit_side = np.array((40, 16, 8.)), np.array((112, 48, 20.))
    dim_sh, lit_sh = np.array((0.72, 0.60, 0.53)), np.array((0.80, 0.76, 0.80))
    ss = 16
    img = G['static'].copy()
    lit = float(np.clip((f - 87) / 2.5, 0, 1))
    lp = _G.get('loop')
    if lp is not None and f >= lp[0]:
        lit = float(np.clip(1 - (f - lp[0]) / 2.5, 0, 1))      # light switches off as the disc springs up
    top_c = dim_top + (lit_top - dim_top) * lit
    rim_c = dim_rim + (lit_rim - dim_rim) * lit
    side_c = dim_side + (lit_side - dim_side) * lit
    shf = dim_sh + (lit_sh - dim_sh) * lit
    h = ring_height(np.arange(NR + 1) / NR, f, damp)
    sss = 4
    smb = np.zeros(((y1 - y0), W), np.uint8)
    for i in range(1, NR + 1):
        R = DR * i
        cxs = PX(OR_CX + LIGHT_DX * h[i]); cys = PY(OR_CY + LIGHT_DY * h[i]) - y0
        cv2.ellipse(smb, (int(cxs * sss), int(cys * sss)), (int(R * K * sss), int(R * RAT * K * sss)), 0, 0, 360, 255,
                    int(4.2 * K), cv2.LINE_AA, 2)
    shadow = cv2.GaussianBlur(smb, (0, 0), 1.0).astype(np.float32) / 255
    shadow *= S['top_in']
    surf = np.empty((y1 - y0, W, 3), np.float32); surf[:] = top_c
    surf *= (1 - shadow[..., None] * (1 - shf))
    roi = surf * S['top_in'][..., None] + rim_c * S['rim'][..., None] + side_c * S['side'][..., None]
    roi_img = img[y0:y1].astype(np.float32)
    alpha = np.clip(S['top'] + S['side'], 0, 1)[..., None]
    img[y0:y1] = np.clip(roi * alpha + roi_img * (1 - alpha) + np.array((22, 9, 4.)) * (S['glow'][..., None] * lit), 0, 255).astype(np.uint8)
    # dots
    hy = h[ridx]
    gy = RAT * Rr * G['sin']
    xs = (PX(CX + Rr * G['cos']) * ss).astype(np.int32)
    ys = (PY(FLOOR_Y - hy + gy) * ss).astype(np.int32)
    order = np.argsort(gy, kind='stable')
    xl = xs[order].tolist(); yl = ys[order].tolist()
    face = G['face']; rimc = G['rimc']; hi = G['hi']
    oi = order.tolist()
    rA = int(2.8 * ss); rB = int(2.3 * ss); rC = int(1.0 * ss)
    circ = cv2.circle; AA = cv2.LINE_AA
    for k in range(len(oi)):
        j = oi[k]; cx = xl[k]; cy = yl[k]
        circ(img, (cx, cy), rA, rimc[j], -1, AA, 4)
        circ(img, (cx - 4, cy - 5), rB, face[j], -1, AA, 4)
        circ(img, (cx - 12, cy - 14), rC, hi[j], -1, AA, 4)
    n_on = 0 + (f >= 40) + (f >= 88) + (f >= 125)
    if lp is not None and f >= lp[0]:
        n_on = 0                                                # counters reset for the next loop
    draw_indicators(img, n_on)
    return img

def frame_bytes(f):
    return frame_core(f).tobytes()

def render(num, out, seed, L=None, ending=True):
    import multiprocessing as mp
    _setup()
    nf = NF
    _G['loop'] = None
    if ending:
        # play until the last ring comes to rest, then the disc springs straight back into the opening pose (seamless loop)
        _G['loop'] = loop_params()
        nf = _G['loop'][1]
    tmp = tempfile.mkdtemp()
    wavp = os.path.join(tmp, 'a.wav')
    au, SR = synth_audio(dur=nf / FPS, ending=ending, launch=_G['loop'][0] if ending else None)
    with wave.open(wavp, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(au, -1, 1) * 32767).astype(np.int16).tobytes())
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H_}', '-r', str(FPS), '-i', '-',
           '-i', wavp, '-c:v', 'libx264', '-preset', 'fast', '-crf', '16', '-profile:v', 'high', '-pix_fmt', 'yuv420p',
           '-c:a', 'aac', '-b:a', '192k', '-ar', '44100', '-ac', '2', '-t', f'{nf / FPS:.4f}', '-movflags', '+faststart', out]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        ctx = mp.get_context('fork')
        with ctx.Pool(2) as pool:
            for b in pool.imap(frame_bytes, range(nf), chunksize=2):
                pr.stdin.write(b)
    except Exception:
        for f in range(nf):
            pr.stdin.write(frame_bytes(f))
    pr.stdin.close(); pr.wait()
    return '-'

if __name__ == '__main__':
    import sys, time
    t = time.time()
    print(render(3, sys.argv[1] if len(sys.argv) > 1 else '/tmp/refs/rings_sample.mp4', 5), time.time() - t)
