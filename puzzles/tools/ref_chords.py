"""Exact copy of the 'ellipse string-art' reference (focus-to-focus bouncing balls drawing rainbow chords).

Mechanics measured from the reference recording:
 * cyan glowing ellipse; its two foci carry a small gold ring marker.
 * every 1.5 s all balls sit on one focus at once (big white flash), the count doubles (1,2,4,...,64) and the balls
   are re-emitted from that focus at evenly spread angles; ball/line colour = hue of the emission angle.
 * a ball flies focus -> wall -> other focus (ellipse reflection property), leaving a permanent thin line.
render(num, out, seed, L=None) -> "-"   (seamless loop, 10.133 s: ends right after the final landing)
"""
import numpy as np, cv2, math, colorsys, subprocess, wave, os, tempfile

W, H, FPS = 1080, 1920, 30
CX, CY = 540.0, 960.0
A, B = 412.0, 601.0
C = math.sqrt(B * B - A * A)
FOC = [(CX, CY - C), (CX, CY + C)]        # 0 = top, 1 = bottom
HOP = 1.5
T0 = -0.65                                # video-time of hop 0 (top focus)
T_END = 9.85                              # all 64 balls reach the far focus together: final flash, pattern complete
NFR = 304                                 # 10.133 s: ends ~0.28 s after the final landing (flash reads, then seam)
LEN = NFR / FPS
SEAM0 = T_END + 0.03                      # loop dissolve starts right after the flash peak and runs to the last frame
SR = 48000                                # 10.1333 s * 48000 = 486400 samples = exactly 475 AAC frames
HT = [-2.15] + [0.85 + HOP * (k - 1) for k in range(1, 8)]   # video-time of hop k (hop 0: slow first ball, 3 s flight)
DUR = lambda k: 3.0 if k == 0 else HOP
BG = (7, 2, 1)                            # BGR


def hsl(h, s, l):
    r, g, b = colorsys.hls_to_rgb((h % 360) / 360.0, l, s)
    return np.array([b, g, r]) * 255.0


def ray_wall(p, d):
    x, y = p[0] - CX, p[1] - CY
    a = (d[0] / A) ** 2 + (d[1] / B) ** 2
    b = 2 * (x * d[0] / A ** 2 + y * d[1] / B ** 2)
    c = (x / A) ** 2 + (y / B) ** 2 - 1
    t = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
    return (p[0] + d[0] * t, p[1] + d[1] * t)


def build(seed):
    rng = np.random.RandomState(seed)
    balls = []
    off = rng.uniform(-10, 10)
    bases = [65 + off, 82 + off, 25 + off]
    for k in range(7):
        n = 2 ** k
        f = k % 2
        base = bases[k] if k < 3 else rng.uniform(0, 360.0 / n)
        for i in range(n):
            ang = base + 360.0 * i / n + (rng.uniform(-0.1, 0.1) * 360.0 / n if k > 0 else 0)
            d = (math.cos(math.radians(ang)), math.sin(math.radians(ang)))
            F = FOC[f]
            Wp = ray_wall(F, d)
            L1 = math.hypot(Wp[0] - F[0], Wp[1] - F[1])
            balls.append(dict(k=k, h=HT[k] - (0.04 if k else 0.0), dur=DUR(k), v=2 * B / DUR(k), F=F, F2=FOC[1 - f], Wp=Wp, L1=L1, hue=ang % 360, i=i, n=n))
    # wall flashes
    for bl in balls:
        Wp = bl['Wp']
        near_vertex = abs(Wp[0] - CX) < 150 and (abs(Wp[1] - (CY - B)) < 60 or abs(Wp[1] - (CY + B)) < 60)
        bl['flash'] = bool(near_vertex and bl['n'] >= 8)
    for k, idx in ((1, 1), (3, 3), (4, 5)):
        for bl in balls:
            if bl['k'] == k and bl['i'] == idx:
                bl['flash'] = True
    for bl in balls:
        bl['tw'] = bl['h'] + bl['L1'] / bl['v']
    return balls


def pos(bl, t):
    s = (t - bl['h']) * bl['v']
    if s < 0:
        return None
    if s <= bl['L1']:
        u = s / bl['L1']
        return (bl['F'][0] + (bl['Wp'][0] - bl['F'][0]) * u, bl['F'][1] + (bl['Wp'][1] - bl['F'][1]) * u)
    L2 = 2 * B - bl['L1']
    u = min(1.0, (s - bl['L1']) / L2)
    return (bl['Wp'][0] + (bl['F2'][0] - bl['Wp'][0]) * u, bl['Wp'][1] + (bl['F2'][1] - bl['Wp'][1]) * u)


def gl(sig, size=None):
    size = size or int(sig * 5) | 1
    r = size // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return np.exp(-(x * x + y * y) / (2 * sig * sig)).astype(np.float32)


SP = {}


def sprite(name, fn):
    if name not in SP:
        SP[name] = fn()
    return SP[name]


def add_sprite(dst, sp, cx, cy, col, amp):
    r = sp.shape[0] // 2
    x0, y0 = int(round(cx)) - r, int(round(cy)) - r
    x1, y1 = x0 + sp.shape[1], y0 + sp.shape[0]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    ex, ey = min(W, x1), min(H, y1)
    if ex <= max(x0, 0) or ey <= max(y0, 0):
        return
    s = sp[sy0:sy0 + (ey - max(y0, 0)), sx0:sx0 + (ex - max(x0, 0))]
    roi = dst[max(y0, 0):ey, max(x0, 0):ex]
    add = s[:, :, None] * (np.asarray(col, np.float32)[None, None, :] * amp)
    roi[:] = np.minimum(255, roi.astype(np.float32) + add).astype(np.uint8)


def line(img, p, q, col, th=2):
    cv2.line(img, (int(p[0] * 16), int(p[1] * 16)), (int(q[0] * 16), int(q[1] * 16)),
             tuple(int(c) for c in col), th, cv2.LINE_AA, 4)


def base_layer():
    img = np.zeros((H, W, 3), np.float32)
    img[:] = BG
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (int(CX * 16), int(CY * 16)), (int(A * 16), int(B * 16)), 0, 0, 360, 255, 9, cv2.LINE_AA, 4)
    mf = m.astype(np.float32) / 255
    g1 = cv2.GaussianBlur(mf, (0, 0), 7)
    g2 = cv2.GaussianBlur(mf, (0, 0), 20)
    glow = g1[:, :, None] * np.array([100, 75, 40], np.float32) + g2[:, :, None] * np.array([34, 22, 10], np.float32)
    img += glow
    for f in FOC:
        pass
    ghost = np.zeros((H, W), np.float32)
    for f in FOC:
        cv2.circle(ghost, (int(f[0]), int(f[1])), 6, 1.0, -1)
    gg = cv2.GaussianBlur(ghost, (0, 0), 20)
    img += gg[:, :, None] * np.array([6, 34, 60], np.float32) * 2.2
    img = np.minimum(255, img).astype(np.uint8)
    stroke = np.zeros_like(img)
    stroke[:] = (252, 248, 193)
    mk = (mf[:, :, None])
    return img, stroke, mk


def hop_audio(L, balls, flashes, seed):
    # synthesised on an extended timeline [-PRE, L): the part before 0 is the opening sound "already playing",
    # crossfaded into the tail so the end flows sample-continuously into sample 0 of the file (seamless loop).
    PRE = L - SEAM0
    npre = int(round(PRE * SR))
    nL = int(round(L * SR))
    n = npre + nL
    t = np.arange(n) / SR - npre / SR
    rng = np.random.RandomState(seed + 7)
    out = np.zeros(n)
    N = lambda m: 440.0 * 2 ** ((m - 69) / 12)
    # chord per hop (measured: Em-ish, C/G, D, D/G, Em-ish, C/G ...)
    chords = {
        0: [48, 55, 59, 62, 64],       # pad before first hop  (C3 G3 B3 D4 E4)
        1: [59, 64, 71, 52, 40],       # B4/E5/B5 + E3 + E2
        2: [55, 60, 67, 48, 36],       # G4 C5 G5
        3: [62, 69, 57, 50, 38],       # D5 A5 A4
        4: [62, 67, 55, 50, 43],       # D5 G5
        5: [59, 64, 71, 52, 40],
        6: [55, 60, 67, 48, 36],
        7: [64, 71, 76, 59, 52, 40],   # final resolution: open Em, rings out
    }
    hops = HT[:8]
    for k in range(8):
        t0 = hops[k]
        t1 = hops[k + 1] if k < 7 else L + 1.0
        i0 = max(0, int(round((t0 + PRE) * SR)))
        i1 = min(n, int((t1 + 0.35 + PRE) * SR))
        if i1 <= i0:
            continue
        tt = t[i0:i1] - t0
        notes = chords[k]
        seg = np.zeros(i1 - i0)
        atk = np.clip(tt / 0.006, 0, 1) if k > 0 else np.clip(tt / 0.4, 0, 1)
        for j, m in enumerate(notes):
            f = N(m)
            hi = m >= 59
            if hi:      # bell/pluck-organ lead notes
                dec = np.exp(-np.maximum(tt, 0) / (1.6 if k == 7 else 0.55))
                w = np.sin(2 * math.pi * f * tt) + 0.35 * np.sin(2 * math.pi * 2 * f * tt) + 0.12 * np.sin(2 * math.pi * 3 * f * tt)
                seg += w * dec * (0.34 if j == 0 else 0.26) * (0.8 if k == 7 else 1)
            else:       # soft sustained pad / bass
                w = np.sin(2 * math.pi * f * tt) + 0.5 * np.sin(2 * math.pi * 2 * f * tt) + 0.25 * np.sin(2 * math.pi * 3 * f * tt)
                w += 0.5 * np.sin(2 * math.pi * f * 1.004 * tt)
                seg += w * (0.9 if k > 0 else 0.55) * 0.07 * (1 if m > 45 else 1.6)
        # hold to next hop then fade across the boundary
        endt = (t1 - t0)
        rel = np.clip(1 - np.maximum(tt - endt, 0) / 0.35, 0, 1)
        fade_in = atk
        # skip pre-start portion: tt<0 means before hop (only possible when s0>t0 -> none)
        out[i0:i1] += seg * fade_in * rel
    # rumble / sizzle that grows with ball count
    nz = rng.randn(n)
    from scipy.signal import butter, lfilter
    b, a = butter(2, [100 / (SR / 2), 320 / (SR / 2)], 'band')
    low = lfilter(b, a, nz)
    b, a = butter(2, [3500 / (SR / 2), 9000 / (SR / 2)], 'band')
    hi = lfilter(b, a, rng.randn(n))
    cnt = np.zeros(n)
    for k in range(7):
        cnt[t >= hops[k]] = 2 ** k
    cnt[t >= hops[7]] = 0.0   # all balls arrived: the texture drains away
    lvl = np.clip(np.log2(np.maximum(cnt, 1)) / 6.0, 0, 1)
    fin = t >= hops[7]
    lvl[fin] = np.exp(-(t[fin] - hops[7]) / 0.5)
    out += low * (0.02 + 0.07 * lvl)
    out += hi * (0.004 + 0.014 * lvl)
    # hop thump
    for k in range(1, 8):
        t0 = hops[k]
        if t0 < 0 or t0 > L:
            continue
        i0 = int(round((t0 + PRE) * SR))
        m = min(n - i0, int(0.5 * SR))
        tt = np.arange(m) / SR
        out[i0:i0 + m] += 0.2 * np.sin(2 * math.pi * (70 - 25 * np.minimum(tt, .3)) * tt) * np.exp(-tt / 0.12)
        out[i0:i0 + m] += 0.05 * rng.randn(m) * np.exp(-tt / 0.05)
    # wall-flash ticks
    for ft, fk in flashes:
        if ft < 0 or ft > L - 0.1:
            continue
        i0 = int(round((ft + PRE) * SR))
        m = min(n - i0, int(0.12 * SR))
        tt = np.arange(m) / SR
        f = 1500 + 200 * (fk % 4)
        out[i0:i0 + m] += 0.06 * np.sin(2 * math.pi * f * tt) * np.exp(-tt / 0.03)
    # loop seam: the final chord hands over (equal-power) to the opening pad that continues into sample 0
    pre, main = out[:npre], out[npre:].copy()
    if npre:
        x = (np.arange(npre) + 1) / npre
        main[-npre:] = main[-npre:] * np.cos(0.5 * math.pi * x) + pre * np.sin(0.5 * math.pi * x)
    main *= 0.72 / max(1e-6, np.abs(main).max())
    return (np.clip(main, -1, 1) * 32767).astype(np.int16), SR


def draw(t, lc, balls, base, stroke, mk):
    gball = SP['gb']; gflash = SP['gf']; ghalo = SP['gh']; gwall = SP['gw']; gwall2 = SP['gw2']
    dyn = np.zeros((H, W, 3), np.uint8)
    balls_now = []
    for bl in balls:
        if bl['h'] <= t < bl['h'] + bl['dur']:
            p = pos(bl, t)
            col = hsl(bl['hue'], 1.0, 0.62) * 0.78
            if t < bl['tw']:
                line(dyn, bl['F'], p, col)
            else:
                line(dyn, bl['Wp'], p, col)
            balls_now.append((bl, p))
    out_img = cv2.add(base, lc)
    out_img = cv2.add(out_img, dyn)
    # pulse ellipse stroke brightness a bit & overlay stroke
    out_img = np.where(mk > 0.02, (out_img.astype(np.float32) * (1 - mk) + stroke.astype(np.float32) * mk), out_img.astype(np.float32))
    out_img = np.clip(out_img, 0, 255).astype(np.uint8)
    # balls: glow + tail + disc
    tail = np.zeros((H, W, 3), np.uint8)
    for bl, p in balls_now:
        hue = bl['hue']
        add_sprite(out_img, gball, p[0], p[1], hsl(hue, 1.0, 0.5), 0.8)
        q = pos(bl, max(bl['h'], t - 0.06))
        dx, dy = q[0] - p[0], q[1] - p[1]
        ln = math.hypot(dx, dy)
        if ln > 1:
            nx, ny = -dy / ln, dx / ln
            pts = np.array([[p[0] + nx * 4.5, p[1] + ny * 4.5], [q[0] + nx * 1.5, q[1] + ny * 1.5],
                            [q[0] - nx * 1.5, q[1] - ny * 1.5], [p[0] - nx * 4.5, p[1] - ny * 4.5]])
            cv2.fillPoly(tail, [(pts * 16).astype(np.int32)], tuple(int(c) for c in hsl(hue, 1.0, 0.6) * 0.75), cv2.LINE_AA, 4)
    out_img = cv2.add(out_img, tail)
    for bl, p in balls_now:
        hue = bl['hue']
        cv2.circle(out_img, (int(p[0] * 16), int(p[1] * 16)), 9 * 16, tuple(int(c) for c in hsl(hue, 1.0, 0.76)), -1, cv2.LINE_AA, 4)
        cv2.circle(out_img, (int(p[0] * 16), int(p[1] * 16)), int(6.8 * 16), tuple(int(c) for c in hsl(hue, 1.0, 0.57)), -1, cv2.LINE_AA, 4)
    # foci markers
    for f in FOC:
        cv2.circle(out_img, (int(f[0] * 16), int(f[1] * 16)), int(16.5 * 16), (110, 225, 250), 3, cv2.LINE_AA, 4)
        cv2.circle(out_img, (int(f[0] * 16), int(f[1] * 16)), int(3.5 * 16), (100, 210, 240), -1, cv2.LINE_AA, 4)
    # hop flashes
    for k in range(8):
        hk = HT[k]
        dt = t - hk
        if -0.1 <= dt <= 0.7:
            g = math.sqrt((dt + 0.1) / 0.1) if dt < 0 else math.exp(-dt / 0.045)
            g = min(1.0, g)
            f = FOC[k % 2]
            if k == 0:
                continue
            add_sprite(out_img, gflash, f[0], f[1], (205, 244, 255), 1.0 * g)
            add_sprite(out_img, ghalo, f[0], f[1], (170, 220, 255), 0.55 * g + (0.22 * math.exp(-dt / 0.15) if dt > 0 else 0.0))
            if dt > 0:
                r = 2 * B / HOP * dt
                a = 0.25 * math.exp(-dt / 0.3)
                rl = np.zeros_like(out_img)
                cv2.circle(rl, (int(f[0] * 16), int(f[1] * 16)), int(max(r, 1) * 16), (int(220 * a), int(235 * a), int(240 * a)), 2, cv2.LINE_AA, 4)
                out_img = cv2.add(out_img, rl)
    # wall flashes
    for bl in balls:
        dt = t - bl['tw']
        if bl['flash'] and -0.06 <= dt <= 0.2:
            g = (dt + 0.06) / 0.06 if dt < 0 else math.exp(-dt / 0.06)
            add_sprite(out_img, gwall2, bl['Wp'][0], bl['Wp'][1], (230, 240, 255), 0.5 * g)
            add_sprite(out_img, gwall, bl['Wp'][0], bl['Wp'][1], (255, 255, 255), 1.2 * g)
    return out_img


def render(num, out, seed, L=None):
    L = (round(L * FPS) / FPS) if L else LEN
    balls = build(seed)
    flashes = [(bl['tw'], bl['k']) for bl in balls if bl['flash']]
    base, stroke, mk = base_layer()
    nfr = int(round(L * FPS))
    assert L > SEAM0, 'loop needs the final landing inside the clip'
    lc = np.zeros((H, W, 3), np.uint8)
    order = []
    for bi, bl in enumerate(balls):
        order.append((bl['tw'], bi, 0))
        order.append((bl['h'] + bl['dur'], bi, 1))
    order.sort()
    oi = 0
    gball = sprite('gb', lambda: gl(15, 91))
    gflash = sprite('gf', lambda: (1.0 / (1.0 + (np.hypot(*np.mgrid[-110:111, -110:111]) / 38.0) ** 4)).astype(np.float32))
    ghalo = sprite('gh', lambda: gl(55, 231))
    gwall = sprite('gw', lambda: gl(8, 61))
    gwall2 = sprite('gw2', lambda: gl(22, 151))
    wav, SR = hop_audio(L, balls, flashes, seed)
    td = tempfile.mkdtemp()
    wp = os.path.join(td, 'a.wav')
    with wave.open(wp, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(wav.tobytes())
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
           '-i', wp, '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-profile:v', 'high', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-ar', str(SR), '-ac', '2',
           '-t', f'{L:.3f}', '-movflags', '+faststart', out]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(nfr):
        t = fi / FPS
        # completed segments -> persistent canvas
        while oi < len(order) and order[oi][0] <= t:
            te, bi, part = order[oi]
            bl = balls[bi]
            col = hsl(bl['hue'], 1.0, 0.62) * 0.78
            if part == 0:
                line(lc, bl['F'], bl['Wp'], col)
            else:
                line(lc, bl['Wp'], bl['F2'], col)
            oi += 1
        out_img = draw(t, lc, balls, base, stroke, mk)
        if t >= SEAM0:
            # loop seam: the finished figure (and the fading final flash) dissolves into the opening state, which is
            # already moving (time t - L, i.e. just before frame 0), so the last frame flows straight into frame 0
            tp = t - L
            lc0 = np.zeros_like(lc)
            b0 = balls[0]
            if b0['tw'] <= tp:
                line(lc0, b0['F'], b0['Wp'], hsl(b0['hue'], 1.0, 0.62) * 0.78)
            op = draw(tp, lc0, balls[:1], base, stroke, mk)
            x = min(1.0, (t - SEAM0 + 1.0 / FPS) / (L - SEAM0))
            w = x * x * (3 - 2 * x)
            out_img = cv2.addWeighted(out_img, 1 - w, op, w, 0)
        pr.stdin.write(out_img.tobytes())
    pr.stdin.close()
    pr.wait()
    return '-'


if __name__ == '__main__':
    import sys, time
    t = time.time()
    print(render(3, sys.argv[1] if len(sys.argv) > 1 else '/tmp/refs/chords_sample.mp4', 5), time.time() - t)
