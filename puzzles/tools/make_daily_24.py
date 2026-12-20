"""Render the daily 24 puzzle videos: reference template, 6x7 grid (A-F, 1-7), 10 s, tick + soft synth pad.
Usage: python3 make_daily_24.py YYYYMMDD outdir   -> d<date>_01..24_<type>.mp4 + .answer.txt, and daily_<date>.json (title/answer per file)."""
import sys, os, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_ref_style as m
BANK = {
 'arrow':['WHICH ARROW\nSPINS BACKWARDS?','WHICH ARROW\nTURNS THE WRONG WAY?','WHICH ARROW\nNEVER AGREES?'],
 'clock_back':['WHICH CLOCK\nRUNS BACKWARDS?','WHICH CLOCK\nTICKS THE WRONG WAY?','WHICH CLOCK\nGOES IN REVERSE?'],
 'clock_frozen':['WHICH CLOCK\nNEVER TICKS?','WHICH CLOCK\nHAS STOPPED?','WHICH CLOCK\nIS FROZEN?'],
 'bulb':['WHICH BULB\nNEVER LIGHTS UP?','WHICH BULB\nSTAYS DARK?','WHICH BULB\nNEVER FLASHES?'],
 'orbit':['WHICH DOT\nORBITS BACKWARDS?','WHICH DOT\nGOES THE OTHER WAY?','WHICH DOT\nBREAKS THE PATTERN?'],
 'pulse':['WHICH CIRCLE\nNEVER PULSES?','WHICH CIRCLE\nSTAYS STILL?','WHICH CIRCLE\nSKIPS THE BEAT?'],
 'spinner':['WHICH SPINNER\nTURNS BACKWARDS?','WHICH SPINNER\nSPINS AGAINST ALL?','WHICH SPINNER\nIS THE ODD ONE?'],
 'bounce':['WHICH BALL\nBOUNCES SLOWER?','WHICH BALL\nIS ALWAYS LATE?','WHICH BALL\nBREAKS THE RHYTHM?'],
}
def main(date, outdir):
    rnd = random.Random(int(date)); types = list(BANK)
    order = [(t, i) for i in range(3) for t in types]; rnd.shuffle(order)
    meta = []
    for n, (t, i) in enumerate(order, 1):
        name = f'd{date}_{n:02d}_{t}'
        c = dict(n=n, type=t, L=10.0, cols=6, rows=7, h1=BANK[t][i], h2='', name=name, outdir=outdir, seed=int(date) % 100000 + n * 7)
        ans = m.render_one(c)
        meta.append(dict(file=name + '.mp4', type=t, hook=BANK[t][i].replace('\n', ' '), answer=ans))
        print(name, ans, flush=True)
    json.dump(meta, open(os.path.join(outdir, f'daily_{date}.json'), 'w'), indent=1)
if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
