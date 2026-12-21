import numpy as np, wave
def suspense_bed(L,SR=32000,seed=0):
    """Eerie, suspenseful bed made of different instruments instead of chords (owner, 2026-12-20). Every video picks 3 of 6
    instruments and a dark root from its seed (seed%24 is distinct inside a day). Everything is periodic in L: whole cycles,
    periodic envelopes and filters run on tiled audio, so the loop has no click. Sustained textures plus a few sparse hits only:
    no repeating note patterns."""
    from itertools import combinations
    from scipy.signal import butter, lfilter
    i=seed%24; r=np.random.RandomState(seed+100); n=int(L*SR); t=np.arange(n)/SR
    N=lambda m:440.0*2**((m-69)/12)
    def q(f): return max(1,round(f*L))/L
    root=33+(i*7)%12                                   # A1..G#2, dark register
    combo=list(combinations(range(6),3))[i%20]
    two=2*np.pi
    def lp(x,fc,order=2):
        T=np.tile(x,3); b,a=butter(order,fc/(SR/2)); return lfilter(b,a,T)[n:2*n]
    def bp(x,f1,f2):
        T=np.tile(x,3); b,a=butter(2,[f1/(SR/2),f2/(SR/2)],btype='band'); return lfilter(b,a,T)[n:2*n]
    def saw(f,H=14,dt=0.0):
        ff=q(f*(1+dt)); ph=r.rand()*6.28; y=np.zeros(n)
        for h in range(1,H+1):
            if ff*h>SR*0.4: break
            y+=np.sin(h*(two*ff*t+ph))/h
        return y
    def drone():            # slow breathing low drone with a dark filter
        x=saw(N(root),12,0.0)+saw(N(root),12,0.007)+1.4*np.sin(two*q(N(root-12))*t)
        return lp(x,260)*(0.75+0.25*np.sin(two*t/L+r.rand()*6))
    def cluster():          # unsettling string cluster: minor 2nd + tritone, slow tremolo
        x=sum(saw(N(root+12+k),10,d) for k,d in ((0,-0.004),(1,0.004),(6,0.0)))
        trem=0.55+0.45*np.sin(two*(3+i%4)*t/L+r.rand()*6)
        sw=0.5+0.5*np.sin(two*t/L-1.0)
        return (lp(x,700)*(1-sw)+lp(x,1600)*sw)*trem*0.5
    def bells():            # sparse glass bells (inharmonic partials), decays wrap round the loop
        y=np.zeros(n); notes=(0,1,6,10,13)
        for k in range(3):
            f=N(root+36+notes[r.randint(len(notes))]); t0=(0.6+k*3.1+r.rand()*1.2)%L
            tt=((t-t0)%L)
            for ratio,g in ((1,1.0),(2.76,0.5),(5.4,0.3),(8.93,0.15)):
                y+=g*np.sin(two*f*ratio*tt)*np.exp(-tt*(1.1+0.5*ratio))*np.minimum(1,tt/0.004)
        return y*0.35
    def theremin():         # gliding whistle with vibrato, glide contour periodic
        c=0.8*np.sin(two*t/L+r.rand()*6)+0.5*np.sin(two*2*t/L+r.rand()*6)
        ratio=2**((c+0.15*np.sin(two*5.5*t))/12)
        ph=two*np.cumsum(ratio)/SR; cyc=ph[-1]/two
        f0=N(root+24)
        base=max(1,round(f0*cyc))/cyc                       # whole cycles over the loop
        ph=ph*base
        env=0.6+0.4*np.sin(two*t/L+1.3)
        return (np.sin(ph)+0.25*np.sin(2*ph))*env*0.3
    def wind():             # breathy, hollow wind
        x=r.randn(n); y=bp(x,350,1300)
        return y*(0.55+0.45*np.sin(two*2*t/L+r.rand()*6))*5.0
    def rumble():           # sub swell
        x=saw(N(root-24),8,0.0)+np.sin(two*q(N(root-24))*t)
        sw=np.sin(np.pi*t/L)**2
        return lp(x,140)*sw*1.3
    inst=[drone,cluster,bells,theremin,wind,rumble]
    x=np.zeros(n)
    for k in combo: x+=inst[k]()
    x=np.tanh(1.4*x/np.max(np.abs(x)))
    return x/np.sqrt((x**2).mean())*0.05          # same loudness for every video
def pad(L,SR=32000,seed=0):
    return suspense_bed(L,SR,seed)   # eerie multi-instrument bed, no chord progression (owner, 2026-12-20)
def ticks_old(L,out,SR=32000,seed=0):
    tr=np.zeros(int(L*SR)); t=np.arange(int(0.05*SR))/SR
    r=np.random.RandomState(seed)
    for k in range(int(L*2)):
        f=1650 if k%2==0 else 1250
        s=(0.5*np.sin(2*np.pi*f*t)+0.25*np.sin(2*np.pi*f*2.3*t))*np.exp(-t*110)*(0.34 if k%2==0 else 0.27)
        s=s+0.05*r.randn(len(t))*np.exp(-t*300)
        i=int((k*0.5+0.02)*SR)
        if i+len(s)<=len(tr): tr[i:i+len(s)]+=s
    tr=tr+pad(L,SR,seed)[:len(tr)]
    w=wave.open(out,'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(tr,-1,1)*32000).astype(np.int16).tobytes()); w.close()


def make(L,out,SR=32000,seed=0):
    """Clock tick every half second plus a very quiet repeating 3-note figure (n1 n2 n1 n3, one note per beat, 2 s cycle)."""
    r=np.random.RandomState(seed); n=int(L*SR); tr=np.zeros(n); t=np.arange(int(0.05*SR))/SR
    for k in range(int(L*2)):
        f=1650 if k%2==0 else 1250
        s_=(0.5*np.sin(2*np.pi*f*t)+0.25*np.sin(2*np.pi*f*2.3*t))*np.exp(-t*110)*(0.34 if k%2==0 else 0.27)+0.05*r.randn(len(t))*np.exp(-t*300)
        i=int((k*0.5+0.02)*SR)
        if i+len(s_)<=n: tr[i:i+len(s_)]+=s_
    root=[57,60,62,64,65,67][(seed//7)%6]; f3=[(0,4,7),(0,3,7),(0,5,9),(0,4,9)][(seed//42)%4]   # three notes of a simple chord
    a,b,c=[440.0*2**((root+d-69)/12) for d in f3]
    for k in range(int(L*2)):
        f=(a,b,a,c)[k%4]; d=np.arange(int(0.45*SR))/SR
        note=(np.sin(2*np.pi*f*d)+0.3*np.sin(2*np.pi*2*f*d))*np.exp(-d*5)*np.minimum(d/0.01,1)*0.07
        i=int((k*0.5+0.25)*SR)
        if i+len(note)<=n: tr[i:i+len(note)]+=note
    tr*=2.2   # keeps the final level near -37 dB (25% of the original)
    f_=int(0.02*SR); tr[:f_]*=np.linspace(0,1,f_); tr[-f_:]*=np.linspace(1,0,f_)
    w=wave.open(out,'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(tr,-1,1)*32000).astype(np.int16).tobytes()); w.close()
def ticks(L,out,SR=32000,seed=0): make(L,out,SR,seed)
