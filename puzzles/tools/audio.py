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


K=12
def _env(n,SR,dec,att=0.004):
    t=np.arange(n)/SR; return np.minimum(t/att,1)*np.exp(-t*dec)
def _note(f,dur,SR,dec=6,h=(1,),amp=None):
    n=int(dur*SR); t=np.arange(n)/SR; amp=amp or [1/(i+1) for i in range(len(h))]
    return sum(a*np.sin(2*np.pi*f*k*t) for a,k in zip(amp,h))*_env(n,SR,dec)
def _put(tr,s,at,SR):
    i=int(at*SR)
    if 0<=i<len(tr): m=min(len(s),len(tr)-i); tr[i:i+m]+=s[:m]
def _pluck(f,dur,SR,r):
    n=int(dur*SR); N=max(2,int(SR/f)); b=r.uniform(-1,1,N); out=np.zeros(n)
    for i in range(n):
        out[i]=b[i%N]; b[i%N]=0.5*(b[i%N]+b[(i+1)%N])*0.996
    return out
def make(L,out,SR=32000,seed=0):
    """12 different sound designs, one per video; kind = consecutive per video so every post in a day sounds different"""
    kind=(seed//7)%K; r=np.random.RandomState(seed); n=int(L*SR); tr=np.zeros(n); N=lambda m:440.0*2**((m-69)/12)
    pent=[0,2,4,7,9]; root=r.choice([57,60,62,64,65,67]); sc=lambda k:root+12*(k//5)+pent[k%5]
    if kind==0:     # sleigh bells
        for k in range(int(L*4)):
            if r.rand()<0.75 or k%4==0:
                t=np.arange(int(0.25*SR))/SR; s=sum(np.sin(2*np.pi*f*t+r.uniform(0,6)) for f in r.uniform(3200,6500,7))*np.exp(-t*22)*0.25; _put(tr,s,k*0.25+r.uniform(0,0.01),SR)
    elif kind==1:   # music box
        for k in range(int(L*3)): _put(tr,_note(N(sc(r.randint(5,12))),0.8,SR,5,(1,2.01,3.9),[1,.4,.15])*0.5,k/3,SR)
    elif kind==2:   # glass chimes
        for k in range(int(L*1.2)): _put(tr,_note(N(sc(r.randint(10,17))),2.5,SR,1.8,(1,2.76,5.4),[1,.35,.12])*0.5,r.uniform(0,L-0.5),SR)
    elif kind==3:   # harp arpeggio
        for k in range(int(L*4)): _put(tr,_pluck(N(sc([0,2,4,5,7,5,4,2][k%8]+5)),0.9,SR,r)*0.5,k*0.25,SR)
    elif kind==4:   # marimba
        for k in range(int(L*3)): _put(tr,_note(N(sc(r.randint(0,9)+3)),0.5,SR,12,(1,4.0),[1,.3])*0.8,k/3+(0.08 if k%2 else 0),SR)
    elif kind==5:   # clock ticks + eerie bed
        ticks_old(L,out+'.tmp.wav',SR,seed); import wave as w; wf=w.open(out+'.tmp.wav','rb'); tr=np.frombuffer(wf.readframes(wf.getnframes()),np.int16)/32000.0; wf.close(); import os; os.remove(out+'.tmp.wav')
    elif kind==6:   # heartbeat
        for k in range(int(L*1.1)):
            for off,a in ((0,1),(0.22,0.7)): _put(tr,_note(55,0.3,SR,14,(1,2),[1,.5])*a,k*0.9+off,SR)
        tr+=suspense_bed(L,SR,seed)[:n]*0.15
    elif kind==7:   # wind + snow pings
        from scipy.signal import butter,lfilter
        b,a=butter(2,[300/(SR/2),900/(SR/2)],btype='band'); wn=lfilter(b,a,np.tile(r.randn(n),3))[n:2*n]; tr+=wn*(0.5+0.5*np.sin(2*np.pi*np.arange(n)/SR/L*2))*3
        for k in range(int(L*2)): _put(tr,_note(N(sc(r.randint(15,19))),1.2,SR,4)*0.25,r.uniform(0,L-1),SR)
    elif kind==8:   # celesta pairs
        for k in range(int(L*1.5)): f=sc(r.randint(7,13)); _put(tr,_note(N(f),1.0,SR,4,(1,3,5),[1,.4,.2])*0.5,k/1.5,SR); _put(tr,_note(N(f+7),1.0,SR,4,(1,3,5),[1,.4,.2])*0.4,k/1.5+0.18,SR)
    elif kind==9:   # choir pad
        t=np.arange(n)/SR
        for d in (0,4,7,12):
            for dt in (-0.4,0,0.4): f=q=max(1,round(N(root-12+d)*L))/L+dt/ L*0; tr+=0.08*np.sin(2*np.pi*f*t+0.8*np.sin(2*np.pi*max(1,round(5.0*L))/L*t))
    elif kind==10:  # fireplace
        for k in range(int(L*14)): 
            t=np.arange(int(0.02*SR))/SR; _put(tr,r.randn(len(t))*np.exp(-t*300)*r.uniform(0.3,1.2),r.uniform(0,L-0.05),SR)
        t=np.arange(n)/SR; tr+=0.05*np.sin(2*np.pi*max(1,round(70*L))/L*t)
    else:           # bell toll
        for k in range(int(L/2)): _put(tr,_note(N(root-12),2.2,SR,2.2,(1,2.4,3.0,4.2),[1,.6,.4,.25])*0.5,k*2.0+0.3,SR)
    tr=tr[:n]; rms=np.sqrt((tr**2).mean())+1e-9; tr=tr/rms*0.06
    f=int(0.03*SR); tr[:f]*=np.linspace(0,1,f); tr[-f:]*=np.linspace(1,0,f)
    w=wave.open(out,'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(tr,-1,1)*32000).astype(np.int16).tobytes()); w.close()
def ticks(L,out,SR=32000,seed=0): make(L,out,SR,seed)
