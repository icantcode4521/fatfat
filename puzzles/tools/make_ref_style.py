"""Reference-style (cream/tan, black icons, green pill) puzzle Shorts with clock-tick sound only.
Usage: import render_one(cfg) or run as script for samples. cfg keys: n,type,L(6-9),cols,rows,h1,h2,name,outdir,seed,pal(optional)"""
import numpy as np, cv2, math, subprocess, os, random, wave, sys, importlib.util
from PIL import Image, ImageDraw, ImageFont
spec=importlib.util.spec_from_file_location('b','/home/claude/fatfat/puzzles/tools/make_shorts_batch_1218.py'); b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
W,H,FPS=b.W,b.H,b.FPS; font=b.font; fit=b.fit
PAL=dict(bg=(231,222,203),ink=(24,22,20),green=(40,76,70),cream=(244,238,224))
def build(c):
    """Layout measured from the owner's reference screen recording (inko.xr style, 2026-12-20), in 1080x1920 coordinates."""
    p=c.get('pal2',PAL); BG=p['bg']; INK=p['ink']; GR=p['green']
    cols,rows=c['cols'],c['rows']
    cs=80; c['cs']=cs                                   # icon size
    PX,PY=111.8,128.2; CX0,CY0=181,629                   # column / row pitch, centre of A1 (grid sits left of centre)
    img=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(img)
    if c['type'] in REF_TYPES:
        yy=np.arange(H)/H; k=np.clip(1-np.abs(yy-0.46)/0.62,0,1)**0.7
        top=np.array((219,208,195)); mid=np.array((234,223,210))
        arr=(top[None,:]+(mid-top)[None,:]*k[:,None]).astype(np.uint8)
        img=Image.fromarray(np.repeat(arr[:,None,:],W,1)); d=ImageDraw.Draw(img)
    for i,l in enumerate(c['h1'].split('\n')):
        d.text((W//2,264+i*111),l,font=fit(l,980,100),fill=INK,anchor='mm')
    d.rounded_rectangle((234,442,846,507),radius=33,fill=GR)
    pill=c.get('pill','Follow for a new puzzle every day')
    d.text((W//2,475),pill,font=fit(pill,560,32),fill=p['cream'],anchor='mm')
    clock=c['type'].startswith('clock'); centers=[]
    for r in range(rows):
        d.text((73,CY0+r*PY),str(r+1),font=font(40),fill=INK,anchor='mm')
        for k in range(cols):
            cx,cy=CX0+k*PX,CY0+r*PY; centers.append((cx,cy))
            if clock:
                R=cs*0.44; d.ellipse((cx-R,cy-R,cx+R,cy+R),outline=INK,width=max(3,cs//28))
                for q in range(12):
                    a=q*math.pi/6; l=cs*(0.085 if q%3==0 else 0.045)
                    d.line((cx+math.sin(a)*(R-l-3),cy-math.cos(a)*(R-l-3),cx+math.sin(a)*(R-3),cy-math.cos(a)*(R-3)),fill=INK,width=3 if q%3==0 else 2)
    for k in range(cols): d.text((CX0+k*PX,549),"ABCDEFGHI"[k],font=font(33),fill=INK,anchor='mm')
    d.text((W//2,1566),c.get('bottom','Comment its letter + number'),font=font(46),fill=(29,76,62),anchor='mm')
    return np.array(img)[:,:,::-1].copy(),centers
QUAL={'m9':[3,7,10,14],'m7':[3,7,10,12],'maj9':[4,7,11,14],'dom9':[4,7,10,14],'b9':[4,7,10,13]}
SHAPES=[[(0,'m9'),(8,'maj9'),(5,'m9'),(7,'b9')],          # i VI iv V (the original Bm9 Gmaj9 Em9 F#7b9)
        [(0,'m9'),(5,'m9'),(10,'dom9'),(3,'maj9')],       # i iv VII III
        [(0,'m7'),(8,'maj9'),(3,'maj9'),(10,'dom9')],     # i VI III VII
        [(9,'m9'),(5,'maj9'),(0,'maj9'),(7,'dom9')],      # vi IV I V
        [(0,'maj9'),(4,'m7'),(5,'maj9'),(7,'dom9')],      # I iii IV V
        [(2,'m9'),(7,'dom9'),(0,'maj9'),(9,'m7')],        # ii V I vi
        [(0,'m9'),(10,'maj9'),(8,'maj9'),(7,'b9')],       # i VII VI V (Andalusian)
        [(0,'maj9'),(9,'m9'),(2,'m9'),(7,'dom9')]]        # I vi ii V
def progression(seed):
    """Different chord progression and key for every video. seed%24 is distinct for the 24 videos of a day (seed steps by 7),
    and (shape, key) = (i%8, 5i%12) is distinct for i in 0..23."""
    i=seed%24; shape=SHAPES[i%8]; key=(2+5*i)%12      # pitch class of the key root (starts near B/D)
    P=[]
    for off,q in shape:
        pc=(key+off)%12; b=40+(pc-40)%12; ru=b+12
        if ru+QUAL[q][0]<60: ru+=12
        P.append((b,[ru+x for x in QUAL[q]]))
    return P
def pad_bed(L,SR=32000,seed=0):
    """Seamless-loop warm buzzy saw synth. Every oscillator completes whole cycles in L, modulation and envelopes are periodic
    and the filter is run on tiled audio, so the end joins the start with no click. Progression (B minor):
    Bm9 -> Gmaj9 -> Em9 -> F#7b9 (tension: A#->B, E->D, G->F#) -> back to Bm9 on the restart = resolution."""
    from scipy.signal import butter, lfilter
    r=np.random.RandomState(seed+100); n=int(L*SR); t=np.arange(n)/SR
    def q(f): return max(1,round(f*L))/L                       # whole cycles per loop
    N=lambda m:440.0*2**((m-69)/12)
    P=progression(seed)
    vib=0.0035*np.sin(2*np.pi*3*t/L+r.rand()*6)               # periodic phase wobble (3 cycles per loop)
    def saw(f,dts=(-0.012,0.0,0.012),H=18):
        y=np.zeros(n)
        for dt in dts:
            ff=q(f*(1+dt)); ph0=r.rand()*6.28
            for h in range(1,H+1):
                if ff*h>SR*0.42: break
                y+=np.sin(h*(2*np.pi*ff*t+ph0+vib*6))/h
        return y
    seg=L/len(P); x=np.zeros(n)
    for ci,(bn,up) in enumerate(P):
        s0=ci*seg; tc=(t-s0)%L
        env=np.minimum(1,tc/0.12)*np.clip((seg+0.7-tc)/0.7,0,1)
        x+=env*(saw(N(bn),(0.0,0.006),H=14)*1.0+np.sin(2*np.pi*q(N(bn-12))*t)*0.9)
        for m in up: x+=env*saw(N(m))*0.45
    T=np.tile(x,3); sw=0.5+0.5*np.sin(2*np.pi*np.tile(t,3)/L-1.0)
    bd,ad=butter(2,450/(SR/2)); bb,ab=butter(2,1700/(SR/2))
    yy=(1-sw)*lfilter(bd,ad,T)+sw*lfilter(bb,ab,T)
    y=yy[n:2*n]; y=np.tanh(1.6*y/np.max(np.abs(y)))
    return y/np.max(np.abs(y))*0.17
PATS=[[0,None,2,2,None,1,None,3,3,None,2,None,1,1,None,0,None,2,3,None],
      [0,0,None,2,None,3,None,2,1,None,1,None,3,2,None,0,None,1,None,None],
      [3,None,2,None,0,0,None,1,None,2,2,None,3,None,1,None,0,2,None,None]]
def arp(L,SR=32000,seed=0):
    """Sad house-style plucked arpeggio on 16th notes (120 bpm). Each note is cut off by the next one (or by a short gate) like a
    monophonic synth, with a dotted-eighth echo. Loop-safe: ends in a rest and the delay is circular."""
    from scipy.signal import butter, lfilter
    n=int(L*SR); step=0.125; r=np.random.RandomState(seed+7)
    N=lambda m:440.0*2**((m-69)/12)
    P=[[62,66,69,73],[62,66,69,74],[62,67,71,74],[58,61,64,67]]   # same chords as the bed
    pat=PATS[seed%3]; y=np.zeros(n); per=len(pat)               # 20 steps per chord = 2.5 s
    ons=[]
    for ci,ch in enumerate(P):
        for k,ix in enumerate(pat):
            if ix is not None: ons.append((ci*per+k, N(ch[ix]+12)))
    for j,(st,f) in enumerate(ons):
        i0=int(st*step*SR); nxt=ons[j+1][0] if j+1<len(ons) else 10**9
        dur=min((nxt-st)*step, 0.115)                              # cut by next note or short gate
        m=int(dur*SR); tt=np.arange(m)/SR
        env=np.exp(-tt*11)*np.minimum(1,tt/0.003)*np.minimum(1,(dur-tt)/0.006)
        cut=1+3*np.exp(-tt*14)
        v=sum(np.sin(h*2*np.pi*f*(1+d)*tt)/h for d in (-0.006,0.006) for h in range(1,7) if f*h<SR*0.4)
        v=np.tanh(1.5*v)*env
        y[i0:i0+m]+=v[:max(0,min(m,n-i0))] if i0+m>n else v
    T=np.tile(y,3); d=int(0.375*SR); out=T.copy()
    for rep,g in ((1,0.42),(2,0.18)): out[rep*d:]+=g*T[:-rep*d]
    b,a=butter(2,3200/(SR/2)); out=lfilter(b,a,out)[n:2*n]
    return out/np.max(np.abs(out))*0.15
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
def ticks(L,out,SR=32000,seed=0):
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

REF_TYPES=('cloud','umbrella','hand')
def _blend(f,spr,cx,cy):
    """alpha-blend a BGRA sprite centred at cx,cy onto frame f"""
    h,w=spr.shape[:2]; x0=int(round(cx-w/2)); y0=int(round(cy-h/2))
    xa,ya=max(0,x0),max(0,y0); xb,yb=min(W,x0+w),min(H,y0+h)
    if xa>=xb or ya>=yb: return
    s=spr[ya-y0:yb-y0,xa-x0:xb-x0]; a=s[...,3:4].astype(np.float32)/255
    f[ya:yb,xa:xb]=(f[ya:yb,xa:xb]*(1-a)+s[...,:3]*a).astype(np.uint8)
_SPR={}
def _sprite(kind):
    """solid black sprites drawn at 4x and shrunk, like the reference icons"""
    if kind in _SPR: return _SPR[kind]
    S=4
    if kind=='cloud':
        w,h=74,50; im=Image.new('L',(w*S,h*S),0); d=ImageDraw.Draw(im)
        d.rounded_rectangle((0,h*S*0.46,w*S-1,h*S-1),radius=h*S*0.27,fill=255)
        d.ellipse((w*S*0.10,h*S*0.30,w*S*0.46,h*S*0.92),fill=255)
        d.ellipse((w*S*0.30,h*S*0.0,w*S*0.74,h*S*0.78),fill=255)
        d.ellipse((w*S*0.56,h*S*0.24,w*S*0.92,h*S*0.90),fill=255)
    else:   # hand, fingers up, thumb on the left
        w,h=66,96; im=Image.new('L',(w*S,h*S),0); d=ImageDraw.Draw(im)
        px=lambda v:v*S
        d.rounded_rectangle((px(14),px(44),px(54),px(94)),radius=px(14),fill=255)                       # palm
        for x0,top in ((15,18),(27,6),(38,8),(49,22)):                                                    # four fingers
            d.rounded_rectangle((px(x0-2),px(top),px(x0+9),px(60)),radius=px(5.5),fill=255)
        d.polygon([(px(14),px(60)),(px(1),px(46)),(px(7),px(40)),(px(22),px(54))],fill=255)               # thumb
        d.rounded_rectangle((px(2),px(38),px(10),px(54)),radius=px(4),fill=255)
        for x in (24.5,36,47):                                                                           # finger gaps
            d.line((px(x),px(26),px(x),px(52)),fill=0,width=int(S*1.2))
    im=im.resize((im.width//S,im.height//S),Image.LANCZOS); a=np.array(im)
    spr=np.zeros(a.shape+(4,),np.uint8); spr[...,:3]=(20,17,16); spr[...,3]=a; _SPR[kind]=spr; return spr
def _rot(spr,ang,piv):
    h,w=spr.shape[:2]; M=cv2.getRotationMatrix2D(piv,ang,1.0)
    pad=np.zeros((h,w,4),np.uint8); out=cv2.warpAffine(spr,M,(w,h),flags=cv2.INTER_LINEAR,borderValue=(0,0,0,0)); return out
def _umbrella(f,cx,cy,openn,col=(20,17,16)):
    """open <-> closed umbrella, solid black, ribs cut in the background colour"""
    top=cy-52; hw=max(3.5,48*openn); dome_h=46*(0.35+0.65*openn); bot=top+dome_h
    pts=[(cx,top)]
    for k in range(0,13):
        a=math.pi*k/12; pts.append((cx-hw*math.cos(math.pi-a)*-1 if False else cx+hw*math.cos(a+math.pi),top+dome_h*(1-math.cos(0))*0+ (bot-top)*math.sin(a)*0))
    # dome: half ellipse above the bottom edge
    poly=[(cx+hw*math.cos(math.pi-t),bot-dome_h*math.sin(math.pi-t)) for t in np.linspace(0,math.pi,24)]
    sc=[(cx-hw+2*hw*i/4,bot) for i in range(5)]
    edge=[]
    for i in range(4):
        x0=cx-hw+2*hw*i/4; x1=cx-hw+2*hw*(i+1)/4
        for t in np.linspace(0,math.pi,6): edge.append(((x0+x1)/2-(x1-x0)/2*math.cos(t),bot+3.5*openn*math.sin(t)))
    polygon=np.array(poly+edge[::-1][:0]+edge[::-1],np.float32)
    cv2.fillPoly(f,[np.round(polygon*16).astype(np.int32)],col,cv2.LINE_AA,4)
    cv2.line(f,(int(cx*16),int((top-9)*16)),(int(cx*16),int(top*16)),col,3,cv2.LINE_AA,4)
    if openn>0.45:
        for fr in (-0.55,-0.18,0.18,0.55):
            ex=cx+hw*fr*1.0; cv2.line(f,(int(cx*16),int((top+3)*16)),(int(ex*16),int((bot+1)*16)),(214,224,235),2,cv2.LINE_AA,4)
    ph=cy+46; cv2.line(f,(int(cx*16),int(bot*16)),(int(cx*16),int(ph*16)),col,3,cv2.LINE_AA,4)
    cv2.ellipse(f,(int((cx-8)*16),int(ph*16)),(int(8*16),int(8*16)),0,0,180,col,3,cv2.LINE_AA,4)
def draw_ref(f,centers,c,sp,u):
    t=c['type']; L=c['L']; cyc=max(2,round(L/1.5))
    for i,(cx,cy) in enumerate(centers):
        odd=(i==sp['odd']); p=sp['ph'][i][0]; q=sp['ph'][i][1]
        if t=='cloud':
            _blend(f,_sprite('cloud'),cx,cy-8)
            if not odd:
                ph=(u*cyc+p)%1.0
                if ph<0.62:
                    fade=min(1,(0.62-ph)/0.15)
                    for dx,off in ((-0.2,0.0),(0.0,0.33),(0.2,0.66)):
                        yy=cy+20+(((ph*1.6)+off)%1.0)*24; x=cx+dx*74
                        v=int(20+(1-fade)*170); cv2.line(f,(int(x*16),int(yy*16)),(int(x*16),int((yy+11)*16)),(v,v,v),4,cv2.LINE_AA,4)
        elif t=='umbrella':
            op=1.0 if odd else 0.5+0.5*math.cos(2*math.pi*(u*cyc*0.5+p))
            op=0.08+0.92*max(0,min(1,(op-0.1)/0.8)) if not odd else 1.0
            _umbrella(f,cx,cy,op)
        elif t=='hand':
            ang=0 if odd else 24*math.sin(2*math.pi*(u*cyc*0.75+p))
            spr=_sprite('hand'); _blend(f,_rot(spr,ang,(spr.shape[1]/2,spr.shape[0]-4)),cx,cy)
def render_one(c):
    out=os.path.join(c['outdir'],c['name']); os.makedirs(c['outdir'],exist_ok=True)
    p=c.get('pal2',PAL); c['pal']=(p['bg'],p['bg'],p['ink'],p['green'])
    bg,centers=build(c); r=random.Random(c.get('seed',1)); N=int(round(c['L']*FPS)); n=c['cols']*c['rows']
    sp=dict(odd=r.randrange(n),ph=[(r.random(),r.random()) for _ in range(n)]); ans=b.answer(sp,c)
    pr=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','20','-preset','veryfast','-pix_fmt','yuv420p',out+'_v.mp4'],stdin=subprocess.PIPE)
    for k in range(N):
        f=bg.copy(); (draw_ref if c['type'] in REF_TYPES else b.draw)(f,centers,c,sp,k/N); pr.stdin.write(f.tobytes())
    pr.stdin.close(); assert pr.wait()==0
    ticks(c['L'],out+'_t.wav',seed=c.get('seed',1)); L=c['L']
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',out+'_v.mp4','-i',out+'_t.wav','-filter_complex',f"[1:a]aformat=sample_rates=44100:channel_layouts=mono,volume=0.27,alimiter=limit=0.95[a]",'-map','0:v','-map','[a]','-c:v','copy','-c:a','aac','-b:a','128k','-t',str(L),'-movflags','+faststart',out+'.mp4'],check=True)
    for s in ('_v.mp4','_t.wav'): os.remove(out+s)
    open(out+'.answer.txt','w').write(ans); return ans
if __name__=='__main__':
    S=[dict(n=1,type='arrow',L=6.0,cols=6,rows=7,h1='WHICH ARROW\nSPINS BACKWARDS?',h2='',name='sample_arrow',outdir='/home/claude/fatfat/puzzles/samples',seed=11),
       dict(n=2,type='clock_frozen',L=7.5,cols=5,rows=6,h1='WHICH CLOCK\nHAS STOPPED?',h2='',name='sample_frozen',outdir='/home/claude/fatfat/puzzles/samples',seed=12),
       dict(n=3,type='bulb',L=9.0,cols=6,rows=6,h1='WHICH BULB\nNEVER LIGHTS UP?',h2='',name='sample_bulb',outdir='/home/claude/fatfat/puzzles/samples',seed=13)]
    for c in S: print(c['name'],render_one(c))
