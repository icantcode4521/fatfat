"""Reference-style (cream/tan, black icons, green pill) puzzle Shorts with clock-tick sound only.
Usage: import render_one(cfg) or run as script for samples. cfg keys: n,type,L(6-9),cols,rows,h1,h2,name,outdir,seed,pal(optional)"""
import numpy as np, cv2, math, subprocess, os, random, wave, sys, importlib.util
from PIL import Image, ImageDraw, ImageFont
spec=importlib.util.spec_from_file_location('b','/home/claude/fatfat/puzzles/tools/make_shorts_batch_1218.py'); b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
W,H,FPS=b.W,b.H,b.FPS; font=b.font; fit=b.fit
PAL=dict(bg=(231,222,203),ink=(24,22,20),green=(32,78,64),cream=(244,238,224))
def build(c):
    p=c.get('pal2',PAL); BG=p['bg']; INK=p['ink']; GR=p['green']
    cols,rows=c['cols'],c['rows']; g=10
    nl=len(c['h1'].split('\n')); yy0=240+135*(nl-1)+90+(60 if c['h2'] else 0)
    Y0=yy0+75+60+110
    cs=int(min((900-(cols-1)*g)/cols,(1690-Y0-(rows-1)*g)/rows)); c['cs']=cs
    gw=cols*cs+(cols-1)*g; X0=(W-gw)//2+20
    img=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(img)
    for i,l in enumerate(c['h1'].split('\n')):
        d.text((W//2,240+i*135),l,font=fit(l,980,128),fill=INK,anchor='mm')
    y=240+135*(nl-1)+(0 if not c['h2'] else 0)
    if c['h2']: d.text((W//2,y+105),c['h2'],font=fit(c['h2'],980,62),fill=INK,anchor='mm')
    py=y+90+(60 if c['h2'] else 0)
    d.rounded_rectangle((120,py,960,py+70),radius=35,fill=GR)
    d.text((W//2,py+35),c.get('pill','FOLLOW FOR A NEW PUZZLE EVERY DAY'),font=fit(c.get('pill','FOLLOW FOR A NEW PUZZLE EVERY DAY'),780,38),fill=p['cream'],anchor='mm')
    Y0=py+70+110
    clock=c['type'].startswith('clock'); centers=[]
    for r in range(rows):
        d.text((X0-34,Y0+r*(cs+g)+cs//2),str(r+1),font=font(36),fill=INK,anchor='mm')
        for k in range(cols):
            x=X0+k*(cs+g); yy=Y0+r*(cs+g); cx,cy=x+cs//2,yy+cs//2; centers.append((cx,cy))
            if clock:
                R=cs*0.44; d.ellipse((cx-R,cy-R,cx+R,cy+R),outline=INK,width=max(3,cs//28))
                for q in range(12):
                    a=q*math.pi/6; l=cs*(0.085 if q%3==0 else 0.045)
                    d.line((cx+math.sin(a)*(R-l-3),cy-math.cos(a)*(R-l-3),cx+math.sin(a)*(R-3),cy-math.cos(a)*(R-3)),fill=INK,width=3 if q%3==0 else 2)
    for k in range(cols): d.text((X0+k*(cs+g)+cs//2,Y0-38),"ABCDEFGHI"[k],font=font(38),fill=INK,anchor='mm')
    d.text((W//2,1780),c.get('bottom','Comment its letter + number'),font=font(62),fill=GR,anchor='mm')
    return np.array(img)[:,:,::-1].copy(),centers
def pad(L,SR=32000,seed=0):
    """Soft emotional synth pad: slow minor chord, detuned voices, gentle swell, light vibrato."""
    r=np.random.RandomState(seed+100); n=int(L*SR); t=np.arange(n)/SR
    roots=[220.0,196.0,174.61,246.94]  # A, G, F, B-ish minor-key roots
    root=roots[seed%len(roots)]
    ivs=[1,1.2,1.5,1.8877,2.0]  # root, minor 3rd, 5th, minor 7th, octave
    y=np.zeros(n)
    for j,iv in enumerate(ivs):
        for dt in (-0.004,0.0,0.004):
            f=root*iv*(1+dt); vib=1+0.0025*np.sin(2*np.pi*(4.8+0.3*j)*t+r.rand()*6)
            ph=2*np.pi*np.cumsum(f*vib)/SR
            y+=(np.sin(ph)+0.35*np.sin(2*ph)+0.12*np.sin(3*ph))*(0.55 if j<3 else 0.3)
    k=int(SR*0.004); lp=np.cumsum(y); y=(lp[k:]-lp[:-k])/k; y=np.pad(y,(0,k))  # soften highs
    y*= (0.6+0.4*np.sin(2*np.pi*t/(L*0.9)-1.2))  # slow swell
    env=np.minimum(1,t/1.0)*np.minimum(1,(L-t)/0.6); y*=env
    return y/np.max(np.abs(y))*0.22
def ticks(L,out,SR=32000,seed=0):
    tr=np.zeros(int(L*SR)); t=np.arange(int(0.05*SR))/SR
    r=np.random.RandomState(seed)
    for k in range(int(L*2)):
        f=1650 if k%2==0 else 1250
        s=(0.5*np.sin(2*np.pi*f*t)+0.25*np.sin(2*np.pi*f*2.3*t))*np.exp(-t*110)*(0.55 if k%2==0 else 0.45)
        s=s+0.05*r.randn(len(t))*np.exp(-t*300)
        i=int((k*0.5+0.02)*SR)
        if i+len(s)<=len(tr): tr[i:i+len(s)]+=s
    tr=tr+pad(L,SR,seed)[:len(tr)]
    w=wave.open(out,'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(tr,-1,1)*32000).astype(np.int16).tobytes()); w.close()
def render_one(c):
    out=os.path.join(c['outdir'],c['name']); os.makedirs(c['outdir'],exist_ok=True)
    p=c.get('pal2',PAL); c['pal']=(p['bg'],p['bg'],p['ink'],p['green'])
    bg,centers=build(c); r=random.Random(c.get('seed',1)); N=int(round(c['L']*FPS)); n=c['cols']*c['rows']
    sp=dict(odd=r.randrange(n),ph=[(r.random(),r.random()) for _ in range(n)]); ans=b.answer(sp,c)
    pr=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','20','-preset','veryfast','-pix_fmt','yuv420p',out+'_v.mp4'],stdin=subprocess.PIPE)
    for k in range(N):
        f=bg.copy(); b.draw(f,centers,c,sp,k/N); pr.stdin.write(f.tobytes())
    pr.stdin.close(); assert pr.wait()==0
    ticks(c['L'],out+'_t.wav',seed=c.get('seed',1)); L=c['L']
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',out+'_v.mp4','-i',out+'_t.wav','-filter_complex',f"[1:a]aformat=sample_rates=44100:channel_layouts=mono,afade=t=in:d=0.01,afade=t=out:st={L-0.05}:d=0.05,volume=0.9,alimiter=limit=0.95[a]",'-map','0:v','-map','[a]','-c:v','copy','-c:a','aac','-b:a','128k','-t',str(L),'-movflags','+faststart',out+'.mp4'],check=True)
    for s in ('_v.mp4','_t.wav'): os.remove(out+s)
    open(out+'.answer.txt','w').write(ans); return ans
if __name__=='__main__':
    S=[dict(n=1,type='arrow',L=6.0,cols=6,rows=7,h1='WHICH ARROW\nSPINS BACKWARDS?',h2='',name='sample_arrow',outdir='/home/claude/fatfat/puzzles/samples',seed=11),
       dict(n=2,type='clock_frozen',L=7.5,cols=5,rows=6,h1='WHICH CLOCK\nHAS STOPPED?',h2='',name='sample_frozen',outdir='/home/claude/fatfat/puzzles/samples',seed=12),
       dict(n=3,type='bulb',L=9.0,cols=6,rows=6,h1='WHICH BULB\nNEVER LIGHTS UP?',h2='',name='sample_bulb',outdir='/home/claude/fatfat/puzzles/samples',seed=13)]
    for c in S: print(c['name'],render_one(c))
