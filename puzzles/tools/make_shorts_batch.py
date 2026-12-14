import numpy as np, cv2, math, subprocess, sys, random, os, wave, glob
from PIL import Image, ImageDraw, ImageFont
from multiprocessing import Pool
W,H,FPS=1080,1920,30
F='/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'
def font(s): return ImageFont.truetype(F,s)
def fit(t,maxw,start):
    s=start
    while font(s).getlength(t)>maxw: s-=2
    return font(s)
VD='/tmp/claude-tool-results/bf6ffdc3-ef64-5962-84cf-5a5b4a979b61/'
CFG=[
 dict(n=1,type='arrow',L=3.0,cols=7,rows=7,pal=((12,52,58),(238,244,230),(18,24,26),(255,184,60)),h1="ONLY 1 ARROW IS DIFFERENT",h2="FIND IT IN 3 SECONDS",voice='4bppuv-08f276e6',name='arrow_teal'),
 dict(n=2,type='bulb',L=4.0,cols=7,rows=7,pal=((16,24,48),(232,236,248),(16,20,40),(255,196,64)),h1="YOUR EYES WILL FAIL THIS",h2="WHICH BULB NEVER LIGHTS UP?",voice='teln9q-0ce7eab1',name='bulb_navy'),
 dict(n=3,type='orbit',L=5.0,cols=7,rows=8,pal=((52,22,64),(246,234,250),(30,12,40),(255,150,200)),h1="MOST PEOPLE GIVE UP",h2="FIND THE DOT GOING THE OTHER WAY",voice='0s20go-b18bea1b',name='orbit_plum'),
 dict(n=4,type='pulse',L=6.0,cols=7,rows=7,pal=((18,56,36),(236,246,226),(14,34,20),(250,210,70)),h1="TEST YOUR FOCUS",h2="WHICH CIRCLE NEVER PULSES?",voice='wsbodj-82736cb1',name='pulse_forest'),
 dict(n=5,type='spinner',L=7.0,cols=8,rows=8,pal=((30,32,36),(236,238,232),(20,22,24),(150,230,60)),h1="IMPOSSIBLE? TRY IT",h2="FIND THE SPINNER GOING BACKWARDS",voice='1xh3tc-4049b79a',name='spinner_charcoal'),
 dict(n=6,type='bounce',L=3.5,cols=7,rows=7,pal=((170,214,240),(250,252,255),(20,40,70),(240,120,30)),h1="WATCH CLOSELY",h2="ONE BALL BOUNCES SLOWER",voice='iyapdo-79e3704a',name='bounce_sky'),
 dict(n=7,type='clock_frozen',L=4.5,cols=7,rows=7,pal=((120,22,30),(252,240,226),(40,10,12),(255,200,80)),h1="ONE CLOCK IS BROKEN",h2="FIND THE FROZEN CLOCK",voice='5jl7gb-9487a3a6',name='frozenclock_crimson'),
 dict(n=8,type='arrow',L=5.5,cols=8,rows=8,pal=((190,236,214),(250,255,250),(16,30,26),(230,70,90)),h1="THIS ONE FOOLS PEOPLE",h2="WHICH ARROW SPINS THE OTHER WAY?",voice='glf53f-c7232195',name='arrow_mint'),
 dict(n=9,type='bulb',L=6.5,cols=7,rows=8,pal=((226,206,170),(246,238,218),(20,18,16),(205,120,10)),h1="CAN YOU BEAT THE LOOP?",h2="FIND THE DARK BULB",voice='ukj0jr-65b195f0',name='bulb_tan'),
]
BGR=lambda c:(c[2],c[1],c[0])
def fc(f,cx,cy,r,col,th=-1):
    cv2.circle(f,(int(cx*16),int(cy*16)),int(r*16),col,th if th<0 else int(th*16) if False else th,cv2.LINE_AA,4)
def fl(f,x0,y0,x1,y1,col,th):
    cv2.line(f,(int(x0*16),int(y0*16)),(int(x1*16),int(y1*16)),col,th,cv2.LINE_AA,4)
def lum(c): return 0.299*c[0]+0.587*c[1]+0.114*c[2]
def build(c):
    BG,CELL,INK,ACC=c['pal']; tc=(244,240,222) if lum(BG)<140 else INK
    cols,rows=c['cols'],c['rows']; g=8
    cs=int(min((940-(cols-1)*g)/cols,(950-(rows-1)*g)/rows)); c['cs']=cs
    gw=cols*cs+(cols-1)*g; X0=(W-gw)//2+22; Y0=600
    img=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(img)
    d.text((W//2,215),c['h1'],font=fit(c['h1'],1000,118),fill=tc,anchor='mm')
    d.text((W//2,345),c['h2'],font=fit(c['h2'],1000,70),fill=ACC if lum(BG)<140 else INK,anchor='mm')
    pill=INK if lum(BG)>=140 else (244,240,222); ptxt=BG if lum(BG)>=140 else INK
    d.rounded_rectangle((150,410,930,466),radius=28,fill=pill)
    d.text((W//2,438),"COMMENT ITS SPOT  (EXAMPLE: C4)",font=font(32),fill=ptxt,anchor='mm')
    clock=c['type'].startswith('clock'); centers=[]
    for r in range(rows):
        d.text((X0-30,Y0+r*(cs+g)+cs//2),str(r+1),font=font(34),fill=tc,anchor='mm')
        for k in range(cols):
            x=X0+k*(cs+g); y=Y0+r*(cs+g)
            d.rounded_rectangle((x,y,x+cs,y+cs),radius=int(cs*0.14),fill=CELL)
            cx,cy=x+cs//2,y+cs//2; centers.append((cx,cy))
            if clock:
                R=cs*0.44; d.ellipse((cx-R,cy-R,cx+R,cy+R),outline=INK,width=max(3,cs//30))
                for q in range(12):
                    a=q*math.pi/6; l=cs*(0.085 if q%3==0 else 0.045)
                    d.line((cx+math.sin(a)*(R-l-3),cy-math.cos(a)*(R-l-3),cx+math.sin(a)*(R-3),cy-math.cos(a)*(R-3)),fill=INK,width=3 if q%3==0 else 2)
    for k in range(cols): d.text((X0+k*(cs+g)+cs//2,Y0-30),"ABCDEFGH"[k],font=font(34),fill=tc,anchor='mm')
    d.text((W//2,1700),"COMMENT YOUR ANSWER",font=font(64),fill=tc,anchor='mm')
    return np.array(img)[:,:,::-1].copy(),centers
def draw(f,centers,c,sp,u):
    BG,CELL,INK,ACC=c['pal']; INKB=BGR(INK); ACCB=BGR(ACC); cs=c['cs']; L=c['L']; t=c['type']
    th=max(2,int(cs*0.03)); GR=BGR((176,182,176))
    mrev=max(2,round(4*L/3)); hrev=max(1,round(L/3)); rev=max(1,round(L/3)); cyc=max(2,round(L))
    for i,(cx,cy) in enumerate(centers):
        odd=(i==sp['odd']); p=sp['ph'][i]
        if t.startswith('clock'):
            k=0 if odd else 1
            fl(f,cx,cy,cx+math.sin(2*math.pi*(p[1]+k*hrev*u))*cs*0.24,cy-math.cos(2*math.pi*(p[1]+k*hrev*u))*cs*0.24,INKB,th+2)
            a=2*math.pi*(p[0]+k*mrev*u); fl(f,cx,cy,cx+math.sin(a)*cs*0.36,cy-math.cos(a)*cs*0.36,INKB,th)
            fc(f,cx,cy,cs*0.03,ACCB)
        elif t=='arrow':
            k=-1 if odd else 1; a=2*math.pi*(p[0]+k*rev*u); Ln=cs*0.34
            ex,ey=cx+math.sin(a)*Ln,cy-math.cos(a)*Ln
            fl(f,cx,cy,ex,ey,INKB,th+2)
            for da in (2.6,-2.6): fl(f,ex,ey,ex+math.sin(a+da)*cs*0.15,ey-math.cos(a+da)*cs*0.15,INKB,th+2)
        elif t=='bulb':
            on=(not odd) and (((u*cyc+p[0])%1.0)<0.5)
            if on:
                fc(f,cx,cy,cs*0.36,BGR((255,225,130))); fc(f,cx,cy,cs*0.27,BGR((255,170,30)))
            else: fc(f,cx,cy,cs*0.27,BGR((92,98,98)))
            fc(f,cx,cy,cs*0.27,INKB,th)
        elif t=='orbit':
            k=-1 if odd else 1; a=2*math.pi*(p[0]+k*rev*u); R=cs*0.32
            fc(f,cx,cy,R,GR,2); fc(f,cx+math.sin(a)*R,cy-math.cos(a)*R,cs*0.09,INKB); fc(f,cx,cy,cs*0.035,ACCB)
        elif t=='pulse':
            r=cs*0.30 if odd else cs*(0.2+0.1*math.sin(2*math.pi*(cyc*u+p[0])))
            fc(f,cx,cy,r,INKB); fc(f,cx,cy,cs*0.05,ACCB)
        elif t=='spinner':
            k=-1 if odd else 1
            for j in range(3):
                a=2*math.pi*(p[0]+k*rev*u)+j*2*math.pi/3; ex,ey=cx+math.sin(a)*cs*0.34,cy-math.cos(a)*cs*0.34
                fl(f,cx,cy,ex,ey,INKB,th); fc(f,ex,ey,cs*0.07,INKB if j else ACCB)
            fc(f,cx,cy,cs*0.04,ACCB)
        elif t=='bounce':
            cc=max(2,round(cyc*2/3)) if odd else cyc
            y=cy+cs*0.30-cs*0.60*abs(math.sin(math.pi*(cc*u+p[0])))
            fl(f,cx-cs*0.3,cy+cs*0.38,cx+cs*0.3,cy+cs*0.38,GR,2); fc(f,cx,y,cs*0.1,INKB)
def answer(sp,c): return "ABCDEFGH"[sp['odd']%c['cols']]+str(sp['odd']//c['cols']+1)
def render(c):
    out=f"s1214_{c['n']:02d}_{c['name']}"
    if os.path.exists(out+'.mp4'): return
    bg,centers=build(c); r=random.Random(500+c['n']); N=int(round(c['L']*FPS))
    sp=dict(odd=r.randrange(c['cols']*c['rows']),ph=[(r.random(),r.random()) for _ in range(c['cols']*c['rows'])])
    c['ans']=answer(sp,c)
    p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','20','-preset','veryfast','-pix_fmt','yuv420p',out+'_v.mp4'],stdin=subprocess.PIPE)
    for k in range(N):
        f=bg.copy(); draw(f,centers,c,sp,k/N); p.stdin.write(f.tobytes())
    p.stdin.close(); assert p.wait()==0
    # audio
    src=glob.glob(VD+f"*{c['voice']}.wav")[0]; L=c['L']
    pr=subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',src],capture_output=True,text=True)
    vlen=float(pr.stdout)-0.1
    tempo=max(1.0,min(1.3,vlen/(L-0.3)))
    # ticks track
    SR=32000; tr=np.zeros(int(L*SR)); t=np.arange(int(0.03*SR))/SR
    tk=0.10*np.sin(2*np.pi*1800*t)*np.exp(-t*140)
    for s in range(1,int(L)+1):
        i=int(s*SR)-int(0.03*SR)*0
        if i+len(tk)<=len(tr) and s<L: tr[i:i+len(tk)]+=tk
    w=wave.open(out+'_tk.wav','wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(tr,-1,1)*32000).astype(np.int16).tobytes()); w.close()
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',src,'-i',out+'_tk.wav','-filter_complex',
      f"[0:a]silenceremove=start_periods=1:start_threshold=-45dB,atempo={tempo:.3f},afade=t=in:d=0.01,adelay=60|60,apad=whole_dur={L},atrim=0:{L},aformat=sample_rates=44100:channel_layouts=mono,volume=1.0[v];[1:a]aformat=sample_rates=44100:channel_layouts=mono[t];[v][t]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[a]",
      '-map','[a]','-c:a','aac','-b:a','128k',out+'_a.m4a'],check=True)
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',out+'_v.mp4','-i',out+'_a.m4a','-map','0:v','-map','1:a','-c:v','copy','-c:a','copy','-t',str(L),'-movflags','+faststart',out+'.mp4'],check=True)
    for s in ('_v.mp4','_a.m4a','_tk.wav'): os.remove(out+s)
    print(c['n'],c['name'],c['L'],'tempo',round(tempo,2),'answer',c['ans'],flush=True)
if __name__=='__main__':
    with Pool(2) as pool: pool.map(render,CFG)
