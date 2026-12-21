"""Low-poly character skit (reference: 3D humor skits). Voice from Kokoro (local), word-chunk captions with a red highlight.
render_skit(script, out, seed): script = list of lines; mark the highlighted word with *star*."""
import sys, os, re, math, random, wave, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0,os.path.dirname(__file__))
import styles, audio
W,H,FPS=1080,1920,30
MODEL='/tmp/tts/kokoro-v1.0.onnx'; VOICES='/tmp/tts/voices-v1.0.bin'
def pf(sz): return ImageFont.truetype('/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf',sz)
_K=None
def tts(text,voice='am_michael',speed=1.05):
    global _K
    if _K is None:
        from kokoro_onnx import Kokoro; _K=Kokoro(MODEL,VOICES)
    a,sr=_K.create(text,voice=voice,speed=speed,lang='en-us'); return np.asarray(a,np.float32),sr
def P(pts): return np.round(np.array(pts,np.float32)*16).astype(np.int32)
def poly(f,pts,col): cv2.fillPoly(f,[P(pts)],col,cv2.LINE_AA,4)
def background(theme):
    f=np.zeros((H,W,3),np.uint8); wall,win=theme['wall'],theme['win']; f[:]=wall[::-1]
    # window
    cv2.rectangle(f,(110,300),(520,760),(90,60,40)[::-1],-1); cv2.rectangle(f,(130,320),(500,740),win[::-1],-1)
    cv2.rectangle(f,(310,320),(320,740),(90,60,40)[::-1],-1); cv2.rectangle(f,(130,525),(500,535),(90,60,40)[::-1],-1)
    cv2.circle(f,(210,400),52,(255,250,225)[::-1],-1)
    # poster
    cv2.rectangle(f,(780,340),(990,620),(70,60,50)[::-1],-1); cv2.rectangle(f,(796,356),(974,604),theme['poster'][::-1],-1)
    poly(f,[(796,604),(880,470),(930,540),(974,490),(974,604)],(60,110,80)[::-1])
    # desk + laptop
    cv2.rectangle(f,(0,1120),(W,H),theme['desk'][::-1],-1); cv2.rectangle(f,(0,1120),(W,1146),tuple(int(c*0.8) for c in theme['desk'])[::-1],-1)
    return f
DEF=dict(skin=(224,172,132),hair=(88,56,38),shirt=(122,170,142),beard=True,glasses=False,tie=False,brow=0)
def face(f,cx,cy,amp,blink,t,st=DEF):
    sk=st['skin']; sk2=tuple(int(c*0.9) for c in sk); sk3=tuple(min(255,int(c*1.06)) for c in sk)
    pts=[(cx-120,cy-80),(cx-70,cy-140),(cx+70,cy-140),(cx+120,cy-80),(cx+130,cy+20),(cx+85,cy+120),(cx,cy+150),(cx-85,cy+120),(cx-130,cy+20)]
    poly(f,pts,sk[::-1])
    poly(f,[pts[0],pts[1],(cx,cy-20),pts[8]],sk3[::-1]); poly(f,[pts[3],pts[4],pts[5],(cx,cy-20)],sk2[::-1]); poly(f,[(cx,cy-20),pts[5],pts[6],pts[7],pts[8]],sk[::-1])
    poly(f,[(cx-130,cy+20),(cx-85,cy+120),(cx,cy+150),(cx+85,cy+120),(cx+130,cy+20),(cx+95,cy+70),(cx,cy+95),(cx-95,cy+70)],(92,60,40)[::-1] if st['beard'] else sk[::-1])   # beard
    hair=st['hair']; poly(f,[(cx-135,cy-70),(cx-80,cy-175),(cx+60,cy-180),(cx+135,cy-60),(cx+100,cy-95),(cx,cy-120),(cx-100,cy-100)],hair[::-1])
    for sx in (-1,1):
        ex=cx+sx*52; ey=cy-20
        if blink: cv2.line(f,(ex-18,ey),(ex+18,ey),(40,30,25)[::-1],4,cv2.LINE_AA)
        else:
            cv2.ellipse(f,(ex,ey),(20,14),0,0,360,(250,250,250)[::-1],-1,cv2.LINE_AA); cv2.circle(f,(ex+sx*3,ey),8,(35,28,24)[::-1],-1,cv2.LINE_AA)
        cv2.line(f,(ex-22,ey-30-int(4*math.sin(t*3))-sx*st['brow']),(ex+22,ey-24+sx*st['brow']),(70,44,30)[::-1],7,cv2.LINE_AA)
        if st['glasses']: cv2.circle(f,(ex,ey),30,(30,30,30)[::-1],4,cv2.LINE_AA)
    poly(f,[(cx,cy-10),(cx-16,cy+40),(cx+16,cy+40)],sk2[::-1])
    mh=int(6+amp*26); cv2.ellipse(f,(cx,cy+78),(32,mh),0,0,360,(60,25,25)[::-1],-1,cv2.LINE_AA)
    if mh>14: cv2.ellipse(f,(cx,cy+78-mh+8),(24,6),0,0,360,(245,245,245)[::-1],-1,cv2.LINE_AA)
def character(f,t,amp,gest,st=DEF):
    bob=int(8*math.sin(t*4)); cx=540+int(26*math.sin(t*1.6)); cy=760+bob   # character sways, camera does not
    poly(f,[(cx-210,1135),(cx-190,990),(cx-100,930),(cx+100,930),(cx+190,990),(cx+210,1135)],st['shirt'][::-1])     # shirt
    poly(f,[(cx-100,930),(cx-55,985),(cx+55,985),(cx+100,930)],(255,255,255)[::-1] if st['tie'] else (100,146,120)[::-1])
    poly(f,[(cx-45,880),(cx+45,880),(cx+55,950),(cx-55,950)],tuple(int(c*0.9) for c in st['skin'])[::-1])   # neck
    sw=math.sin(t*9)*gest
    poly(f,[(cx+190,990),(cx+250,1000),(cx+300+sw*40,860-gest*90),(cx+240+sw*40,840-gest*90)],st['shirt'][::-1])    # raised arm
    cv2.circle(f,(int(cx+270+sw*40),int(840-gest*90)),34,st['skin'][::-1],-1,cv2.LINE_AA)
    poly(f,[(cx-190,990),(cx-250,1000),(cx-255,1120),(cx-195,1120)],tuple(int(c*0.92) for c in st['shirt'])[::-1])
    if st['tie']: poly(f,[(cx-14,950),(cx+14,950),(cx+22,1120),(cx,1135),(cx-22,1120)],(200,40,50)[::-1])
    face(f,cx,cy,amp,(int(t*10)%37)==0,t,st)
KEY=(255,0,255)
def sprite(t,amp,gest,st):
    cv=np.zeros((H,W,3),np.uint8); cv[:]=KEY; character(cv,t,amp,gest,st)
    sp=cv[560:1146,180:900]; m=(np.abs(sp.astype(int)-np.array(KEY)).sum(2)>60).astype(np.uint8)*255
    return sp,m
def paste(f,sp,m,cx,bottom,sc):
    h,w=sp.shape[:2]; nw,nh=int(w*sc),int(h*sc); a=cv2.resize(sp,(nw,nh),interpolation=cv2.INTER_AREA); mm=cv2.resize(m,(nw,nh),interpolation=cv2.INTER_AREA)[...,None]/255.0
    x0,y0=int(cx-nw/2),int(bottom-nh); xa,ya=max(0,x0),max(0,y0); xb,yb=min(W,x0+nw),min(H,y0+nh)
    f[ya:yb,xa:xb]=(f[ya:yb,xa:xb]*(1-mm[ya-y0:yb-y0,xa-x0:xb-x0])+a[ya-y0:yb-y0,xa-x0:xb-x0]*mm[ya-y0:yb-y0,xa-x0:xb-x0]).astype(np.uint8)
CO=[dict(skin=(200,140,100),hair=(40,30,26),shirt=(40,44,60),beard=False,glasses=True,tie=True,brow=5),dict(skin=(236,196,160),hair=(150,110,70),shirt=(70,80,110),beard=False,glasses=False,tie=True,brow=-4),dict(skin=(214,160,120),hair=(60,40,30),shirt=(110,70,120),beard=True,glasses=True,tie=False,brow=2)]
def meeting_bg():
    f=np.zeros((H,W,3),np.uint8); f[:]=(226,226,232)[::-1]; f[1146:]=(96,112,150)[::-1]
    cv2.rectangle(f,(520,200),(1020,620),(110,110,120)[::-1],-1); cv2.rectangle(f,(534,214),(1006,606),(250,250,252)[::-1],-1)
    im=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)); ImageDraw.Draw(im).text((770,250),'Q4 NUMBERS & PROJECTIONS',font=pf(24),fill=(120,120,130),anchor='mm'); f=cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR)
    for i,(h,c) in enumerate(((150,(90,140,230)),(230,(90,140,230)),(110,(90,140,230)),(300,(230,70,70)))): cv2.rectangle(f,(580+i*95,580-h),(640+i*95,580),c[::-1],-1)
    return f
def meeting_front(f):
    poly(f,[(0,1010),(W,1010),(W,1060),(0,1060)],(226,176,112)[::-1]); cv2.rectangle(f,(0,1060),(W,1146),(172,122,72)[::-1],-1)
    cv2.rectangle(f,(640,975),(760,1012),(60,60,80)[::-1],-1); cv2.rectangle(f,(930,985),(956,1012),(220,40,50)[::-1],-1)
def chunks(line):
    words=line.split(); out=[]; cur=[]
    for w in words:
        cur.append(w)
        if len(cur)>=3 or w.endswith(('.',',','?','!')): out.append(' '.join(cur)); cur=[]
    if cur: out.append(' '.join(cur))
    return out
def caption(f,text):
    im=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)); d=ImageDraw.Draw(im); font=pf(76)
    words=text.upper().split(); ws=[]; 
    for w in words: ws.append((w.strip('*'),w.startswith('*') or w.endswith('*')))
    sp=24; tot=sum(d.textlength(w,font=font) for w,_ in ws)+sp*(len(ws)-1)
    if tot>960: font=pf(int(76*960/tot)); tot=sum(d.textlength(w,font=font) for w,_ in ws)+sp*(len(ws)-1)
    x=540-tot/2; y=1262
    for w,hl in ws:
        wl=d.textlength(w,font=font)
        if hl: d.rounded_rectangle((x-14,y-52,x+wl+14,y+52),radius=10,fill=(228,40,60))
        d.text((x,y),w,font=font,fill=(255,255,255),anchor='lm',stroke_width=0 if hl else 6,stroke_fill=(20,20,30)); x+=wl+sp
    return cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR)
THEMES=[dict(wall=(186,200,218),win=(150,205,245),poster=(215,225,235),desk=(150,105,72)),dict(wall=(222,196,170),win=(160,210,240),poster=(235,225,205),desk=(98,70,52)),dict(wall=(120,150,190),win=(120,170,225),poster=(200,215,230),desk=(60,60,80))]
def render_skit(script,out,seed=1,voice='am_michael',speed=1.18,gap=0.18,scene='desk'):
    r=random.Random(seed); SR=24000; segs=[]; parts=[]; t=0.0
    for line in script:
        clean=line.replace('*','')
        a,sr=tts(clean,voice,speed); 
        if sr!=SR: a=np.interp(np.linspace(0,len(a),int(len(a)*SR/sr)),np.arange(len(a)),a)
        ch=chunks(line); n=[len(c.replace('*','')) for c in ch]; dur=len(a)/SR
        st=t; 
        for c,k in zip(ch,n): segs.append((st,st+dur*k/sum(n),c)); st+=dur*k/sum(n)
        parts.append((t,a)); t+=dur+gap
    L=math.ceil(t+0.3); sp=np.zeros(int(L*SR))
    for st,a in parts: sp[int(st*SR):int(st*SR)+len(a)]+=a
    env=np.abs(sp); k=int(SR/FPS); amp=np.array([min(1,env[i*k:(i+1)*k].mean()*9) for i in range(int(L*FPS))])
    theme=THEMES[seed%len(THEMES)]; bg=background(theme) if scene=='desk' else meeting_bg()
    def frame(u,i):
        tt=i/FPS; f=bg.copy(); a=amp[min(i,len(amp)-1)]
        gest=1.0 if any(s<=tt<e and idx%3==1 for idx,(s,e,_) in enumerate(segs)) else 0.0
        if scene=='desk': character(f,tt,a,gest)
        else:
            for j,cx in enumerate((640,850,1000)):
                sp_,m_=sprite(tt+j,0,0,CO[j]); paste(f,sp_,m_,cx,1080,0.46)
            meeting_front(f); sp_,m_=sprite(tt,a,gest,dict(DEF,tie=False)); paste(f,sp_,m_,370+int(14*math.sin(tt*1.6)),1150,1.0)
        cap=next((c for s,e,c in segs if s<=tt<e),None)
        if cap: f=caption(f,cap)
        return f   # camera is locked: one fixed frame, only the character moves
    mix=sp/(np.abs(sp).max()+1e-9)*0.9; w=out+'_m.wav'; wf=wave.open(w,'wb'); wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes((np.clip(mix,-1,1)*32000).astype(np.int16).tobytes()); wf.close()
    styles.encode(out,L,frame,wav=w,bbox=False,vol=1.0); return L
if __name__=='__main__':
    render_skit(["My boss asked me","where I see myself in *five* years.","I said, *Friday*.","He wrote it down as a *five year plan*."],sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 1)
