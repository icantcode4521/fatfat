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
def face(f,cx,cy,amp,blink,t):
    sk=(224,172,132); sk2=(205,150,112); sk3=(236,188,150)
    pts=[(cx-120,cy-80),(cx-70,cy-140),(cx+70,cy-140),(cx+120,cy-80),(cx+130,cy+20),(cx+85,cy+120),(cx,cy+150),(cx-85,cy+120),(cx-130,cy+20)]
    poly(f,pts,sk[::-1])
    poly(f,[pts[0],pts[1],(cx,cy-20),pts[8]],sk3[::-1]); poly(f,[pts[3],pts[4],pts[5],(cx,cy-20)],sk2[::-1]); poly(f,[(cx,cy-20),pts[5],pts[6],pts[7],pts[8]],sk[::-1])
    poly(f,[(cx-130,cy+20),(cx-85,cy+120),(cx,cy+150),(cx+85,cy+120),(cx+130,cy+20),(cx+95,cy+70),(cx,cy+95),(cx-95,cy+70)],(92,60,40)[::-1])   # beard
    hair=(88,56,38); poly(f,[(cx-135,cy-70),(cx-80,cy-175),(cx+60,cy-180),(cx+135,cy-60),(cx+100,cy-95),(cx,cy-120),(cx-100,cy-100)],hair[::-1])
    for sx in (-1,1):
        ex=cx+sx*52; ey=cy-20
        if blink: cv2.line(f,(ex-18,ey),(ex+18,ey),(40,30,25)[::-1],4,cv2.LINE_AA)
        else:
            cv2.ellipse(f,(ex,ey),(20,14),0,0,360,(250,250,250)[::-1],-1,cv2.LINE_AA); cv2.circle(f,(ex+sx*3,ey),8,(35,28,24)[::-1],-1,cv2.LINE_AA)
        cv2.line(f,(ex-22,ey-30-int(4*math.sin(t*3))),(ex+22,ey-24),(70,44,30)[::-1],7,cv2.LINE_AA)
    poly(f,[(cx,cy-10),(cx-16,cy+40),(cx+16,cy+40)],sk2[::-1])
    mh=int(6+amp*26); cv2.ellipse(f,(cx,cy+78),(32,mh),0,0,360,(60,25,25)[::-1],-1,cv2.LINE_AA)
    if mh>14: cv2.ellipse(f,(cx,cy+78-mh+8),(24,6),0,0,360,(245,245,245)[::-1],-1,cv2.LINE_AA)
def character(f,t,amp,gest):
    bob=int(8*math.sin(t*4)); cx=540; cy=760+bob
    poly(f,[(cx-210,1135),(cx-190,990),(cx-100,930),(cx+100,930),(cx+190,990),(cx+210,1135)],(122,170,142)[::-1])     # shirt
    poly(f,[(cx-100,930),(cx-55,985),(cx+55,985),(cx+100,930)],(100,146,120)[::-1])
    poly(f,[(cx-45,880),(cx+45,880),(cx+55,950),(cx-55,950)],(205,150,112)[::-1])   # neck
    sw=math.sin(t*9)*gest
    poly(f,[(cx+190,990),(cx+250,1000),(cx+300+sw*40,860-gest*90),(cx+240+sw*40,840-gest*90)],(122,170,142)[::-1])    # raised arm
    cv2.circle(f,(int(cx+270+sw*40),int(840-gest*90)),34,(224,172,132)[::-1],-1,cv2.LINE_AA)
    poly(f,[(cx-190,990),(cx-250,1000),(cx-255,1120),(cx-195,1120)],(110,156,130)[::-1])
    face(f,cx,cy,amp,(int(t*10)%37)==0,t)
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
def render_skit(script,out,seed=1,voice='am_michael',speed=1.18,gap=0.18):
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
    theme=THEMES[seed%len(THEMES)]; bg=background(theme)
    def frame(u,i):
        tt=i/FPS; f=bg.copy(); a=amp[min(i,len(amp)-1)]
        gest=1.0 if any(s<=tt<e and idx%3==1 for idx,(s,e,_) in enumerate(segs)) else 0.0
        character(f,tt,a,gest)
        cap=next((c for s,e,c in segs if s<=tt<e),None)
        if cap: f=caption(f,cap)
        z=1.0+0.05*((tt%2.2)/2.2); M=np.float32([[z,0,540*(1-z)],[0,z,900*(1-z)]]); return cv2.warpAffine(f,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    audio.make(L,out+'_bed.wav',seed=seed); wf=wave.open(out+'_bed.wav'); bed=np.frombuffer(wf.readframes(wf.getnframes()),np.int16)/32000.0; wf.close(); os.remove(out+'_bed.wav')
    bed=np.interp(np.linspace(0,len(bed),int(L*SR)),np.arange(len(bed)),bed)*0.25
    mix=sp/(np.abs(sp).max()+1e-9)*0.8+bed; w=out+'_m.wav'; wf=wave.open(w,'wb'); wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes((np.clip(mix,-1,1)*32000).astype(np.int16).tobytes()); wf.close()
    styles.encode(out,L,frame,wav=w,bbox=False,vol=1.0); return L
if __name__=='__main__':
    render_skit(["My boss asked me","where I see myself in *five* years.","I said, *Friday*.","He wrote it down as a *five year plan*."],sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 1)
