import numpy as np, cv2, math, subprocess, sys, random, os, json
from PIL import Image, ImageDraw, ImageFont
from multiprocessing import Pool
W,H,FPS=1280,720,20
LOOP=3.0; NF=int(LOOP*FPS)
BG=(12,52,58); CELL=(238,244,230); INK=(18,24,26); AMB=(255,184,60); TXT=(244,240,222)
F='/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'
def font(s): return ImageFont.truetype(F,s)
COLS,ROWS=12,6; CS=80; G=5
X0=(W-(COLS*CS+(COLS-1)*G))//2+14; Y0=140
NP=27
ORDER=['clock_back','arrow','bulb','orbit','pulse','spinner','bounce','clock_frozen']
PROMPT={'clock_back':'FIND THE CLOCK THAT RUNS BACKWARDS','clock_frozen':'FIND THE CLOCK THAT IS FROZEN','arrow':'FIND THE ARROW SPINNING THE OTHER WAY','bulb':'FIND THE BULB THAT NEVER LIGHTS UP','orbit':'FIND THE DOT ORBITING THE OTHER WAY','pulse':'FIND THE CIRCLE THAT NEVER PULSES','spinner':'FIND THE SPINNER GOING THE OTHER WAY','bounce':'FIND THE BALL BOUNCING SLOWER'}
def ptype(n):
    seq=[]; r=random.Random(77)
    while len(seq)<NP:
        o=ORDER[:]; r.shuffle(o)
        if seq and o[0]==seq[-1]: o.reverse()
        seq+=o
    return seq[n-1]
def spec(n):
    r=random.Random(1000+n)
    t=ptype(n)
    odd=r.randrange(COLS*ROWS)
    return dict(n=n,type=t,odd=odd,ph=[(r.random(),r.random()) for _ in range(COLS*ROWS)])
def answer(odd): return "ABCDEFGHIJKL"[odd%COLS]+str(odd//COLS+1)
def fit(t,maxw,start):
    s=start
    while font(s).getlength(t)>maxw: s-=2
    return font(s)
def base(n,prompt,bottom,hook=False,clock=True):
    img=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(img)
    centers=[]
    for r in range(ROWS):
        d.text((X0-30,Y0+r*(CS+G)+CS//2),str(r+1),font=font(22),fill=TXT,anchor='mm')
        for c in range(COLS):
            x=X0+c*(CS+G); y=Y0+r*(CS+G)
            d.rounded_rectangle((x,y,x+CS,y+CS),radius=12,fill=CELL)
            cx,cy=x+CS//2,y+CS//2; centers.append((cx,cy))
            if clock: d.ellipse((cx-35,cy-35,cx+35,cy+35),outline=INK,width=3)
            for k in (range(12) if clock else []):
                a=k*math.pi/6; l=7 if k%3==0 else 4
                d.line((cx+math.sin(a)*(35-l-2),cy-math.cos(a)*(35-l-2),cx+math.sin(a)*33,cy-math.cos(a)*33),fill=INK,width=2)
    for c in range(COLS):
        d.text((X0+c*(CS+G)+CS//2,Y0-16),"ABCDEFGHIJKL"[c],font=font(22),fill=TXT,anchor='mm')
    if prompt:
        d.text((W//2,42),prompt,font=fit(prompt,1180,50),fill=TXT,anchor='mm')
        d.text((W//2,84),f"PUZZLE {n} OF {NP}",font=font(28),fill=AMB,anchor='mm')
    d.text((W//2,Y0+ROWS*(CS+G)+40),bottom,font=fit(bottom,1180,36),fill=TXT,anchor='mm')
    return np.array(img)[:,:,::-1].copy(),centers
def hand(f,cx,cy,ang,l,th,col):
    cv2.line(f,(int(cx*16),int(cy*16)),(int((cx+math.sin(ang)*l)*16),int((cy-math.cos(ang)*l)*16)),col,th,cv2.LINE_AA,4)
BGR=lambda c:c[::-1]
def draw_clocks(f,centers,sp,u):
    t=sp['type']; INKB=BGR(INK); AMBB=BGR((230,140,0))
    for i,(cx,cy) in enumerate(centers):
        odd=(i==sp['odd']); p=sp['ph'][i]
        if t.startswith('clock'):
            k=1; mrev=4; hrev=1
            if odd:
                if t=='clock_back': k=-1
                else: k=0
            hand(f,cx,cy,2*math.pi*(p[1]+k*hrev*u),19,3,INKB)
            hand(f,cx,cy,2*math.pi*(p[0]+k*mrev*u),28,2,INKB)
            cv2.circle(f,(cx,cy),3,AMBB,-1,cv2.LINE_AA)
        elif t=='arrow':
            k=-1 if odd else 1; a=2*math.pi*(p[0]+k*u)
            ex,ey=cx+math.sin(a)*30,cy-math.cos(a)*30
            hand(f,cx,cy,a,30,4,INKB)
            for da in (2.5,-2.5):
                hx,hy=ex+math.sin(a+da)*12,ey-math.cos(a+da)*12
                cv2.line(f,(int(ex),int(ey)),(int(hx),int(hy)),INKB,4,cv2.LINE_AA)
        elif t=='bulb':
            on=(not odd) and (((u*3+p[0])%1.0)<0.5)
            if on:
                cv2.circle(f,(cx,cy),30,BGR((255,220,120)),-1,cv2.LINE_AA)
                cv2.circle(f,(cx,cy),22,BGR((255,170,30)),-1,cv2.LINE_AA)
            else:
                cv2.circle(f,(cx,cy),22,BGR((90,96,96)),-1,cv2.LINE_AA)
            cv2.circle(f,(cx,cy),22,INKB,2,cv2.LINE_AA)
        elif t=='orbit':
            k=-1 if odd else 1; a=2*math.pi*(p[0]+k*u)
            cv2.circle(f,(cx,cy),28,BGR((190,196,188)),2,cv2.LINE_AA)
            cv2.circle(f,(int(cx+math.sin(a)*28),int(cy-math.cos(a)*28)),8,INKB,-1,cv2.LINE_AA)
            cv2.circle(f,(cx,cy),4,AMBB,-1,cv2.LINE_AA)
        elif t=='pulse':
            r=24 if odd else 17+9*math.sin(2*math.pi*(3*u+p[0]))
            cv2.circle(f,(cx*16,cy*16),int(r*16),INKB,-1,cv2.LINE_AA,4)
            cv2.circle(f,(cx,cy),6,AMBB,-1,cv2.LINE_AA)
        elif t=='spinner':
            k=-1 if odd else 1
            for j in range(3):
                a=2*math.pi*(p[0]+k*u*1)+j*2*math.pi/3
                ex,ey=cx+math.sin(a)*30,cy-math.cos(a)*30
                cv2.line(f,(cx,cy),(int(ex),int(ey)),INKB,3,cv2.LINE_AA)
                cv2.circle(f,(int(ex),int(ey)),6,INKB if j else AMBB,-1,cv2.LINE_AA)
            cv2.circle(f,(cx,cy),4,AMBB,-1,cv2.LINE_AA)
        elif t=='bounce':
            cyc=2 if odd else 3
            y=cy+26-52*abs(math.sin(math.pi*(cyc*u+p[0])))
            cv2.line(f,(cx-26,cy+34),(cx+26,cy+34),BGR((190,196,188)),2,cv2.LINE_AA)
            cv2.circle(f,(cx,int(y)),9,INKB,-1,cv2.LINE_AA)
def writer(path):
    return subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-vf','scale=960:540:flags=lanczos','-c:v','libx264','-crf',CRF,'-preset','slow','-tune','animation','-g',str(NF),'-keyint_min',str(NF),'-sc_threshold','0','-pix_fmt','yuv420p',path+'.part.mp4'],stdin=subprocess.PIPE)
CRF='30'
def render(n):
    sp=spec(n)
    clk=sp['type'].startswith('clock')
    bgA,centers=base(n,PROMPT[sp['type']],"COMMENT YOUR ANSWER  (EXAMPLE: C4)",clock=clk)
    bgB,_=base(n,PROMPT[sp['type']],f"ANSWER: {answer(sp['odd'])}",clock=clk)
    for tag,bg in (('A',bgA),('B',bgB)):
        out=f'clips/p{n:02d}{tag}.mp4'
        if os.path.exists(out): continue
        p=writer(out)
        for k in range(NF):
            f=bg.copy(); draw_clocks(f,centers,sp,k/NF)
            if tag=='B':
                cx,cy=centers[sp['odd']]; cv2.circle(f,(cx,cy),50,BGR(AMB),5,cv2.LINE_AA)
            p.stdin.write(f.tobytes())
        p.stdin.close(); assert p.wait()==0; os.rename(out+'.part.mp4',out)
def hook():
    out='clips/hook.mp4'
    if os.path.exists(out): return
    sp=spec(1); sp['type']='clock_back'; bg,centers=base(1,None,"",clock=True)
    ov=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(ov)
    d.rectangle((0,0,W,H),fill=(8,30,34,215))
    d.text((W//2,230),f"{NP} ODD ONE OUT PUZZLES",font=fit(f"{NP} ODD ONE OUT PUZZLES",1150,100),fill=TXT+(255,),anchor='mm')
    d.text((W//2,360),"45 SECONDS EACH",font=font(76),fill=AMB+(255,),anchor='mm')
    d.text((W//2,500),"CAN YOU FIND THEM ALL?",font=font(60),fill=TXT+(255,),anchor='mm')
    o=np.array(ov); a=o[:,:,3:4]/255.0
    p=writer(out); n4=4*FPS
    for k in range(n4):
        f=bg.copy(); draw_clocks(f,centers,sp,k/(3*FPS))
        f=(f*(1-a)+o[:,:,2::-1]*a).astype(np.uint8); p.stdin.write(f.tobytes())
    p.stdin.close(); assert p.wait()==0; os.rename(out+'.part.mp4',out)
if __name__=='__main__':
    os.makedirs('clips',exist_ok=True)
    if sys.argv[1]=='test':
        CRF=sys.argv[2]; render(1); print(os.path.getsize('clips/p01A.mp4'),os.path.getsize('clips/p01B.mp4'))
    else:
        CRF=sys.argv[2]
        hook()
        with Pool(2) as pool: pool.map(render,range(1,NP+1))
