"""Puzzle video styles copied from the owner's reference recordings. One style per day (rotating), 24 videos per day.
Each render_X(num, out, seed) -> answer string. 1080x1920, 30 fps."""
import sys, os, math, random, subprocess, wave, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0,os.path.dirname(__file__))
import audio, make_loop
W,H,FPS=1080,1920,30
G='/usr/share/fonts/truetype/google-fonts/'
def pf(sz,w='Bold'): return ImageFont.truetype(G+f'Poppins-{w}.ttf',sz)
S=0.903
def NX(sx): return (sx+45.6)/S      # reference screen -> reel coordinates
def NY(sy): return sy/S
P=lambda x,y:(int(round(x*16)),int(round(y*16)))
def txt(img,xy,s,f,fill,anchor='mm'): ImageDraw.Draw(img).text(xy,s,font=f,fill=fill,anchor=anchor)
def bgr(c): return (c[2],c[1],c[0])
def gradient(top,bot):
    t=np.linspace(0,1,H)[:,None,None]; a=np.array(top,np.float32)[None,None]; b=np.array(bot,np.float32)[None,None]
    return Image.fromarray(np.repeat((a+(b-a)*t).astype(np.uint8),W,1))
def encode(out,L,frame,wav=None,seed=1,vol=0.27,bbox=(0,0,W,H)):
    N=int(L*FPS)
    pr=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','20','-preset','veryfast','-pix_fmt','yuv420p',out+'_v.mp4'],stdin=subprocess.PIPE)
    for k in range(N): fr=frame(k/N,k); pr.stdin.write((fr if bbox is False else make_loop.safe_frame(fr,bbox)).tobytes())
    pr.stdin.close(); assert pr.wait()==0
    if wav is None: audio.ticks(L,out+'_t.wav',seed=seed)
    else: os.replace(wav,out+'_t.wav')
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',out+'_v.mp4','-i',out+'_t.wav','-filter_complex',f"[1:a]aformat=sample_rates=44100:channel_layouts=mono,volume={vol},alimiter=limit=0.95[a]",'-map','0:v','-map','[a]','-c:v','copy','-c:a','aac','-b:a','128k','-t',str(L),'-movflags','+faststart',out],check=True)
    os.remove(out+'_v.mp4'); os.remove(out+'_t.wav')

# ---------- 1. cream serif arrows (loopuzzle) ----------
def render_loop(num,out,seed): return make_loop.render(num,out,seed)

# ---------- 2. fans ----------
def render_fan(num,out,seed,L=10.0):
    r=random.Random(seed); cols,rows=8,9
    img=gradient((22,17,14),(12,9,8)); 
    txt(img,(540,NY(210)),'WHICH FAN',pf(92),(245,236,216)); txt(img,(540,NY(295)),'NEVER STOPS?',pf(92),(232,168,72))
    txt(img,(540,1590),'Comment its letter + number',pf(42,'Medium'),(245,236,216))
    bg=cv2.cvtColor(np.array(img),cv2.COLOR_RGB2BGR)
    px,py=110.4,112.4; x0,y0=153.5,476; R=52
    cells=[(c,rr) for c in range(cols) for rr in range(rows)]
    odd=r.randrange(len(cells)); ph={cl:r.uniform(0,360) for cl in cells}; stop={cl:r.uniform(0.35,0.6) for cl in cells}
    sgn={cl:1 for cl in cells}
    lab={cl:'ABCDEFGH'[cl[0]]+str(cl[1]+1) for cl in cells}
    base=bg.copy()
    for cl in cells:                                   # static: ring + hub label (drawn once)
        c,rr=cl; cx=x0+c*px; cy=y0+rr*py+(56 if c%2 else 0)
        cv2.circle(base,P(cx,cy),R*16,(40,66,100),2,cv2.LINE_AA,4)
    pil=Image.fromarray(cv2.cvtColor(base,cv2.COLOR_BGR2RGB))
    def frame(u,k):
        f=base.copy()
        for cl in cells:
            c,rr=cl; cx=x0+c*px; cy=y0+rr*py+(56 if c%2 else 0)
            if cl==odd: a=ph[cl]+u*360*5
            else:
                s=stop[cl]; a=ph[cl]+(360*5*(u-u*u/(2*s)) if u<s else 360*5*s/2)
            for i in range(4):
                ang=math.radians(a+90*i); col=(70,160,235) if i==0 else (200,225,240)
                tx,ty=cx+math.sin(ang)*R*0.86,cy-math.cos(ang)*R*0.86
                nx,ny=math.cos(ang),math.sin(ang); w=R*0.30
                poly=np.array([(cx+nx*7,cy+ny*7),(cx+math.sin(ang)*R*0.5+nx*w,cy-math.cos(ang)*R*0.5+ny*w),(tx,ty),(cx+math.sin(ang)*R*0.5-nx*w,cy-math.cos(ang)*R*0.5-ny*w),(cx-nx*7,cy-ny*7)])
                cv2.fillPoly(f,[np.round(poly*16).astype(np.int32)],col,cv2.LINE_AA,4)
            cv2.circle(f,P(cx,cy),15*16,(60,160,225),-1,cv2.LINE_AA,4)
        im=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)); d=ImageDraw.Draw(im)
        for cl in cells:
            c,rr=cl; cx=x0+c*px; cy=y0+rr*py+(56 if c%2 else 0); d.text((cx,cy),lab[cl],font=pf(14),fill=(40,25,10),anchor='mm')
        return cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR)
    encode(out,L,frame,bbox=(80,180,1000,1620),seed=seed); return lab[cells[odd]]

# ---------- 3. orbits ----------
def render_orbit(num,out,seed,L=8.0):
    r=random.Random(seed); cols,rows=15,17
    img=gradient((8,10,26),(12,12,34))
    txt(img,(540,NY(143)),'FIND THE ONE GOING BACKWARDS',pf(52),(255,255,255)); txt(img,(540,NY(201)),'Only one orbit moves the other way',pf(30,'Medium'),(190,190,225))
    bg=cv2.cvtColor(np.array(img),cv2.COLOR_RGB2BGR); px,py=65.3,66.4; x0,y0=81.5,500
    cols_=[(160,150,60),(150,90,200),(60,150,170)]  # BGR-ish ring colours
    cells=[(c,rr) for c in range(cols) for rr in range(rows)]; odd=r.randrange(len(cells))
    ph={cl:r.uniform(0,2*math.pi) for cl in cells}; rc={cl:r.choice(cols_) for cl in cells}
    for cl in cells:
        cx,cy=x0+cl[0]*px,y0+cl[1]*py; cv2.circle(bg,P(cx,cy),21*16,rc[cl],2,cv2.LINE_AA,4); cv2.circle(bg,P(cx,cy),2*16,(90,70,70),-1,cv2.LINE_AA,4)
    def frame(u,k):
        f=bg.copy()
        for i,cl in enumerate(cells):
            a=ph[cl]+(-1 if i==odd else 1)*2*math.pi*2*u; cx,cy=x0+cl[0]*px,y0+cl[1]*py
            x,y=cx+21*math.cos(a),cy+21*math.sin(a)
            cv2.circle(f,P(x,y),9*16,(120,100,90),-1,cv2.LINE_AA,4); cv2.circle(f,P(x,y),6*16,(255,255,255),-1,cv2.LINE_AA,4)
        return f
    encode(out,L,frame,bbox=(50,125,1030,1590),seed=seed); c,rr=cells[odd]; return 'ABCDEFGHIJKLMNO'[c]+str(rr+1)

# ---------- 4. sound hunt ----------
def render_sound(num,out,seed,L=10.0):
    r=random.Random(seed); SR=32000
    img=gradient((6,8,22),(10,12,30))
    txt(img,(540,420),'SOUND HUNT',pf(78),(255,255,255)); txt(img,(540,505),'Whose bat are you hearing?',pf(40),(240,176,60))
    txt(img,(540,1790),'Sound ON. Comment 1-12!',pf(40,'Medium'),(235,235,245))
    d=ImageDraw.Draw(img); CW=270; gx,gy=123,600; cellxy=[]
    shirts=[(230,90,200),(70,140,240),(250,170,50),(60,200,230),(240,80,80),(80,190,90)]
    for i in range(12):
        c,rr=i%3,i//3; x=gx+c*(CW+12); y=gy+rr*(CW+12); cellxy.append((x,y))
        d.rectangle((x,y,x+CW,y+CW),fill=(20,28,52),outline=(40,52,86),width=2); d.text((x+CW-24,y+24),str(i+1),font=pf(30),fill=(235,235,245),anchor='mm')
    bg=cv2.cvtColor(np.array(img),cv2.COLOR_RGB2BGR)
    odd=r.randrange(12); order=list(range(12)); r.shuffle(order); hit={cell:0.6+order[cell]*0.75 for cell in range(12)}
    col=[r.choice(shirts) for _ in range(12)]; skin=[r.choice([(240,190,150),(200,140,100),(150,100,70)]) for _ in range(12)]
    def frame(u,k):
        f=bg.copy(); t=u*L
        for i,(x,y) in enumerate(cellxy):
            bx,by=x+80,y+150; ph=t-hit[i]
            ang=-70 if ph<-0.5 else (-70+ (ph+0.5)*140 if ph<-0.0 else (70*max(0,1-ph*1.5)+(-0)*0))  # wind-up then swing
            ang=-60 if ph<-0.3 else (-60+(ph+0.3)/0.3*110 if ph<0 else max(50-ph*90,-60))
            a=math.radians(ang)
            cv2.line(f,P(bx,by+30),P(bx-14,by+78),bgr(col[i]),0 or 6,cv2.LINE_AA,4)  # legs
            cv2.line(f,P(bx,by+30),P(bx+14,by+78),bgr(col[i]),6,cv2.LINE_AA,4)
            cv2.rectangle(f,(int(bx-18),int(by-20)),(int(bx+18),int(by+34)),bgr(col[i]),-1)
            cv2.circle(f,P(bx,by-42),20*16,bgr(skin[i]),-1,cv2.LINE_AA,4)
            hx,hy=bx+14,by-4; ex,ey=hx+math.cos(a)*100,hy+math.sin(a)*100
            cv2.line(f,P(hx,hy),P(ex,ey),(120,170,215),7,cv2.LINE_AA,4)
            bx2,by2=x+CW-60,y+60
            if ph>0.05: bx2+=(ph-0.05)*260; by2-=(ph-0.05)*160
            if bx2<x+CW-4 and by2>y+4: cv2.circle(f,P(bx2,by2),8*16,(60,60,235),-1,cv2.LINE_AA,4)
        return f
    sig=np.zeros(int(L*SR)); t=np.arange(int(0.25*SR))/SR
    crack=(np.sin(2*np.pi*190*t)*np.exp(-t*30)*0.7+np.random.RandomState(seed).randn(len(t))*np.exp(-t*60)*0.8)
    i=int(hit[odd]*SR); sig[i:i+len(crack)]+=crack[:len(sig)-i]
    sig+=audio.suspense_bed(L,SR,seed)[:len(sig)]*0.15
    w=out+'_s.wav'; wf=wave.open(w,'wb'); wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes((np.clip(sig,-1,1)*32000).astype(np.int16).tobytes()); wf.close()
    encode(out,L,frame,bbox=(100,380,980,1830),wav=w,vol=0.8); return str(odd+1)

# ---------- 5. rainbow arrows (clockwise) ----------
def render_rainbow(num,out,seed,L=8.0):
    r=random.Random(seed); cols,rows=18,20
    img=gradient((6,6,18),(10,10,26))
    txt(img,(540,230),'Find which arrow is rotating',pf(46,'Medium'),(250,215,120)); txt(img,(540,295),'clockwise direction.',pf(46,'Medium'),(110,235,235))
    d=ImageDraw.Draw(img); px=53; x0,y0=90,400
    for c in range(cols): d.text((x0+c*px,y0-34),chr(65+c),font=pf(18),fill=(150,150,170),anchor='mm')
    for rr in range(rows): d.text((x0-44,y0+rr*px),str(rr+1),font=pf(18),fill=(150,150,170),anchor='mm')
    d.rectangle((120,1480,960,1490),fill=(25,50,70)); d.rectangle((120,1480,700,1490),fill=(60,200,230))
    txt(img,(540,1540),'15s TIMER  -  COMMENT ROW & COLUMN!',pf(28,'Medium'),(200,200,220))
    bg=cv2.cvtColor(np.array(img),cv2.COLOR_RGB2BGR)
    cells=[(c,rr) for c in range(cols) for rr in range(rows)]; odd=r.randrange(len(cells))
    pal=[(255,120,120),(120,220,120),(255,210,90),(230,120,255),(90,210,255),(255,150,60)]
    ph={cl:r.uniform(0,360) for cl in cells}; cc={cl:bgr(r.choice(pal)) for cl in cells}
    def frame(u,k):
        f=bg.copy()
        for i,cl in enumerate(cells):
            a=math.radians(ph[cl]+(1 if i==odd else -1)*360*u*(1)); cx,cy=x0+cl[0]*px,y0+cl[1]*px; dx,dy=math.sin(a),-math.cos(a); Lh=17
            tip=(cx+dx*Lh,cy+dy*Lh); tail=(cx-dx*Lh,cy-dy*Lh)
            cv2.line(f,P(*tail),P(*tip),cc[cl],3,cv2.LINE_AA,4)
            for s in (150,-150):
                b=a+math.radians(s); cv2.line(f,P(*tip),P(tip[0]+math.sin(b)*10,tip[1]-math.cos(b)*10),cc[cl],3,cv2.LINE_AA,4)
        return f
    encode(out,L,frame,bbox=(30,190,1050,1570),seed=seed); c,rr=cells[odd]; return chr(65+c)+str(rr+1)

# ---------- 6. cups ----------
def render_cups(num,out,seed,L=12.0):
    r=random.Random(seed)
    img=gradient((44,56,70),(30,38,50))
    txt(img,(540,NY(210)),'NO MERCY',pf(92),(255,255,255)); txt(img,(540,NY(295)),'KEEP YOUR EYES ON',pf(40,'Medium'),(235,235,240),'rm' ) if False else None
    d=ImageDraw.Draw(img); f1=pf(40,'Medium'); f2=pf(40); w1=d.textlength('KEEP YOUR EYES ON ',font=f1); w2=d.textlength('GOLD',font=f2); x=540-(w1+w2)/2
    d.text((x,NY(295)+6),'KEEP YOUR EYES ON ',font=f1,fill=(235,235,240),anchor='lm'); d.text((x+w1,NY(295)+6),'GOLD',font=f2,fill=(240,176,60),anchor='lm')
    txt(img,(540,1790),'Comment its number (1-12)',pf(40,'Medium'),(235,235,245))
    bg=cv2.cvtColor(np.array(img),cv2.COLOR_RGB2BGR)
    slots=[(270+270*(i%3),640+250*(i//3)) for i in range(12)]; ball=r.randrange(12)
    pos=list(range(12))                 # pos[cup]=slot
    sw=[]; t=2.0
    while t<L-2.2:
        a,b=r.sample(range(12),2); sw.append((t,a,b)); t+=0.5
    def slot_at(cup,tt):
        s=pos0[cup]
        return s
    # precompute cup trajectories
    cur=list(range(12)); traj={c:[(0,slots[c],slots[c])] for c in range(12)}  # (t, from,to)
    moves=[]
    for (t0,a,b) in sw:
        ca=cur.index(a); cb=cur.index(b); moves.append((t0,ca,cb,cur[ca],cur[cb])); cur[ca],cur[cb]=b,a
    # cur[cup]=slot ; moves hold cup ids and the slots they swap
    final=list(range(12)); ball_cup=ball
    cur2=list(range(12)); sched=[]
    for (t0,ca,cb,sa,sb) in moves: sched.append((t0,t0+0.4,ca,cb,sa,sb))
    for (_,_,ca,cb,sa,sb) in sched: final[ca]=sb; final[cb]=sa
    def cup_xy(cup,t):
        s=cup; 
        for (t0,t1,ca,cb,sa,sb) in sched:
            if cup in (ca,cb):
                if t>=t1: s=sb if cup==ca else sa
                elif t>=t0:
                    f=(t-t0)/(t1-t0); f=f*f*(3-2*f); fa,fb=(slots[sa],slots[sb]) if cup==ca else (slots[sb],slots[sa])
                    return (fa[0]+(fb[0]-fa[0])*f, fa[1]+(fb[1]-fa[1])*f-math.sin(f*math.pi)*(40 if cup==ca else -40)), True
        return slots[s],False
    def drawcup(f,x,y,lift):
        y-=lift; top=(x-62,y-74,x+62,y-58)
        poly=np.array([(x-62,y-66),(x+62,y-66),(x+84,y+72),(x-84,y+72)],np.float32)
        cv2.fillPoly(f,[np.round(poly*16).astype(np.int32)],(150,150,155),cv2.LINE_AA,4)
        cv2.fillPoly(f,[np.round((poly+[[18,0],[10,0],[0,0],[0,0]])*0+poly*16).astype(np.int32)],(150,150,155),cv2.LINE_AA,4)
        cv2.ellipse(f,P(x,y-66),(62*16,16*16),0,0,360,(235,235,240),-1,cv2.LINE_AA,4)
        cv2.ellipse(f,P(x,y+72),(84*16,12*16),0,0,180,(120,120,126),-1,cv2.LINE_AA,4)
    def frame(u,k):
        f=bg.copy(); t=u*L
        for cup in range(12):
            (x,y),mv=cup_xy(cup,t)
            lift=0
            if cup==ball_cup:
                lift=70 if 0.4<t<1.6 else 0
                if lift: cv2.circle(f,P(x,y+60),18*16,(60,176,240),-1,cv2.LINE_AA,4)
            drawcup(f,x,y,lift)
        cv2.putText if False else None
        im=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)); dd=ImageDraw.Draw(im)
        if t>L-2.0:
            for cup in range(12): 
                (x,y),_=cup_xy(cup,t); dd.text((x,y+10),str(slots.index((x,y))+1) if (x,y) in slots else '',font=pf(40),fill=(40,48,60),anchor='mm')
        return cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR)
    encode(out,L,frame,bbox=(100,150,980,1820),seed=seed); return str(final[ball_cup]+1)

STYLES=[('loop',render_loop),('fan',render_fan),('orbit',render_orbit),('sound',render_sound),('rainbow',render_rainbow),('cups',render_cups)]
HOOK={'loop':'One arrow is spinning the wrong way','fan':'Which fan never stops','orbit':'Find the one going backwards','sound':'Whose bat are you hearing','rainbow':'Find which arrow is rotating clockwise','cups':'Keep your eyes on the gold'}
if __name__=='__main__':
    name,num,out,seed=sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]); print(dict(STYLES)[name](num,out,seed))

# ---------- Christmas family (until 25 Dec): ornament / tree / snowflake ----------
def render_xmas(num,out,seed,L=8.0):
    kind=['ornament','tree','snow'][num%3]; r=random.Random(seed); cols,rows=6,9
    T={'ornament':('WHICH ORNAMENT','NEVER SWINGS?'),'tree':('WHICH TREE','NEVER BLINKS?'),'snow':('WHICH SNOWFLAKE','SPINS BACKWARDS?')}[kind]
    img=gradient((12,48,36),(6,26,20)); d=ImageDraw.Draw(img); rs=random.Random(7)
    for _ in range(90):
        x,y=rs.uniform(0,W),rs.uniform(0,H); rr=rs.choice([1.5,2,2.5,3]); d.ellipse((x-rr,y-rr,x+rr,y+rr),fill=(225,238,235))
    txt(img,(540,255),T[0],pf(86),(250,244,230)); txt(img,(540,350),T[1],pf(86),(238,184,70))
    px,py=140,116; x0=540-2.5*px; y0=520
    for c in range(cols): d.text((x0+c*px,y0-62),'ABCDEF'[c],font=pf(26),fill=(235,200,120),anchor='mm')
    for rr in range(rows): d.text((x0-78,y0+rr*py+(18 if kind=='ornament' else 0)),str(rr+1),font=pf(26),fill=(235,200,120),anchor='mm')
    txt(img,(540,1590),'Comment its letter + number',pf(44,'Medium'),(250,244,230))
    bg=cv2.cvtColor(np.array(img),cv2.COLOR_RGB2BGR)
    cells=[(c,rr) for c in range(cols) for rr in range(rows)]; odd=r.randrange(len(cells))
    ph={cl:r.uniform(0,2*math.pi) for cl in cells}; colr={cl:r.choice([(40,40,215),(60,170,235),(210,120,40),(60,60,230),(80,200,120)]) for cl in cells}
    def ornament(f,cx,cy,u,cl,isodd):
        a=0 if isodd else 0.55*math.sin(2*math.pi*2*u+ph[cl]); hx,hy=cx,cy-44
        bx,by=hx+math.sin(a)*52,hy+math.cos(a)*52
        cv2.line(f,P(hx,hy),P(bx,by),(200,215,220),2,cv2.LINE_AA,4)
        cv2.circle(f,P(bx,by+16),26*16,colr[cl],-1,cv2.LINE_AA,4); cv2.circle(f,P(bx-8,by+8),7*16,(235,240,255),-1,cv2.LINE_AA,4)
        cv2.rectangle(f,(int(bx-8),int(by-14)),(int(bx+8),int(by-4)),(70,175,225),-1)
    def tree(f,cx,cy,u,cl,isodd):
        for i,(w,yy) in enumerate(((22,-6),(30,14),(38,34))):
            cv2.fillPoly(f,[np.round(np.array([(cx,cy+yy-26),(cx-w,cy+yy+6),(cx+w,cy+yy+6)],np.float32)*16).astype(np.int32)],(40,120+i*15,40),cv2.LINE_AA,4)
        cv2.rectangle(f,(int(cx-5),int(cy+40)),(int(cx+5),int(cy+52)),(40,70,110),-1)
        cv2.circle(f,P(cx,cy-34),7*16,(60,200,240),-1,cv2.LINE_AA,4)
        for j,(dx,dy,c3) in enumerate(((-9,-8,(60,60,235)),(10,6,(60,200,240)),(-18,24,(235,140,60)),(16,30,(100,230,120)),(0,12,(240,240,250)))):
            on=True if isodd else math.sin(2*math.pi*3*u+ph[cl]+j*1.7)>0
            cv2.circle(f,P(cx+dx,cy+dy),5*16,c3 if on else (30,60,40),-1,cv2.LINE_AA,4)
    def snow(f,cx,cy,u,cl,isodd):
        a=(-1 if isodd else 1)*2*math.pi*u+ph[cl]
        for k in range(6):
            b=a+k*math.pi/3; dx,dy=math.cos(b),math.sin(b); e=(cx+dx*34,cy+dy*34)
            cv2.line(f,P(cx,cy),P(*e),(240,248,252),3,cv2.LINE_AA,4)
            for s_ in (0.55,0.8):
                m=(cx+dx*34*s_,cy+dy*34*s_)
                for sg in (1,-1):
                    bb=b+sg*0.9; cv2.line(f,P(*m),P(m[0]+math.cos(bb)*11,m[1]+math.sin(bb)*11),(240,248,252),2,cv2.LINE_AA,4)
    draw={'ornament':ornament,'tree':tree,'snow':snow}[kind]
    def frame(u,k):
        f=bg.copy()
        for i,cl in enumerate(cells): draw(f,x0+cl[0]*px,y0+cl[1]*py,u,cl,i==odd)
        return f
    encode(out,L,frame,bbox=(60,200,1020,1620),seed=seed); c,rr=cells[odd]; return 'ABCDEF'[c]+str(rr+1)
STYLES.append(('xmas',render_xmas)); HOOK['xmas']='Merry Christmas puzzle'

# ---------- more ideas (from owner's 2026-12-20 recording): teal orbits + spot the cheater ----------
def _labels(img,x0,y0,px,py,cols,rows,col=(150,160,175)):
    d=ImageDraw.Draw(img)
    for c in range(cols): d.text((x0+c*px,y0-52),chr(65+c),font=pf(22),fill=col,anchor='mm')
    for r in range(rows): d.text((x0-62,y0+r*py),str(r+1),font=pf(22),fill=col,anchor='mm')
def render_orbit2(num,out,seed,L=8.0):
    r=random.Random(seed); cols=rows=10; px=py=84; x0=540-4.5*px; y0=520
    img=gradient((16,64,72),(10,34,46)); txt(img,(540,230),'ONE ORBIT MOVES IN REVERSE',pf(44),(250,250,252)); txt(img,(540,300),'ONLY 1% CAN SPOT IT IN 30 SECONDS!',pf(26),(90,235,175))
    _labels(img,x0,y0,px,py,cols,rows); txt(img,(540,1480),'COMMENT THE COORDINATE',pf(24,'Medium'),(150,165,180))
    bg=cv2.cvtColor(np.array(img),cv2.COLOR_RGB2BGR)
    cells=[(c,rr) for c in range(cols) for rr in range(rows)]; odd=r.randrange(len(cells)); pal=[(200,200,60),(70,220,230),(230,170,170),(240,240,240),(60,200,120)]
    ph={cl:r.uniform(0,2*math.pi) for cl in cells}; rc={cl:r.choice(pal) for cl in cells}
    for cl in cells:
        cx,cy=x0+cl[0]*px,y0+cl[1]*py; cv2.circle(bg,P(cx,cy),30*16,rc[cl],3,cv2.LINE_AA,4); cv2.circle(bg,P(cx,cy),3*16,rc[cl],-1,cv2.LINE_AA,4)
    def frame(u,k):
        f=bg.copy()
        for i,cl in enumerate(cells):
            a=ph[cl]+(-1 if i==odd else 1)*2*math.pi*2*u; cx,cy=x0+cl[0]*px,y0+cl[1]*py
            cv2.circle(f,P(cx+30*math.cos(a),cy+30*math.sin(a)),7*16,(255,255,255),-1,cv2.LINE_AA,4)
        return f
    encode(out,L,frame,bbox=(100,190,980,1500),seed=seed); c,rr=cells[odd]; return chr(65+c)+str(rr+1)
CHEATER_HOOKS=['1 person never arches all the way up','1 person never drops to the floor','1 person lifts knee low']
def render_cheater(num,out,seed,L=8.0):
    r=random.Random(seed); cols,rows=8,10; px,py=105,100; x0=540-3.5*px; y0=520; kind=num%3; sub=CHEATER_HOOKS[kind].upper()
    img=gradient((30,12,46),(10,12,34)); txt(img,(540,175),f'DAY {10+num%7}  -  PART {num%5+1} OF 5',pf(20,'Medium'),(150,150,175)); txt(img,(540,230),'SPOT THE CHEATER',pf(50),(250,250,252)); txt(img,(540,300),sub,pf(24),(205,205,225))
    _labels(img,x0,y0,px,py,cols,rows); txt(img,(540,1620),'COMMENT THE COORDINATE',pf(24,'Medium'),(150,150,175))
    bg=cv2.cvtColor(np.array(img),cv2.COLOR_RGB2BGR)
    cells=[(c,rr) for c in range(cols) for rr in range(rows)]; odd=r.randrange(len(cells))
    ph={cl:r.uniform(0,2*math.pi) for cl in cells}; pal=[(255,120,200),(120,230,255),(255,220,90),(180,120,255),(120,255,160),(255,150,90)]; col={cl:bgr(r.choice(pal)) for cl in cells}
    def frame(u,k):
        f=bg.copy()
        for i,cl in enumerate(cells):
            cx,cy=x0+cl[0]*px,y0+cl[1]*py+16; w=0.5+0.5*math.cos(2*math.pi*2*u+ph[cl]); c=col[cl]; L_=lambda a,b:cv2.line(f,P(*a),P(*b),c,4,cv2.LINE_AA,4)
            if kind==0:    # arch: feet and hands on the ground, hips rise; odd never reaches the top
                top=24 if i==odd else 44; h=4+(top-4)*w; feet=(cx-34,cy); hands=(cx+34,cy); hip=(cx,cy-h)
                L_(feet,hip); L_(hip,hands); cv2.circle(f,P(cx+40,cy-4),6*16,c,-1,cv2.LINE_AA,4)
            elif kind==1:  # push-up: odd never drops
                h=34 if i==odd else 6+28*w; feet=(cx-36,cy); hands=(cx+30,cy); sh=(cx+24,cy-h); hip=(cx-6,cy-h*0.55)
                L_(feet,hip); L_(hip,sh); L_(sh,hands); cv2.circle(f,P(sh[0]+9,sh[1]-5),6*16,c,-1,cv2.LINE_AA,4)
            else:          # standing knee raise: odd lifts the knee low
                k_=0.35 if i==odd else 1.0; up=w*k_; hipy=cy-44; hip=(cx,hipy); head=(cx,hipy-38)
                L_(hip,(cx,hipy-22)); L_((cx,hipy),(cx+2,cy)); knee=(cx+10+22*up,hipy+20-18*up); L_(hip,knee); L_(knee,(cx+10+6*up,knee[1]+22)); L_((cx,hipy-22),(cx-14,hipy-4)); L_((cx,hipy-22),(cx+14,hipy-6))
                cv2.circle(f,P(*head),6*16,c,-1,cv2.LINE_AA,4)
        return f
    encode(out,L,frame,bbox=(100,160,980,1640),seed=seed); c,rr=cells[odd]; return chr(65+c)+str(rr+1)
_i=len(STYLES)-1; STYLES.insert(_i,('orbit2',render_orbit2)); STYLES.insert(_i+1,('cheater',render_cheater))
HOOK['orbit2']='One orbit moves in reverse'; HOOK['cheater']='Spot the cheater'
