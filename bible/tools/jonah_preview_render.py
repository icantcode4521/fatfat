import numpy as np, cv2, math, subprocess, sys
from PIL import Image, ImageDraw, ImageFont
from multiprocessing import Pool
W,H,FPS,DUR=1080,1920,30,10.0
F='/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'
def font(s): return ImageFont.truetype(F,s)
L0=np.array([-0.5,-0.6,0.62]); L0/=np.linalg.norm(L0)
HV=L0+np.array([0,0,1.0]); HV/=np.linalg.norm(HV)
def ell(img,cx,cy,rx,ry,col,amb=0.38,spec=0.3,rim=(0,0,0),alpha=1.0,L=L0,flat=False):
    x0=max(0,int(cx-rx-3));x1=min(W,int(cx+rx+3));y0=max(0,int(cy-ry-3));y1=min(H,int(cy+ry+3))
    if x1<=x0 or y1<=y0 or rx<1 or ry<1: return
    yy,xx=np.mgrid[y0:y1,x0:x1].astype(np.float32)
    nx=(xx-cx)/rx; ny=(yy-cy)/ry; d2=nx*nx+ny*ny; d=np.sqrt(d2)
    cov=np.clip((1-d)*min(rx,ry)/1.5,0,1)*alpha
    nz=np.sqrt(np.clip(1-d2,0,1))
    lam=np.clip(nx*L[0]+ny*L[1]+nz*L[2],0,1)
    sh=amb+(1-amb)*lam
    c=np.array(col,np.float32)[None,None,:]*sh[...,None]
    if spec>0:
        sp=np.clip(nx*HV[0]+ny*HV[1]+nz*HV[2],0,1)**28*spec*255
        c=c+sp[...,None]
    r=(1-nz)**3
    c=c+r[...,None]*np.array(rim,np.float32)[None,None,:]
    sub=img[y0:y1,x0:x1]; sub[:]=sub*(1-cov[...,None])+np.clip(c,0,255)*cov[...,None]
def shadow(img,cx,cy,rx,ry,a=0.45):
    x0=max(0,int(cx-rx*1.5));x1=min(W,int(cx+rx*1.5));y0=max(0,int(cy-ry*1.5));y1=min(H,int(cy+ry*1.5))
    if x1<=x0 or y1<=y0: return
    yy,xx=np.mgrid[y0:y1,x0:x1].astype(np.float32)
    d=np.sqrt(((xx-cx)/rx)**2+((yy-cy)/ry)**2)
    k=np.clip(1-d/1.4,0,1)**1.5*a
    sub=img[y0:y1,x0:x1]; sub[:]=sub*(1-k[...,None])
def poly(img,pts,col,grad=None):
    m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.array(pts,np.int32)],255,cv2.LINE_AA)
    a=(m.astype(np.float32)/255)[...,None]
    img[:]=img*(1-a)+np.array(col,np.float32)*a
def vgrad(top,bot,y0=0,y1=H):
    t=np.linspace(0,1,y1-y0,dtype=np.float32)[:,None,None]
    return (np.array(top,np.float32)*(1-t)+np.array(bot,np.float32)*t)*np.ones((1,W,1),np.float32)
SKIN=(196,128,84); 
def char(img,cx,cy,R,t,mood='calm',look=0.0,tunic=(40,120,140)):
    shadow(img,cx,cy+R*2.75,R*1.2,R*0.28,0.5)
    ell(img,cx,cy+R*1.75,R*1.05,R*1.3,tunic,rim=(60,60,80))
    ell(img,cx-R*1.0,cy+R*1.8,R*0.33,R*0.8,tunic); ell(img,cx+R*1.0,cy+R*1.8,R*0.33,R*0.8,tunic)
    ell(img,cx,cy+R*0.95,R*0.5,R*0.45,(170,108,70))
    ell(img,cx,cy,R,R*1.05,SKIN,rim=(90,50,30))
    ell(img,cx,cy-R*0.62,R*0.97,R*0.5,(50,32,24),spec=0.15)
    ell(img,cx,cy-R*0.22,R*0.99,R*0.1,(170,40,40),spec=0.1)
    ell(img,cx,cy+R*0.62,R*0.82,R*0.55,(58,36,26),spec=0.1)
    blink=(t%3.1)<0.12
    for sx in(-1,1):
        ex=cx+sx*R*0.36; ey=cy+R*0.02
        if blink: cv2.line(img,(int(ex-R*.16),int(ey)),(int(ex+R*.16),int(ey)),(20,20,20),5,cv2.LINE_AA); continue
        big=1.25 if mood=='fear' else 1.0
        ell(img,ex,ey,R*0.2*big,R*0.25*big,(245,245,240),amb=0.7,spec=0.2)
        ell(img,ex+look*R*0.08,ey+R*0.02,R*0.1*big,R*0.12*big,(25,18,14),spec=0.6)
        br=R*0.12*(1 if mood=='fear' else 0.2)*sx*-1
        cv2.line(img,(int(ex-R*.2),int(ey-R*.32+(-br if sx<0 else br)*0)),(int(ex+R*.2),int(ey-R*.32-(R*.12 if mood=='fear' else -R*.05)*sx)),(30,20,16),7,cv2.LINE_AA)
    ell(img,cx,cy+R*0.22,R*0.13,R*0.12,(176,112,72))
    if mood=='fear': ell(img,cx,cy+R*0.5,R*0.16,R*0.2,(30,10,10),spec=0.1,amb=0.9)
    else: cv2.ellipse(img,(int(cx),int(cy+R*0.5)),(int(R*.16),int(R*.05)),0,0,180,(30,10,10),5,cv2.LINE_AA)
def bg1(t):
    img=vgrad((250,170,110),(120,70,110),0,1000); img=np.concatenate([img,np.zeros((H-1000,W,3),np.float32)],0)
    img[1000:]=vgrad((226,176,110),(150,100,60),0,H-1000)
    ell(img,820,640,150,150,(255,235,170),amb=0.95,spec=0,rim=(255,180,80))
    ell(img,300,1010,700,170,(214,160,98)); ell(img,950,1040,600,140,(200,146,86))
    for k,(x,s) in enumerate([(120,1.0),(960,0.8)]):
        ell(img,x,1060,22*s,10*s,(100,70,40)); 
        cv2.line(img,(int(x),int(1060)),(int(x+10),int(900*s+160)),(90,60,40),int(16*s),cv2.LINE_AA)
        for a in range(5):
            ang=-0.8+a*0.4; cv2.line(img,(int(x+10),int(900*s+160)),(int(x+10+math.sin(ang)*130*s),int(900*s+160-math.cos(ang)*60*s+30)),(50,120,60),int(10*s),cv2.LINE_AA)
    return img
def bg2(t):
    img=vgrad((24,28,44),(60,72,92),0,820)
    img=np.concatenate([img,np.zeros((H-820,W,3),np.float32)],0)
    yy=np.arange(H,dtype=np.float32)[:,None]
    for i in range(26):
        f=i/25; base=820+f**1.6*1000
        A=10+f*60; k=0.012-0.006*f; ph=i*1.7+t*(2.2+f*2)
        xs=np.arange(W,dtype=np.float32)
        top=base+A*np.sin(xs*k*2+ph)+A*0.4*np.sin(xs*k*5+ph*1.3)
        col=np.array((14,40,62),np.float32)*(1-f)+np.array((30,92,122),np.float32)*f
        m=(yy>=top[None,:])
        img[m]=col
        cr=(yy>=top[None,:])&(yy<top[None,:]+5+f*8)
        img[cr]=np.array((200,225,235),np.float32)*(0.35+0.55*f)
    return img
def bg3(t):
    img=vgrad((20,120,150),(6,28,60))
    for i in range(5):
        x=200+i*170+30*math.sin(t*0.6+i); pts=[(x-30,0),(x+50,0),(x+260+60*math.sin(t+i),1500),(x+60,1500)]
        ov=np.zeros_like(img); poly(ov,pts,(255,255,255)); img+=ov*0.05
    return img
def lightning(img,t):
    ph=(t-4.55)
    if 0<ph<0.5:
        a=0.9*max(0,1-ph*2.5)*(1 if ph<0.1 or ph>0.2 else 0.3); img[:]=img*(1-a)+255*a
        if ph<0.25:
            x=700;y=0;pts=[]
            rng=np.random.RandomState(4)
            while y<900: pts.append((x,y)); x+=rng.randint(-60,60); y+=rng.randint(60,110)
            for i in range(len(pts)-1): cv2.line(img,(int(pts[i][0]),int(pts[i][1])),(int(pts[i+1][0]),int(pts[i+1][1])),(255,255,230),9,cv2.LINE_AA)
def boat(img,cx,cy,rot,sc,t,hero=True):
    c,s=math.cos(rot),math.sin(rot)
    def P(x,y): return (cx+(x*c-y*s)*sc, cy+(x*s+y*c)*sc)
    cv2.line(img,tuple(map(int,P(0,-20))),tuple(map(int,P(0,-420))),(70,44,28),int(12*sc),cv2.LINE_AA)
    poly(img,[P(10,-400),P(240,-120),P(10,-100)],(230,222,200)); poly(img,[P(-10,-380),P(-170,-140),P(-10,-120)],(205,196,172))
    poly(img,[P(-300,0),P(300,0),P(220,150),P(-220,150)],(120,72,40))
    poly(img,[P(-300,0),P(300,0),P(290,28),P(-290,28)],(170,110,64))
    poly(img,[P(-220,150),P(220,150),P(210,165),P(-210,165)],(70,40,24))
    if hero:
        px,py=P(-40,-5); char(img,px,py-50*sc,52*sc,t,'fear',math.sin(t*6)*1.0)
        poly(img,[P(-300,10),P(300,10),P(230,160),P(-230,160)],(120,72,40))
        poly(img,[P(-300,10),P(300,10),P(290,36),P(-290,36)],(170,110,64))
def scene(t):
    if t<3.4:
        img=bg1(t); u=t/3.4
        char(img,540,1010-0*u,200,t,'calm',-1.0*min(1,u*2),(40,120,140))
        z=1+0.07*u
    elif t<6.8:
        img=bg2(t); u=(t-3.4)/3.4
        bx=540+30*math.sin(t*1.7); by=1180+60*math.sin(t*2.3)
        boat(img,bx,by,0.18*math.sin(t*2.3+0.4),1.45,t)
        for i in range(70):
            rx=(i*173+t*900)%1300-100; ry=(i*331+t*1800)%H
            cv2.line(img,(int(rx),int(ry)),(int(rx-18),int(ry+60)),(190,210,225),2,cv2.LINE_AA)
        lightning(img,t); z=1+0.05*u
    else:
        img=bg3(t); u=(t-6.8)/3.2
        fy=2350-1000*min(1,u*1.25); sc=1+0.1*u
        shadow(img,540,fy+300,600,80,0.0)
        poly(img,[(540-60,fy+330),(540-330,fy+740),(540+330,fy+740),(540+60,fy+330)],(30,80,130))
        ell(img,540,fy,560,430,(52,120,170),rim=(120,200,220))
        ell(img,540,fy+150,430,300,(190,220,230),amb=0.55,spec=0.1)
        close=np.clip((u-0.78)/0.15,0,1)
        my=(1-close)*170+8
        ell(img,540,fy-250,360,my,(70,14,26),amb=0.9,spec=0.05)
        for k in range(-5,6):
            tx=540+k*58; 
            if my>40: poly(img,[(tx-22,fy-250-my*0.9),(tx+22,fy-250-my*0.9),(tx,fy-250-my*0.9+70)],(245,245,235))
        for sx in(-1,1):
            ell(img,540+sx*390,fy-110,62,62,(250,250,240),amb=0.7); ell(img,540+sx*385,fy-100,30,30,(10,10,16),spec=0.8)
        bt=min(1,u*1.1); bx=540+80*math.sin(t*3)*(1-bt); by=700+bt*(fy-250-700+40)
        if close<0.98: boat(img,bx,by,0.5*math.sin(t*3)+ (1-bt)*0.2,0.55*(1-0.5*bt),t)
        for i in range(24):
            bxx=(i*97+30*math.sin(t+i))%W; byy=(1900-(t*220+i*160))%H
            ell(img,bxx,byy,9+i%5*4,9+i%5*4,(180,230,240),amb=0.6,alpha=0.6)
        z=1+0.04*u
    M=cv2.getRotationMatrix2D((W/2,H*0.55),0,z)
    return cv2.warpAffine(img.astype(np.uint8),M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
# overlays
def blend(img,ov,a=1.0):
    al=(ov[...,3:4].astype(np.float32)/255)*a
    img[:]=(img*(1-al)+ov[...,:3]*al).astype(np.uint8)
def textimg(txt,size,col,y,stroke=10,maxw=1000):
    im=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(im); s=size
    while font(s).getlength(txt)>maxw: s-=2
    d.text((W//2,y),txt,font=font(s),fill=col,anchor='mm',stroke_width=stroke,stroke_fill=(20,12,8))
    return np.array(im)
def pill(txt,y,sub=None):
    im=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(im)
    d.rounded_rectangle((90,y-70,990,y+70),radius=30,fill=(250,244,226,245),outline=(30,20,16,255),width=6)
    d.text((W//2+30,y-8),txt,font=font(58),fill=(40,24,16,255),anchor='mm')
    if sub: d.text((W//2+30,y+38),sub,font=font(28),fill=(110,80,60,255),anchor='mm')
    d.ellipse((130,y-30,176,y+16),fill=(214,48,48,255)); d.polygon([(130+4,y+4),(176-4,y+4),(153,y+50)],fill=(214,48,48,255)); d.ellipse((145,y-15,161,y+1),fill=(250,244,226,255))
    return np.array(im)
WORDS="One man ran from God. He boarded a ship, and a storm tore the sea apart. Then a giant fish swallowed him whole.".split()
def chunks():
    return ["One man ran","from God","He boarded a ship","and a storm","tore the sea apart","Then a giant fish","swallowed him whole"]
CH=chunks(); CAP=[textimg(c.upper().replace(',','').replace('.',''),104,(255,215,40,255),1330,12) for c in CH]
def captime(voice_start,voice_dur):
    w=[len(c) for c in CH]; tot=sum(w); t=voice_start; res=[]
    for c,l in zip(CH,w): d=voice_dur*l/tot; res.append((t,t+d)); t+=d
    return res
VS,VD=0.45,float(sys.argv[1])
CT=captime(VS,VD)
TITLE=textimg("JONAH",150,(255,255,255,255),210,14); SUB=textimg("THE PROPHET WHO RAN FROM GOD",52,(255,215,40,255),320,8)
PIN=pill("NINEVEH: GO THERE",520,"God's command"); PIN2=pill("TARSHISH: RAN AWAY",700,"Opposite direction")
DAYS=textimg("3 DAYS & 3 NIGHTS",84,(255,255,255,255),300,12)
def frame(i):
    t=i/FPS; img=scene(t)
    if t<3.4:
        blend(img,TITLE,min(1,t*4)); blend(img,SUB,min(1,max(0,(t-0.3)*4)))
        if t>1.2: blend(img,PIN,min(1,(t-1.2)*4))
        if t>2.1: blend(img,PIN2,min(1,(t-2.1)*4))
    if t>8.0: blend(img,DAYS,min(1,(t-8.0)*3))
    for (a,b),c in zip(CT,CAP):
        if a<=t<b:
            k=min(1,(t-a)*14); sc=0.8+0.2*(1-(1-k)**2)+0.0
            ys,xs=np.nonzero(c[...,3]); 
            rs=cv2.resize(c,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA); 
            canvas=np.zeros_like(c); oy=int(H/2-H/2*sc+ (1330*(1-sc))*0); 
            h,w=rs.shape[:2]; canvas[int(1330-1330*sc):int(1330-1330*sc)+h, int(W/2-W/2*sc):int(W/2-W/2*sc)+w]=rs[:H-int(1330-1330*sc),:W]
            blend(img,canvas,1.0)
    # fade in/out
    f=min(1,t/0.2)*min(1,(DUR-t)/0.25)
    return (img*f).astype(np.uint8)[:,:,::-1].tobytes()
if __name__=='__main__':
    p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','19','-preset','veryfast','-pix_fmt','yuv420p','prev_v.mp4'],stdin=subprocess.PIPE)
    n=int(DUR*FPS)
    with Pool(2) as pool:
        for b in pool.imap(frame,range(n),chunksize=4): p.stdin.write(b)
    p.stdin.close(); p.wait()
