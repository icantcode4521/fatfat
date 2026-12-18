import numpy as np, cv2, math, subprocess, sys
from PIL import Image, ImageDraw, ImageFont
from multiprocessing import Pool
W,H,FPS,DUR=1080,1920,30,31.0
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

from functools import lru_cache
def layer(fn):
    a=np.zeros((H,W,3),np.float32); b=np.full((H,W,3),255,np.float32)
    fn(a); fn(b)
    al=1-np.clip((b-a).mean(axis=2)/255,0,1)
    return a,al
def paste_rot(img,lay,ang,piv,sc=1.0):
    rgb,al=lay
    M=cv2.getRotationMatrix2D(piv,ang,sc)
    r=cv2.warpAffine(rgb,M,(W,H),flags=cv2.INTER_LINEAR)
    m=cv2.warpAffine(al,M,(W,H),flags=cv2.INTER_LINEAR)[...,None]
    img[:]=img*(1-m)+np.where(m>0.01,r/np.maximum(m,0.01),0)*m
def helmet(img,cx,cy,R,col=(176,128,56)):
    ell(img,cx,cy-R*0.5,R*1.05,R*0.7,col,spec=0.5)
    ell(img,cx,cy-R*0.15,R*1.07,R*0.12,tuple(int(c*0.7) for c in col))
def crown(img,cx,cy,R):
    g=(240,196,60)
    ell(img,cx,cy-R*0.93,R*0.8,R*0.22,g,spec=0.5)
    for k in(-1,0,1): ell(img,cx+k*R*0.5,cy-R*1.15,R*0.14,R*0.2,g,spec=0.5)
def lion(img,cx,cy,s,t,flip=1):
    shadow(img,cx,cy+90*s,170*s,26*s,0.5)
    ell(img,cx+flip*20*s,cy,150*s,85*s,(205,150,78))
    ell(img,cx-flip*140*s,cy-5*s,104*s,100*s,(130,76,30),spec=0.1)
    ell(img,cx-flip*140*s,cy+5*s,72*s,68*s,(220,168,92))
    for sx in(-1,1):
        ell(img,cx-flip*140*s+sx*50*s,cy-62*s,22*s,22*s,(205,150,78))
        ex=cx-flip*140*s+sx*26*s; ell(img,ex,cy-8*s,12*s,13*s,(250,240,200),amb=0.8); ell(img,ex,cy-6*s,6*s,7*s,(20,14,10),spec=0.5)
    ell(img,cx-flip*140*s,cy+14*s,16*s,11*s,(90,50,40))
    cv2.line(img,(int(cx+flip*165*s),int(cy+10*s)),(int(cx+flip*230*s),int(cy-30*s+8*math.sin(t*2)*s)),(180,125,60),int(14*s),cv2.LINE_AA)
    ell(img,cx-flip*60*s,cy+80*s,34*s,20*s,(215,160,88)); ell(img,cx+flip*70*s,cy+80*s,34*s,20*s,(215,160,88))
def animal(img,x,y,s,kind,t=0):
    b=8*math.sin(t*6+x)*s
    if kind=='sheep':
        shadow(img,x,y+60*s,80*s,12*s,0.4)
        for dx,dy in((-40,-10),(0,-25),(40,-10),(-15,10),(25,10)): ell(img,x+dx*s,y+dy*s+b,42*s,40*s,(245,243,235),amb=0.55)
        ell(img,x+75*s,y-5*s+b,24*s,28*s,(60,48,42)); 
        for dx in(-40,30): ell(img,x+dx*s,y+55*s,9*s,26*s,(60,48,42))
    elif kind=='ele':
        shadow(img,x,y+90*s,130*s,18*s,0.4)
        ell(img,x,y+b,120*s,85*s,(150,150,160))
        ell(img,x+105*s,y-25*s+b,55*s,55*s,(150,150,160)); ell(img,x+90*s,y-25*s+b,45*s,70*s,(135,135,146),amb=0.5)
        cv2.line(img,(int(x+150*s),int(y-5*s+b)),(int(x+165*s),int(y+75*s)),(140,140,150),int(24*s),cv2.LINE_AA)
        ell(img,x+118*s,y-35*s+b,7*s,7*s,(20,20,20),spec=0.4)
        for dx in(-70,-20,40,85): ell(img,x+dx*s,y+80*s,20*s,34*s,(140,140,150))
    elif kind=='giraffe':
        shadow(img,x,y+90*s,90*s,14*s,0.4)
        cv2.line(img,(int(x+55*s),int(y-20*s+b)),(int(x+95*s),int(y-190*s+b)),(226,170,70),int(34*s),cv2.LINE_AA)
        ell(img,x,y+b,90*s,52*s,(226,170,70)); ell(img,x+108*s,y-200*s+b,38*s,28*s,(226,170,70))
        ell(img,x+118*s,y-205*s+b,6*s,6*s,(20,20,20),spec=0.4)
        for dx,dy in((-40,-6),(10,12),(-5,-18)): ell(img,x+dx*s,y+dy*s+b,13*s,11*s,(150,90,40))
        for dx in(-55,-25,35,65): cv2.line(img,(int(x+dx*s),int(y+30*s)),(int(x+dx*s),int(y+95*s)),(210,156,62),int(14*s),cv2.LINE_AA)
def cloud(img,x,y,s,col=(255,255,255)):
    for dx,dy,r in((0,0,60),(-60,18,45),(60,18,48),(25,-30,48)): ell(img,x+dx*s,y+dy*s,r*s,r*s*0.8,col,amb=0.8,spec=0,alpha=0.95)
def zoom(img,z,cy=0.55):
    M=cv2.getRotationMatrix2D((W/2,H*cy),0,z)
    return cv2.warpAffine(np.clip(img,0,255).astype(np.uint8),M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def captime(CH,vs,vd):
    w=[len(c)+4 for c in CH]; tot=sum(w); t=vs; res=[]
    for l in w: d=vd*l/tot; res.append((t,t+d)); t+=d
    return res
def sky_ground(top,bot,hor,gt,gb):
    img=vgrad(top,bot,0,hor); img=np.concatenate([img,np.zeros((H-hor,W,3),np.float32)],0); img[hor:]=vgrad(gt,gb,0,H-hor); return img
@lru_cache(None)
def bg_pasture(mode=0):
    if mode==0: img=sky_ground((130,195,240),(252,228,190),900,(140,172,84),(92,122,58))
    else: img=sky_ground((250,190,110),(255,232,170),900,(170,170,84),(110,120,58))
    ell(img,780,380,110,110,(255,244,200),amb=0.95,spec=0,rim=(255,200,100))
    cloud(img,250,280,1.0); cloud(img,820,180,0.6)
    ell(img,250,950,650,160,(130,166,92)); ell(img,900,940,600,140,(116,156,84))
    img[920:]=np.where(np.arange(H-920)[:,None,None]>=0,vgrad((140,172,84),(92,122,58),0,H-920) if mode==0 else vgrad((170,170,84),(110,120,58),0,H-920),0)
    return img
def flame(img,x,y,s,t):
    f=1+0.12*math.sin(t*17+x)
    ell(img,x,y,40*s,70*s*f,(255,110,20),amb=1,spec=0,alpha=0.95); ell(img,x,y+8*s,28*s,52*s*f,(255,190,50),amb=1,spec=0,alpha=0.95); ell(img,x,y+14*s,14*s,32*s*f,(255,250,200),amb=1,spec=0,alpha=0.95)
def woman(img,cx,cy,R,t,tunic,hair=(40,24,30),look=0.0):
    ell(img,cx,cy+R*0.5,R*1.18,R*1.6,hair,spec=0.2)
    char(img,cx,cy,R,t,'calm',look,tunic)
    ell(img,cx,cy+R*0.5,R*0.86,R*0.62,SKIN,rim=(90,50,30))
    ell(img,cx,cy-R*0.62,R*0.98,R*0.5,hair,spec=0.25)
    ell(img,cx,cy+R*0.22,R*0.13,R*0.12,(176,112,72))
    cv2.ellipse(img,(int(cx),int(cy+R*0.55)),(int(R*.2),int(R*.07)),0,0,180,(150,40,50),6,cv2.LINE_AA)
def scroll(img,cx,cy,w,h):
    ell(img,cx,cy,w,h,(244,232,200),amb=0.7,spec=0.2)
    ell(img,cx-w,cy,26,h,(220,200,160)); ell(img,cx+w,cy,26,h,(220,200,160))
    for k in range(5): cv2.line(img,(int(cx-w*0.7),int(cy-h*0.5+k*h*0.25)),(int(cx+w*0.7),int(cy-h*0.5+k*h*0.25)),(110,90,70),5,cv2.LINE_AA)
    ell(img,cx+w*0.5,cy+h*0.55,30,30,(190,40,40),spec=0.4)
def sea(t,s,calm=(26,110,160)):
    top=np.array((140,200,235),np.float32)*(1-s)+np.array((30,34,52),np.float32)*s
    bot=np.array((200,225,240),np.float32)*(1-s)+np.array((70,82,100),np.float32)*s
    img=vgrad(top,bot,0,820); img=np.concatenate([img,np.zeros((H-820,W,3),np.float32)],0)
    yy=np.arange(H,dtype=np.float32)[:,None]; xs=np.arange(W,dtype=np.float32)
    for i in range(14):
        f=i/13; base=820+f**1.6*1000; A=(8+f*34)*(0.5+1.1*s)+4; k=0.012-0.006*f; ph=i*1.7+t*(1.3+s*1.2+f*2)
        tp=base+A*np.sin(xs*k*2+ph)+A*0.4*np.sin(xs*k*5+ph*1.3)
        cs=np.array((14,40,62),np.float32)*(1-f)+np.array((30,92,122),np.float32)*f
        cc=np.array(calm,np.float32)*(1-f)+np.array((50,150,190),np.float32)*f
        img[yy>=tp[None,:]]=cc*(1-s)+cs*s
        cr=(yy>=tp[None,:])&(yy<tp[None,:]+6+f*10)
        img[cr]=np.array((200,225,235),np.float32)*(0.45+0.5*f)
    return img
def lightning(img,t,t0):
    ph=t-t0
    if 0<ph<0.4:
        a=0.8*max(0,1-ph*2.5); img[:]=img*(1-a)+255*a
def crowd(img,xs,y,R,t,tunics,look=0.0):
    for k,x in enumerate(xs): char(img,x,y,R,t+k*0.7,'calm',look,tunics[k%len(tunics)])
CH=["How do you take","a walled city","without a battering ram","The gates of Jericho","were shut tight","against Israel","God told Joshua","to march the army","around the city","once a day","for six days","with priests blowing","rams' horns","and the ark","of the covenant","going before them","On the seventh day","they marched around","seven times","At Joshua's command","the people shouted","and the walls fell flat","Only Rahab","and her family","who had sheltered","Israel's spies","were spared"]
SC=["God told","On the seventh","At Joshua's","Only Rahab"]
TUN=(150,60,50)
@lru_cache(None)
def bg_city():
    img=sky_ground((140,196,236),(250,226,190),880,(206,176,120),(160,130,88))
    ell(img,860,330,110,110,(255,244,200),amb=0.95,spec=0,rim=(255,200,100)); cloud(img,250,260,1.0); return img
def wall(img,t,fall,x0=0,x1=W,ytop=560,ybot=1250,gate=True):
    bw,bh=120,70; rng=np.random.RandomState(3)
    rows=int((ybot-ytop)/bh)
    for r in range(rows):
        for c in range(-1,int((x1-x0)/bw)+1):
            x=x0+c*bw+(r%2)*bw//2; y=ytop+r*bh
            d=rng.rand()*0.6; ft=max(0,fall*1.6-d*(1-r/rows)*0.8) if fall>0 else 0
            dy=ft*ft*900; dx=(rng.rand()-0.5)*ft*260
            if y+dy>ybot+80: continue
            col=(206-(r*4)%20-int(rng.rand()*14),170-(r*3)%16,120-int(rng.rand()*12))
            poly(img,[(x+dx,y+dy),(x+bw-4+dx,y+dy),(x+bw-4+dx,y+bh-4+dy),(x+dx,y+bh-4+dy)],col)
    if gate and fall==0: poly(img,[(430,ybot),(650,ybot),(650,ybot-250),(540,ybot-300),(430,ybot-250)],(70,44,30))
def scene(t):
    if t<T[0]:
        img=bg_city().copy(); u=t/T[0]
        wall(img,t,0,0,W,520,1250)
        for x in(0,880): poly(img,[(x,520),(x+200,520),(x+200,360),(x,360)],(196,160,110)); poly(img,[(x,360),(x+200,360),(x+170,300),(x+30,300)],(150,70,50))
        char(img,540,1340,100,t,'calm',0.0,TUN); helmet(img,540,1340,100)
        z=1+0.05*u
    elif t<T[1]:
        img=bg_city().copy(); u=(t-T[0])/(T[1]-T[0])
        wall(img,t,0,0,W,520,1100,False)
        off=(u*500)%300
        for k in range(5):
            x=-100+k*300+off-300; char(img,x,1300,90,t+k,'calm',1.0,TUN)
            if k==2: poly(img,[(x-60,1060),(x+60,1060),(x+60,1000),(x-60,1000)],(240,196,60)); ell(img,x,1030,70,26,(250,214,90),spec=0.5)
            if k==1: ell(img,x+90,1210,18,40,(230,220,180),amb=0.7)
        z=1+0.05*u
    elif t<T[2]:
        img=bg_city().copy(); u=(t-T[1])/(T[2]-T[1])
        wall(img,t,0,0,W,520,1100,False)
        lap=min(7,int(u*7.2)+1)
        for k in range(5): char(img,((-100+k*260+t*300)%1400)-150,1300,90,t+k,'calm',1.0,TUN)
        z=1+0.05*u
        img_lap=lap
    elif t<T[3]:
        img=bg_city().copy(); u=(t-T[2])/(T[3]-T[2])
        fl=np.clip((t-CT[ci('and the walls')][0]+0.3)/1.6,0,1)
        wall(img,t,fl,0,W,520,1250)
        if fl>0:
            for i in range(12): ell(img,90+i*85,1180-fl*40,100+40*fl,70+30*fl,(200,180,150),amb=0.9,spec=0,alpha=0.35*fl)
        for k,x in enumerate((140,300,780,940)): char(img,x,1400,80,t+k,'fear' if fl>0 else 'calm',0.0,TUN)
        z=1+0.04*u+0.01*math.sin(t*40)*fl
    else:
        img=bg_city().copy(); u=(t-T[3])/(DUR-T[3])
        poly(img,[(140,1160),(940,1160),(940,520),(140,520)],(190,150,100)); poly(img,[(140,520),(940,520),(900,460),(180,460)],(150,110,70))
        poly(img,[(420,820),(660,820),(660,640),(420,640)],(60,40,30)); poly(img,[(400,830),(680,830),(680,820),(400,820)],(120,90,60))
        cv2.line(img,(540,640),(540,1160),(200,40,40),14,cv2.LINE_AA)
        woman(img,540,730,70,t,(160,90,90),(40,24,30))
        for k,x in enumerate((220,380,700,860)): char(img,x,1330,70,t+k,'calm',0.0,[(160,90,90),(90,120,150),(170,150,80),(110,140,100)][k])
        z=1+0.04*u
    out=zoom(img,z)
    return out
ENDT="JOSHUA 6"
def make_overlays():
    a=lambda p:CT[ci(p)][0]
    ti=textimg("JERICHO",150,(255,255,255,255),210,14); su=textimg("THE WALLS THAT FELL",54,(255,215,40,255),320,8)
    return [(ti,0,3.4),(su,0.3,3.4),(pill("JERICHO: WALLED CITY",520,"Joshua 6:1"),a("The gates"),a("The gates")+2.8),(pill("6 DAYS: 1 LAP A DAY",520,"Joshua 6:3"),T[0]+0.4,T[0]+3.0),(pill("DAY 7: SEVEN LAPS",520,"Joshua 6:15"),T[1]+0.4,T[1]+3.0),(pill("THE WALLS FELL FLAT",520,"Joshua 6:20"),T[2]+1.8,T[2]+4.2),(pill("RAHAB: SPARED",520,"Joshua 6:25"),T[3]+0.2,T[3]+2.4)]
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
CAP=[textimg(c.upper(),104,(255,215,40,255),1330,12) for c in CH]
VS,VD=float(sys.argv[1]),float(sys.argv[2])
CT=captime(CH,VS,VD)
def ci(p):
    for i,c in enumerate(CH):
        if c.startswith(p): return i
    raise KeyError(p)
T=[CT[ci(p)][0] for p in SC]+[DUR]
OV=make_overlays()
END=textimg(ENDT,110,(255,255,255,255),300,14); END2=textimg("FOLLOW FOR DAILY BIBLE STORIES",48,(255,215,40,255),420,8)
def frame(i):
    t=i/FPS; img=scene(t)
    for im,a,b in OV:
        if a<=t<b: blend(img,im,min(1,(t-a)*4,(b-t)*6))
    if t>=VS+VD+0.3: blend(img,END,min(1,(t-VS-VD-0.3)*3)); blend(img,END2,min(1,(t-VS-VD-0.6)*3))
    for (a,b),c in zip(CT,CAP):
        if a<=t<b+0.05:
            k=min(1,(t-a)*14); sc=0.8+0.2*(1-(1-k)**2)
            rs=cv2.resize(c,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA)
            canvas=np.zeros_like(c); h,w=rs.shape[:2]; y0=int(1330-1330*sc); x0=int(W/2-W/2*sc)
            canvas[y0:y0+h,x0:x0+w]=rs[:H-y0,:W]
            blend(img,canvas,1.0)
    f=min(1,t/0.2)*min(1,(DUR-t)/0.3)
    for tb in T[:-1]:
        d=abs(t-tb)
        if d<0.12: f*=0.35+0.65*(d/0.12)
    return (img*f).astype(np.uint8)[:,:,::-1].tobytes()
if __name__=='__main__':
    if len(sys.argv)>3 and sys.argv[3]=='stills':
        ts=[float(x) for x in sys.argv[4].split(',')] if len(sys.argv)>4 else [T[k]+1.2 for k in range(len(T)-1)]+[29.5]
        for j,tt in enumerate(ts):
            cv2.imwrite(f'still_{j}.jpg',np.frombuffer(frame(int(tt*FPS)),np.uint8).reshape(H,W,3)); print(j,round(tt,2))
        sys.exit()
    out=sys.argv[3] if len(sys.argv)>3 else 'story_v.mp4'
    p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','20','-preset','veryfast','-pix_fmt','yuv420p',out],stdin=subprocess.PIPE)
    n=int(DUR*FPS)
    with Pool(2) as pool:
        for b in pool.imap(frame,range(n),chunksize=4): p.stdin.write(b)
    p.stdin.close(); p.wait()
