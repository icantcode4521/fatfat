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
CH=["Could a shepherd boy","defeat a giant","For forty days","Goliath of Gath mocked","the armies of Israel","and no soldier","dared face him","Then young David","arrived with food","for his brothers","and he volunteered","to fight","King Saul offered","his armor","but David set it aside","He chose five","smooth stones","from a brook","and his sling","David told the giant","he came in","the name of","the Lord","One stone struck","Goliath's forehead","and the giant fell"]
SC=["Then young","King Saul","He chose","One stone"]
TUN=(170,70,50)
@lru_cache(None)
def bg_valley():
    img=vgrad((120,185,235),(252,226,185),0,900); img=np.concatenate([img,np.zeros((H-900,W,3),np.float32)],0)
    ell(img,820,420,120,120,(255,244,200),amb=0.95,spec=0,rim=(255,210,110))
    cloud(img,250,300,1.0); cloud(img,700,200,0.7)
    ell(img,200,930,600,150,(150,160,110)); ell(img,900,940,560,130,(135,150,100))
    img[900:]=vgrad((140,170,80),(96,120,56),0,H-900)
    ell(img,300,1000,820,110,(150,176,86),amb=0.9,spec=0,alpha=0.8)
    for x in(60,200,330):
        poly(img,[(x-90,1000),(x+90,1000),(x,820)],(220,200,160)); poly(img,[(x,1000),(x+90,1000),(x,820)],(190,168,128))
    return img
@lru_cache(None)
def bg_tent():
    img=vgrad((150,70,48),(84,36,28),0,H)
    for x in(0,260,820): poly(img,[(x,0),(x+260,0),(x+200,1500),(x+40,1500)],(120,40,40) if x!=260 else (150,60,50))
    img[1500:]=vgrad((110,70,48),(70,44,30),0,H-1500)
    return img
@lru_cache(None)
def bg_brook():
    img=bg_valley().copy()
    img[1380:]=vgrad((70,150,190),(40,110,160),0,H-1380)
    img[1330:1380]=(150,130,90)
    return img
def goliath(img,x,cy,R,t):
    char(img,x,cy,R,t,'calm',-1,(150,106,50))
    helmet(img,x,cy,R)
    cv2.line(img,(int(x+R*1.55),int(cy+R*3.0)),(int(x+R*1.5),int(cy-R*2.0)),(90,60,40),int(R*0.12),cv2.LINE_AA)
    poly(img,[(x+R*1.5,cy-R*2.4),(x+R*1.38,cy-R*1.9),(x+R*1.62,cy-R*1.9)],(210,210,220))
    ell(img,x-R*0.9,cy+R*1.7,R*0.55,R*0.9,(176,130,60),spec=0.5)
def scene(t):
    if t<T[0]:
        img=bg_valley().copy(); u=t/T[0]
        goliath(img,770,740,185,t); char(img,280,1000,95,t,'calm',1.0,TUN); z=1+0.07*u
        for i in range(5): ell(img,60+i*45,1040+(i%2)*14,16,16,(200,60,60))
    elif t<T[1]:
        img=bg_valley().copy(); u=(t-T[0])/(T[1]-T[0])
        for k,x in enumerate((140,930)): animal(img,x,1500+k*30,0.9,'sheep',t)
        char(img,540,1010,200,t,'calm',0.8,TUN)
        ell(img,540+220,1010+380,120,70,(130,84,40)); 
        for k in range(3): ell(img,540+170+k*50,1010+345,40,24,(225,180,110))
        z=1+0.06*u
    elif t<T[2]:
        img=bg_tent().copy(); u=(t-T[1])/(T[2]-T[1])
        char(img,760,1020,165,t,'calm',-0.8,(110,40,120)); crown(img,760,1020,165)
        ell(img,500,1330,150,190,(176,128,56),spec=0.5); helmet(img,500,1060,100); 
        ell(img,500,1330,40,120,(210,170,90),spec=0.6,alpha=0.6)
        char(img,250,1120,120,t,'calm',math.sin(t*5)*1.0,TUN)
        z=1+0.05*u
    elif t<T[3]:
        img=bg_brook().copy(); u=(t-T[2])/(T[3]-T[2])
        char(img,540,860,175,t,'calm',0.5,TUN)
        n=min(5,int((t-T[2])/0.45)+1)
        for k in range(n):
            ell(img,230+k*155,1560+(k%2)*20,52,36,(150,150,155),spec=0.5)
        sx,sy=540+200,860+175*1.9
        cv2.line(img,(int(sx),int(sy)),(int(sx+60),int(sy+170)),(110,80,50),8,cv2.LINE_AA)
        z=1+0.05*u
    else:
        img=bg_valley().copy(); u=(t-T[3])/(DUR-T[3])
        tl=CT[ci("One stone")][0]; th=CT[ci("Goliath's")][0]+0.1
        gx,gy,GR=800,840,150
        # david sling
        dx,dy=150,1090
        char(img,dx,dy,75,t,'calm',1.0,TUN)
        hx,hy=dx+130,dy-90
        if t<tl+0.3:
            a=t*14
            sxp,syp=hx+70*math.cos(a),hy+70*math.sin(a)
            cv2.line(img,(int(hx),int(hy)),(int(sxp),int(syp)),(110,80,50),5,cv2.LINE_AA); ell(img,sxp,syp,16,13,(150,150,155),spec=0.5)
        fall=np.clip((t-th)/0.9,0,1)
        if fall<=0: goliath(img,gx,gy,GR,t)
        else:
            lay=layer(lambda im:goliath(im,gx,gy,GR,t))
            paste_rot(img,lay,78*(1-(1-fall)**2),(gx-40,gy+GR*2.75))
        if tl+0.3<=t<th:
            k=(t-(tl+0.3))/(th-tl-0.3); sx=hx+(gx-GR*0.1-hx)*k; sy=hy+(gy-GR*0.4-hy)*k-120*math.sin(k*math.pi)
            ell(img,sx,sy,16,13,(150,150,155),spec=0.5)
        z=1+0.06*u
    return zoom(img,z)
ENDT="1 SAMUEL 17"
def make_overlays():
    ti=textimg("DAVID & GOLIATH",118,(255,255,255,255),210,14); su=textimg("THE SHEPHERD WHO FACED A GIANT",46,(255,215,40,255),320,8)
    p1=pill("VALLEY OF ELAH",520,"Israel vs the Philistines"); p2=pill("40 DAYS OF TAUNTS",520,"Morning and evening")
    p3=pill("BETHLEHEM: SHEPHERD BOY",520,"Delivered food to the army"); p4=pill("SAUL'S ARMOR: NO",520,"Too heavy for David"); p5=pill("5 SMOOTH STONES",520,"From the brook")
    return [(ti,0,3.6),(su,0.3,3.6),(p1,CT[ci("Goliath of")][0],CT[ci("Goliath of")][0]+2.6),(p2,CT[ci("For forty")][0]+0.1,CT[ci("For forty")][0]+2.4),
      (p3,T[0]+0.2,T[0]+3.0),(p4,T[1]+0.3,T[1]+3.0),(p5,T[2]+0.3,T[2]+3.0)]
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
