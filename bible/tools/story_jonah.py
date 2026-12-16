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

def bg1(t):  # dawn desert
    img=vgrad((250,170,110),(120,70,110),0,1000); img=np.concatenate([img,np.zeros((H-1000,W,3),np.float32)],0)
    img[1000:]=vgrad((226,176,110),(150,100,60),0,H-1000)
    ell(img,820,640,150,150,(255,235,170),amb=0.95,spec=0,rim=(255,180,80))
    ell(img,300,1010,700,170,(214,160,98)); ell(img,950,1040,600,140,(200,146,86))
    for k,(x,s) in enumerate([(120,1.0),(960,0.8)]):
        ell(img,x,1060,22*s,10*s,(100,70,40))
        cv2.line(img,(int(x),int(1060)),(int(x+10),int(900*s+160)),(90,60,40),int(16*s),cv2.LINE_AA)
        for a in range(5):
            ang=-0.8+a*0.4; cv2.line(img,(int(x+10),int(900*s+160)),(int(x+10+math.sin(ang)*130*s),int(900*s+160-math.cos(ang)*60*s+30)),(50,120,60),int(10*s),cv2.LINE_AA)
    return img
def sea(t,s):  # s: 0 calm day .. 1 storm
    top=np.array((120,190,235),np.float32)*(1-s)+np.array((24,28,44),np.float32)*s
    bot=np.array((200,225,240),np.float32)*(1-s)+np.array((60,72,92),np.float32)*s
    img=vgrad(top,bot,0,820); img=np.concatenate([img,np.zeros((H-820,W,3),np.float32)],0)
    if s<0.5: ell(img,200,300,110,110,(255,245,200),amb=0.95,spec=0,rim=(255,220,120),alpha=1-2*s)
    yy=np.arange(H,dtype=np.float32)[:,None]; xs=np.arange(W,dtype=np.float32)
    for i in range(26):
        f=i/25; base=820+f**1.6*1000; A=(6+f*30)*(0.5+1.1*s)+4; k=0.012-0.006*f; ph=i*1.7+t*(1.3+s*1.2+f*2)
        tp=base+A*np.sin(xs*k*2+ph)+A*0.4*np.sin(xs*k*5+ph*1.3)
        cs=np.array((14,40,62),np.float32)*(1-f)+np.array((30,92,122),np.float32)*f
        cc=np.array((26,110,160),np.float32)*(1-f)+np.array((50,150,190),np.float32)*f
        col=cc*(1-s)+cs*s
        img[yy>=tp[None,:]]=col
        cr=(yy>=tp[None,:])&(yy<tp[None,:]+5+f*8)
        img[cr]=np.array((200,225,235),np.float32)*(0.45+0.5*f)
    return img
def bg3(t):
    img=vgrad((20,120,150),(6,28,60))
    for i in range(5):
        x=200+i*170+30*math.sin(t*0.6+i); pts=[(x-30,0),(x+50,0),(x+260+60*math.sin(t+i),1500),(x+60,1500)]
        ov=np.zeros_like(img); poly(ov,pts,(255,255,255)); img+=ov*0.05
    return img
def bg_beach(t):
    img=vgrad((255,200,140),(170,215,235),0,900); img=np.concatenate([img,np.zeros((H-900,W,3),np.float32)],0)
    ell(img,760,520,140,140,(255,240,180),amb=0.95,spec=0,rim=(255,190,90))
    img[900:1150]=vgrad((40,130,170),(90,180,200),0,250)
    for k in range(7):
        y=930+k*34+6*math.sin(t*2+k); cv2.line(img,(0,int(y)),(W,int(y)),(220,240,245),3,cv2.LINE_AA)
    img[1150:]=vgrad((232,205,150),(190,155,100),0,H-1150)
    ell(img,540,1170,900,50,(245,248,250),amb=0.8,spec=0,alpha=0.8)
    for x,s in((150,1.0),(930,0.8)):
        cv2.line(img,(x,1230),(x+10,int(800*s+160)),(90,60,40),int(16*s),cv2.LINE_AA)
        for a in range(5):
            ang=-0.8+a*0.4; cv2.line(img,(x+10,int(800*s+160)),(int(x+10+math.sin(ang)*130*s),int(800*s+160-math.cos(ang)*60*s+30)),(50,120,60),int(10*s),cv2.LINE_AA)
    return img
def house(img,x,y,w,h,col,door=True):
    poly(img,[(x,y),(x+w,y),(x+w,y-h),(x,y-h)],col)
    poly(img,[(x+w,y),(x+w+int(w*0.25),y-20),(x+w+int(w*0.25),y-h-20),(x+w,y-h)],tuple(int(c*0.72) for c in col))
    poly(img,[(x,y-h),(x+w,y-h),(x+w+int(w*0.25),y-h-20),(x+int(w*0.25),y-h-20)],tuple(min(255,int(c*1.12)) for c in col))
    if door: poly(img,[(x+w*0.38,y),(x+w*0.62,y),(x+w*0.62,y-h*0.38),(x+w*0.38,y-h*0.38)],(70,44,30))
def bg_city(t,u):
    img=vgrad((255,190,120),(250,225,170),0,1050); img=np.concatenate([img,np.zeros((H-1050,W,3),np.float32)],0)
    ell(img,540,760-60*u,200,200,(255,246,200),amb=0.95,spec=0,rim=(255,200,100))
    for i in range(14):
        a=i*math.pi/7+t*0.05; cv2.line(img,(540,int(760-60*u)),(int(540+math.cos(a)*900),int(760-60*u+math.sin(a)*900)),(255,235,180),3,cv2.LINE_AA)
    img[1050:]=vgrad((205,160,105),(150,110,70),0,H-1050)
    for x,w,h,c in((20,170,330,(214,176,120)),(220,150,250,(200,160,108)),(380,200,420,(222,184,130)),(640,170,300,(205,168,115)),(830,190,380,(216,176,122))):
        house(img,x,1060,w,h,c)
    for x in (410,740): poly(img,[(x,1060-420-20),(x+60,1060-420-20),(x+30,1060-500)],(160,110,70))
    return img
def lightning(img,t,t0):
    ph=(t-t0)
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
        px,py=P(-40,-5); char(img,px,py-50*sc,52*sc,t,'fear' if hero=='fear' else 'calm',math.sin(t*6)*1.0)
    poly(img,[P(-300,10),P(300,10),P(230,160),P(-230,160)],(120,72,40))
    poly(img,[P(-300,10),P(300,10),P(290,36),P(-290,36)],(170,110,64))
def fishscene(img,t,u):
    fy=2350-1000*min(1,u*1.25)
    poly(img,[(540-60,fy+330),(540-330,fy+740),(540+330,fy+740),(540+60,fy+330)],(30,80,130))
    ell(img,540,fy,560,430,(52,120,170),rim=(120,200,220))
    ell(img,540,fy+150,430,300,(190,220,230),amb=0.55,spec=0.1)
    close=np.clip((u-0.72)/0.2,0,1); my=(1-close)*170+8
    ell(img,540,fy-250,360,my,(70,14,26),amb=0.9,spec=0.05)
    for k in range(-5,6):
        tx=540+k*58
        if my>40: poly(img,[(tx-22,fy-250-my*0.9),(tx+22,fy-250-my*0.9),(tx,fy-250-my*0.9+70)],(245,245,235))
    for sx in(-1,1):
        ell(img,540+sx*390,fy-110,62,62,(250,250,240),amb=0.7); ell(img,540+sx*385,fy-100,30,30,(10,10,16),spec=0.8)
    bt=min(1,u*1.0); jx=540+60*math.sin(t*3)*(1-bt); jy=620+bt*(fy-250-620+40)
    if close<0.98:
        sc=1-0.5*bt
        char(img,jx,jy,95*sc,t,'fear',math.sin(t*4))
    for i in range(24):
        bxx=(i*97+30*math.sin(t+i))%W; byy=(1900-(t*220+i*160))%H
        ell(img,bxx,byy,9+i%5*4,9+i%5*4,(180,230,240),amb=0.6,alpha=0.6)
def scene(t):
    if t<T[0]:
        img=bg1(t); u=t/T[0]
        char(img,540,1010,200,t,'calm',-1.0*min(1,u*2),(40,120,140)); z=1+0.07*u
    elif t<T[1]:
        u=(t-T[0])/(T[1]-T[0])
        # calm ship -> storm at chunk 7 -> thrown overboard chunk 9 -> calm at chunk 10
        if t<CT[7][0]: s=0.0
        elif t<CT[10][0]: s=min(1,(t-CT[7][0])/0.8)
        else: s=max(0.25,1-(t-CT[10][0])/0.8)
        img=sea(t,s)
        bx=540+30*math.sin(t*(1.2+s))+0*u; by=1180+(20+50*s)*math.sin(t*(1.6+s*1.2))
        rot=(0.03+0.15*s)*math.sin(t*(1.6+s*1.2)+0.4)
        over=CT[9][0]+0.6
        boat(img,bx,by,rot,1.45,t,hero=('fear' if (s>0.3 and t<over) else ('calm' if t<over else False)))
        if t>=over:
            k=t-over; jy=1050+k*260; 
            if jy<1500: char(img,bx+120+k*30,jy,52,t,'fear',0,(40,120,140))
            for r in range(3):
                rr=(k*260*(0.6+0.2*r)+30*r)%240
                if k<1.2: cv2.ellipse(img,(int(bx+150),1300),(int(40+rr),int(10+rr*0.25)),0,0,360,(230,245,250),4,cv2.LINE_AA)
        for i in range(int(70*s)):
            rx=(i*173+t*900)%1300-100; ry=(i*331+t*1800)%H
            cv2.line(img,(int(rx),int(ry)),(int(rx-18),int(ry+60)),(190,210,225),2,cv2.LINE_AA)
        if s>0.3: lightning(img,t,CT[7][0]+0.1)
        z=1+0.05*u
    elif t<T[2]:
        u=(t-T[1])/(T[2]-T[1]); img=bg3(t); fishscene(img,t,u); z=1+0.04*u
    elif t<T[3]:
        u=(t-T[2])/(T[3]-T[2]); img=bg_beach(t)
        char(img,540,1500,200+10*u,t,'calm',0.5*math.sin(t),(40,120,140)); z=1+0.06*u
    else:
        u=min(1,(t-T[3])/(T[4]-T[3])); img=bg_city(t,u)
        char(img,350,1210,170,t,'calm',0.8,(40,120,140))
        for i,x in enumerate((640,790,940)):
            char(img,x,1330,70,t+i,'calm',0,(120,110,100))
        z=1+0.06*u
    M=cv2.getRotationMatrix2D((W/2,H*0.55),0,z)
    return cv2.warpAffine(img.astype(np.uint8),M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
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
CH=["Can you outrun God","Jonah tried","God told him","to warn the wicked city","of Nineveh","But he boarded a ship","for Tarshish instead","A violent storm struck","and the sailors","threw him into the sea","The storm went calm","A great fish","prepared by the Lord","swallowed him","Three days","and three nights later","it set him on dry land","Jonah warned Nineveh","The people repented","and God spared the city"]
CAP=[textimg(c.upper(),104,(255,215,40,255),1330,12) for c in CH]
def captime(vs,vd):
    w=[len(c)+4 for c in CH]; tot=sum(w); t=vs; res=[]
    for l in w: d=vd*l/tot; res.append((t,t+d)); t+=d
    return res
VS,VD=float(sys.argv[1]),float(sys.argv[2])
CT=captime(VS,VD)
T=[CT[5][0],CT[11][0],CT[14][0],CT[17][0],DUR]
TITLE=textimg("JONAH",150,(255,255,255,255),210,14); SUB=textimg("THE PROPHET WHO RAN FROM GOD",52,(255,215,40,255),320,8)
PIN=pill("NINEVEH: GO THERE",520,"God's command"); PIN2=pill("TARSHISH: RAN AWAY",700,"Opposite direction")
DAYS=textimg("3 DAYS & 3 NIGHTS",84,(255,255,255,255),300,12)
CITY=pill("NINEVEH: SPARED",520,"Jonah 3")
END=textimg("JONAH 1 TO 3",110,(255,255,255,255),300,14); END2=textimg("FOLLOW FOR DAILY BIBLE STORIES",48,(255,215,40,255),420,8)
def frame(i):
    t=i/FPS; img=scene(t)
    if t<T[0]:
        blend(img,TITLE,min(1,t*4)); blend(img,SUB,min(1,max(0,(t-0.3)*4)))
        if t>CT[3][0]: blend(img,PIN,min(1,(t-CT[3][0])*4))
    if T[0]<=t<T[0]+2.4: blend(img,PIN2,min(1,(t-T[0])*4))
    if T[2]<=t<T[3]: blend(img,DAYS,min(1,(t-T[2])*3))
    if T[3]+0.5<=t<VS+VD+0.3: blend(img,CITY,min(1,(t-T[3]-0.5)*3))
    if t>=VS+VD+0.3: blend(img,END,min(1,(t-VS-VD-0.3)*3)); blend(img,END2,min(1,(t-VS-VD-0.6)*3))
    for (a,b),c in zip(CT,CAP):
        if a<=t<b+0.05:
            k=min(1,(t-a)*14); sc=0.8+0.2*(1-(1-k)**2)
            rs=cv2.resize(c,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA)
            canvas=np.zeros_like(c); h,w=rs.shape[:2]; y0=int(1330-1330*sc); x0=int(W/2-W/2*sc)
            canvas[y0:y0+h,x0:x0+w]=rs[:H-y0,:W]
            blend(img,canvas,1.0)
    f=min(1,t/0.2)*min(1,(DUR-t)/0.3)
    for tb in T[:4]:
        d=abs(t-tb)
        if d<0.12: f*=0.35+0.65*(d/0.12)
    return (img*f).astype(np.uint8)[:,:,::-1].tobytes()
if __name__=='__main__':
    if len(sys.argv)>3 and sys.argv[3]=='stills':
        import cv2 as c2
        for j,tt in enumerate([T[0]-0.6,T[1]-1.5,CT[9][0]+1.2,T[2]-0.4,T[3]-0.5,29.5]):
            c2.imwrite(f'still_{j}.jpg',np.frombuffer(frame(int(tt*FPS)),np.uint8).reshape(H,W,3)); print(j,round(tt,1))
        sys.exit()
    out=sys.argv[3] if len(sys.argv)>3 else 'story_v.mp4'
    p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','20','-preset','veryfast','-pix_fmt','yuv420p',out],stdin=subprocess.PIPE)
    n=int(DUR*FPS)
    with Pool(4) as pool:
        for b in pool.imap(frame,range(n),chunksize=4): p.stdin.write(b)
    p.stdin.close(); p.wait()
