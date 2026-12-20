"""Exact copy of the loopuzzle format: serif italic text, 10x10 arrow field A-J / 1-10, one arrow spins the wrong way.
Usage: python3 make_loop.py NUM OUT.mp4 [seed]"""
import sys, math, random, subprocess, os, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0,os.path.dirname(__file__))
import audio as m
W,H,FPS=1080,1920,30
FONT='/usr/share/fonts/truetype/google-fonts/Lora-Italic-Variable.ttf'
def font(sz,name=b'Italic'):
    f=ImageFont.truetype(FONT,sz); f.set_variation_by_name(name); return f
INK=(40,36,34); GRAY=(128,120,112)
# measured from the reference screen recording (screen -> 1080x1920 reel)
PITCH=79.6; X0=194; Y0=546
def background():
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    d=np.sqrt(((xx-540)/760)**2+((yy-900)/1250)**2); k=np.clip(1-d,0,1)**0.8
    edge=np.array((212,207,197),np.float32); mid=np.array((241,235,225),np.float32)
    img=edge[None,None,:]+(mid-edge)[None,None,:]*k[...,None]
    img=Image.fromarray(img.astype(np.uint8)); d=ImageDraw.Draw(img)
    def t(xy,s,f,fill): d.text(xy,s,font=f,fill=fill,anchor='mm')
    t((540,268),'one arrow is spinning',font(60),INK); t((540,343),'the wrong way',font(60),INK)
    t((540,422),'can you find it?',font(40),GRAY)
    for c in range(10): t((X0+c*PITCH,479),'ABCDEFGHIJ'[c],font(30),GRAY)
    for r in range(10): t((123 if r<9 else 117,Y0+r*PITCH),str(r+1),font(30),GRAY)
    d.line((395,1349,685,1349),fill=(165,158,150),width=2)
    return img,t
def build(num):
    img,t=background()
    t((540,1399),f'puzzle {num} of 100',font(46),INK); t((540,1452),'comment the square',font(33),GRAY)
    t((540,1648),f'follow for puzzle {num+1} tomorrow',font(30),GRAY)
    return cv2.cvtColor(np.array(img),cv2.COLOR_RGB2BGR)
def arrow(f,cx,cy,ang):
    a=math.radians(ang); dx,dy=math.sin(a),-math.cos(a); L=27
    P=lambda x,y:(int(round(x*16)),int(round(y*16)))
    tip=(cx+dx*L,cy+dy*L); tail=(cx-dx*L,cy-dy*L)
    cv2.line(f,P(*tail),P(*tip),INK[::-1],5,cv2.LINE_AA,4)
    for s in (150,-150):
        b=a+math.radians(s); cv2.line(f,P(*tip),P(tip[0]+math.sin(b)*17,tip[1]-math.cos(b)*17),INK[::-1],5,cv2.LINE_AA,4)
SAFE=(60,270,920,1430)   # x0,y0,x1,y1 clear of the TikTok/Reels/Shorts UI (top bar, right buttons, bottom caption)
def safe_frame(f,bbox):
    """scale+move the content bbox (x0,y0,x1,y1) into the platform-safe box; background edge is replicated"""
    bx0,by0,bx1,by1=bbox; sx0,sy0,sx1,sy1=SAFE
    s=min((sx1-sx0)/(bx1-bx0),(sy1-sy0)/(by1-by0))
    tx=(sx0+sx1)/2-s*(bx0+bx1)/2; ty=(sy0+sy1)/2-s*(by0+by1)/2
    return cv2.warpAffine(f,np.float32([[s,0,tx],[0,s,ty]]),(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE)
BBOX=(95,225,985,1670)
def render(num,out,seed=1,L=8.0):
    r=random.Random(seed); odd=(r.randrange(10),r.randrange(10)); off=r.choice([-1,1])*r.uniform(70,110)
    bg=build(num); N=int(L*FPS)
    pr=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','20','-preset','veryfast','-pix_fmt','yuv420p',out+'_v.mp4'],stdin=subprocess.PIPE)
    for k in range(N):
        f=bg.copy(); u=k/N
        for rr in range(10):
            for c in range(10):
                base=45-20*(rr+c)
                ang=base+off+360*u if (rr,c)==odd else base-360*u
                arrow(f,X0+c*PITCH,Y0+rr*PITCH,ang)
        pr.stdin.write(safe_frame(f,BBOX).tobytes())
    pr.stdin.close(); assert pr.wait()==0
    m.ticks(L,out+'_t.wav',seed=seed)
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',out+'_v.mp4','-i',out+'_t.wav','-filter_complex',"[1:a]aformat=sample_rates=44100:channel_layouts=mono,volume=0.27,alimiter=limit=0.95[a]",'-map','0:v','-map','[a]','-c:v','copy','-c:a','aac','-b:a','128k','-t',str(L),'-movflags','+faststart',out],check=True)
    os.remove(out+'_v.mp4'); os.remove(out+'_t.wav')
    return 'ABCDEFGHIJ'[odd[1]]+str(odd[0]+1)
if __name__=='__main__': print(render(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 1))
