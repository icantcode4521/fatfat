import numpy as np, cv2, math, subprocess, sys, random
from PIL import Image, ImageDraw, ImageFont
W,H,FPS,DUR=1080,1920,30,3
N=FPS*DUR
BG=(226,206,170); CELL=(246,238,218); INK=(20,18,16); AMB=(205,120,10)
BGR=lambda c:c[::-1]
F='/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'
def font(s): return ImageFont.truetype(F,s)
def fit(t,maxw,start):
    s=start
    while font(s).getlength(t)>maxw: s-=2
    return font(s)
VARIANTS={
 'A':("99% FAIL THIS TEST","FIND THE BACKWARDS CLOCK",(4,3)),   # col E(4) row 4(3)
 'B':("ONLY 1 IN 100 FIND IT","YOU GET 5 SECONDS",(1,5)),
 'C':("YOUR BRAIN CAN'T DO THIS","ONE CLOCK RUNS BACKWARDS",(5,1)),
}
COLS=7; CS=130; G=8; X0=92; Y0=590
def build(h1,h2):
    img=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(img)
    d.text((W//2,225),h1,font=fit(h1,1000,118),fill=INK,anchor='mm')
    d.text((W//2,345),h2,font=fit(h2,1000,70),fill=INK,anchor='mm')
    d.rounded_rectangle((150,410,930,466),radius=28,fill=INK)
    d.text((W//2,438),"COMMENT ITS SPOT  (EXAMPLE: C4)",font=font(32),fill=BG,anchor='mm')
    centers=[]
    for r in range(COLS):
        d.text((52,Y0+r*(CS+G)+CS//2),str(r+1),font=font(34),fill=INK,anchor='mm')
        for c in range(COLS):
            x=X0+c*(CS+G); y=Y0+r*(CS+G)
            d.rounded_rectangle((x,y,x+CS,y+CS),radius=18,fill=CELL)
            cx,cy=x+CS//2,y+CS//2; centers.append((cx,cy))
            d.ellipse((cx-57,cy-57,cx+57,cy+57),outline=INK,width=4)
            for k in range(12):
                a=k*math.pi/6; l=11 if k%3==0 else 6
                d.line((cx+math.sin(a)*(57-l-3),cy-math.cos(a)*(57-l-3),cx+math.sin(a)*54,cy-math.cos(a)*54),fill=INK,width=3 if k%3==0 else 2)
    d.text((W//2,1700),'COMMENT YOUR ANSWER',font=font(64),fill=INK,anchor='mm')
    for c in range(COLS):
        d.text((X0+c*(CS+G)+CS//2,Y0-28),"ABCDEFG"[c],font=font(34),fill=INK,anchor='mm')
    return np.array(img)[:,:,::-1].copy(),centers
def overlay(text,size):
    im=Image.new('RGBA',(W,200),(0,0,0,0)); ImageDraw.Draw(im).text((W//2,100),text,font=font(size),fill=INK+(255,),anchor='mm'); return np.array(im)
cm=overlay('COMMENT YOUR ANSWER',66); up=overlay("TIME'S UP. COMMENT NOW",64)
def paste(f,ov,y):
    a=ov[:,:,3:4]/255.0; reg=f[y:y+200]; reg[:]=(reg*(1-a)+ov[:,:,2::-1]*a).astype(np.uint8)
def hand(f,cx,cy,ang,l,th,col):
    cv2.line(f,(int(cx*16),int(cy*16)),(int((cx+math.sin(ang)*l)*16),int((cy-math.cos(ang)*l)*16)),col,th,cv2.LINE_AA,4)
def run(key):
    h1,h2,(oc,orow)=VARIANTS[key]; bg,centers=build(h1,h2)
    odd=orow*COLS+oc; random.seed(11+ord(key)); ph=[(random.random(),random.random()) for _ in range(COLS*COLS)]
    def frame_at(t):
        f=bg.copy(); u=t/DUR
        for i,(cx,cy) in enumerate(centers):
            s=-1 if i==odd else 1
            hand(f,cx,cy,2*math.pi*(ph[i][1]+s*u),31,5,BGR(INK))
            hand(f,cx,cy,2*math.pi*(ph[i][0]+s*4*u),47,3,BGR(INK))
            cv2.circle(f,(cx,cy),4,BGR(AMB),-1,cv2.LINE_AA)
        return f
    if len(sys.argv)>2: cv2.imwrite(f'still_{key}.png',frame_at(2.0)); return
    out=f'tmp_{key}.mp4'
    p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','30','-i','-','-c:v','libx264','-crf','18','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',out],stdin=subprocess.PIPE)
    for n in range(N): p.stdin.write(frame_at(n/FPS).tobytes())
    p.stdin.close(); assert p.wait()==0
run(sys.argv[1])
