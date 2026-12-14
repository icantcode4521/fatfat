import numpy as np, wave
SR=32000
def t_(d): return np.arange(int(d*SR))/SR
rng=np.random.default_rng(3)
def env(n,a,r):
    e=np.ones(n); na=int(a*SR); nr=int(r*SR)
    if na: e[:na]=np.linspace(0,1,na)
    if nr: e[-nr:]=np.linspace(1,0,nr)
    return e
def tick(f=1800,vol=0.18,d=0.03):
    t=t_(d); return vol*np.sin(2*np.pi*f*t)*np.exp(-t*140)
def ding(vol=0.35,d=1.6):
    t=t_(d); return vol*(np.sin(2*np.pi*880*t)+0.6*np.sin(2*np.pi*1318*t)+0.3*np.sin(2*np.pi*1760*t))*np.exp(-t*2.6)/1.9
def whoosh(d=0.6,vol=0.22):
    n=int(d*SR); nz=rng.standard_normal(n)
    k=np.ones(int(SR/900))/ (SR/900); lp=np.convolve(nz,k,'same')
    sweep=np.sin(2*np.pi*np.cumsum(np.linspace(300,1400,n))/SR)
    e=np.sin(np.pi*np.linspace(0,1,n))**1.5
    return vol*(0.7*lp*6+0.3*sweep)*e
def add(buf,snd,at):
    i=int(at*SR); j=min(len(buf),i+len(snd)); buf[i:j]+=snd[:j-i]
def puzzle():
    b=np.zeros(int(45*SR)); add(b,whoosh(),0.0)
    for s in range(2,33): add(b,tick(),s)
    for s in np.arange(33,39,0.5): add(b,tick(2300,0.22),s)
    add(b,ding(),39.0)
    add(b,tick(1200,0.12),44.0)
    return b
def hook():
    b=np.zeros(int(4*SR)); t=t_(4)
    riser=0.14*np.sin(2*np.pi*np.cumsum(np.linspace(180,720,len(t)))/SR)*np.linspace(0.2,1,len(t))
    b+=riser; add(b,ding(0.3,1.0),3.0); return b
def i16(x): return (np.clip(x,-1,1)*32000).astype(np.int16)
w=wave.open('sfx.wav','wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
w.writeframes(i16(hook()).tobytes())
p=i16(puzzle()).tobytes()
for _ in range(27): w.writeframes(p)
w.close()
