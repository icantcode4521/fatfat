"""Exact copy of the 'SPOT THE CHEATER' series (mglitchlab style): 8 columns A-H x 10 rows of neon stick figures, one cheater,
'COMMENT THE COORDINATE'.  Four variants copied from the reference recordings, picked by num % 4:
  0 arch  (purple bg) '1 PERSON NEVER ARCHES UP'      down-dog <-> up-dog yoga flow         (loop 10 s)
  1 drop  (navy bg)   '1 PERSON NEVER DROPS TO FLOOR' burpees, per-figure tempo             (loop 12 s)
  2 half  (navy bg)   '1 PERSON DOES HALF PULLS'      squat-pull on a rope/pulley            (loop 12 s)
  3 knee  (navy bg)   '1 PERSON LIFTS KNEE LOW'       shaded knee-raise, glow, reflection    (loop 9.6 s)
render(num,out,seed,L=None)->answer (e.g. 'B4').  Creator handle / app chrome of the reference are left out.
Figure poses were tracked frame by frame on the reference recordings (joint positions in reference screen px relative to the
cell: x from the column centre, y from the ground line)."""
import os, json, subprocess, wave, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
INTER = '/usr/share/fonts/opentype/inter/'
K = 1.0 / 0.903
SX0 = 45.6
COLS = 'ABCDEFGH'
PALETTE = [(250, 72, 125), (245, 205, 62), (48, 230, 242), (50, 238, 166), (180, 96, 248)]   # RGB: pink yellow cyan green purple
COL_X0, COL_DX, ROW_DY = 128.5, 90.65, 112.24
ORDER = ['arch', 'drop', 'half', 'knee']
LOOP_UNIT = dict(arch=25, drop=30, half=60, knee=48)    # frames per exercise cycle (drop: per = L/n, any whole second)
VAR = {
    'arch': dict(sub='1 PERSON NEVER ARCHES UP', g0=411.9, gcol=(131, 131, 145), bg='purple', day=10, part=3, L=10.0),
    'drop': dict(sub='1 PERSON NEVER DROPS TO FLOOR', g0=414.3, gcol=(52, 56, 73), bg='navy', day=10, part=1, L=12.0),
    'half': dict(sub='1 PERSON DOES HALF PULLS', g0=416.9, gcol=(62, 70, 92), bg='navy', day=10, part=5, L=12.0),
    'knee': dict(sub='1 PERSON LIFTS KNEE LOW', g0=407.9, gcol=(78, 80, 100), bg='navy', day=11, part=2, L=9.6),
}
DATA = json.loads(r"""{"arch":{"DOWN":{"foot":[-31.0,-3.5],"knee":[-21.0,-19.5],"hip":[-9.0,-39.0],"sho":[11.0,-20.0],"elb":[16.0,-10.0],"hand":[19.0,-6.5],"head":[14.0,-16.0]},"LOW":{"foot":[-31.0,-3.0],"knee":[-17.0,-14.0],"hip":[-6.0,-22.5],"sho":[14.0,-16.0],"elb":[12.0,-7.5],"hand":[17.5,-5.0],"head":[18.5,-16.5]},"UP":{"foot":[-31.0,-3.0],"knee":[-10.5,-3.5],"hip":[0.5,-10.0],"sho":[15.0,-26.0],"elb":[21.0,-32.5],"hand":[21.5,-6.5],"head":[23.5,-40.0]}},"drop":[{"foot":[-30.0,-1.0],"knee":[-21.5,-4.0],"hip":[15.0,-6.0],"sho":[9.5,-3.0],"elb":[17.5,-6.0],"hand":[18.0,-1.5],"head":[23.5,-8.0]},{"foot":[-30.0,-1.0],"knee":[-21.5,-4.0],"hip":[12.0,-6.0],"sho":[9.5,-3.0],"elb":[16.8,-6.8],"hand":[18.0,-1.5],"head":[23.5,-8.0]},{"foot":[-30.0,-1.8],"knee":[-21.5,-4.0],"hip":[-5.2,-6.0],"sho":[17.8,-7.5],"elb":[3.2,-6.8],"hand":[18.8,-1.5],"head":[23.5,-9.5]},{"foot":[-30.0,-1.8],"knee":[-23.8,-4.0],"hip":[-12.8,-6.0],"sho":[26.0,-10.5],"elb":[7.0,-6.8],"hand":[18.8,-1.5],"head":[24.2,-11.8]},{"foot":[-30.8,-1.8],"knee":[-24.5,-4.0],"hip":[-16.5,-6.0],"sho":[25.2,-12.8],"elb":[8.5,-7.5],"hand":[18.8,-2.2],"head":[24.2,-13.2]},{"foot":[-31.5,-1.8],"knee":[-25.2,-4.0],"hip":[-21.0,-6.0],"sho":[26.0,-15.0],"elb":[9.2,-9.8],"hand":[18.8,-2.2],"head":[25.0,-15.5]},{"foot":[-31.5,-1.8],"knee":[-26.0,-4.0],"hip":[-23.2,-6.0],"sho":[26.8,-18.0],"elb":[10.8,-11.2],"hand":[18.8,-2.2],"head":[25.0,-17.8]},{"foot":[-31.5,-1.8],"knee":[-26.8,-4.0],"hip":[-25.5,-6.0],"sho":[19.2,-18.0],"elb":[13.8,-11.2],"hand":[18.8,-2.2],"head":[24.2,-20.0]},{"foot":[-31.5,-1.8],"knee":[-26.0,-4.8],"hip":[-26.2,-6.0],"sho":[14.8,-19.5],"elb":[16.8,-6.0],"hand":[19.5,-2.2],"head":[24.2,-22.2]},{"foot":[-31.5,-1.8],"knee":[-24.5,-5.5],"hip":[-27.0,-6.0],"sho":[16.2,-21.0],"elb":[16.8,-7.5],"hand":[19.5,-2.2],"head":[24.2,-23.8]},{"foot":[-30.8,-1.8],"knee":[-24.5,-5.5],"hip":[-26.2,-6.0],"sho":[15.5,-22.5],"elb":[16.8,-8.2],"hand":[19.5,-2.2],"head":[23.5,-25.2]},{"foot":[-29.2,-1.8],"knee":[-23.0,-6.2],"hip":[-23.2,-7.5],"sho":[15.5,-24.0],"elb":[16.8,-9.0],"hand":[18.8,-2.2],"head":[22.8,-26.0]},{"foot":[-27.0,-1.8],"knee":[-19.2,-7.8],"hip":[-18.8,-10.5],"sho":[14.8,-24.0],"elb":[16.8,-7.5],"hand":[18.8,-2.2],"head":[21.2,-26.8]},{"foot":[-25.5,-1.8],"knee":[-15.5,-8.5],"hip":[-9.8,-15.8],"sho":[13.2,-23.2],"elb":[16.8,-7.5],"hand":[18.8,-2.2],"head":[19.8,-26.8]},{"foot":[-22.5,-1.8],"knee":[-11.0,-11.5],"hip":[-11.2,-15.8],"sho":[11.8,-23.2],"elb":[16.8,-6.0],"hand":[19.5,-2.2],"head":[18.2,-26.8]},{"foot":[-19.5,-1.8],"knee":[-10.2,-10.8],"hip":[-10.5,-16.5],"sho":[11.0,-23.2],"elb":[15.2,-7.5],"hand":[19.5,-1.5],"head":[16.0,-26.8]},{"foot":[-17.2,-1.8],"knee":[-8.0,-10.8],"hip":[-12.0,-16.5],"sho":[8.8,-22.5],"elb":[15.2,-6.0],"hand":[18.8,-2.2],"head":[14.5,-26.8]},{"foot":[-14.2,-1.8],"knee":[-5.8,-10.8],"hip":[-12.8,-17.2],"sho":[7.2,-22.5],"elb":[13.8,-7.5],"hand":[18.8,-2.2],"head":[12.2,-26.8]},{"foot":[-12.0,-1.8],"knee":[-4.2,-10.8],"hip":[-13.5,-17.2],"sho":[6.5,-23.2],"elb":[10.8,-9.0],"hand":[18.0,-2.2],"head":[10.8,-26.8]},{"foot":[-9.8,-1.8],"knee":[-2.0,-10.8],"hip":[-14.2,-18.0],"sho":[5.0,-23.2],"elb":[10.8,-8.2],"hand":[17.2,-2.2],"head":[8.5,-26.8]},{"foot":[-8.2,-1.8],"knee":[-0.5,-10.8],"hip":[-15.0,-18.8],"sho":[3.5,-23.2],"elb":[10.8,-8.2],"hand":[17.2,-2.2],"head":[7.0,-27.5]},{"foot":[-6.0,-1.8],"knee":[0.2,-12.2],"hip":[-15.0,-21.0],"sho":[0.5,-26.2],"elb":[10.0,-11.2],"hand":[15.0,-6.0],"head":[4.0,-30.5]},{"foot":[-5.2,-3.2],"knee":[0.2,-13.8],"hip":[-14.2,-24.0],"sho":[-1.0,-30.0],"elb":[10.8,-18.0],"hand":[10.5,-18.0],"head":[1.8,-35.8]},{"foot":[-5.2,-4.8],"knee":[-1.2,-16.8],"hip":[-12.0,-27.8],"sho":[-1.8,-37.5],"elb":[10.8,-30.0],"hand":[10.5,-30.0],"head":[-0.5,-42.5]},{"foot":[-6.0,-6.2],"knee":[-2.8,-19.0],"hip":[-9.8,-30.8],"sho":[-4.0,-43.5],"elb":[1.8,-38.2],"hand":[1.5,-38.2],"head":[-2.0,-48.5]},{"foot":[-6.0,-7.8],"knee":[-4.2,-22.0],"hip":[-8.2,-33.0],"sho":[-4.0,-52.5],"elb":[-8.8,-34.5],"hand":[-6.0,-39.8],"head":[-4.2,-55.2]},{"foot":[-6.0,-8.5],"knee":[-5.8,-25.0],"hip":[-6.8,-35.2],"sho":[-4.8,-56.2],"elb":[-8.0,-34.5],"hand":[-6.8,-36.0],"head":[-5.0,-59.0]},{"foot":[-6.0,-7.8],"knee":[-5.8,-22.8],"hip":[-6.0,-35.2],"sho":[-6.2,-64.5],"elb":[-5.8,-39.0],"hand":[-6.0,-39.0],"head":[-5.8,-59.0]},{"foot":[-6.0,-6.2],"knee":[-5.8,-31.0],"hip":[-6.0,-31.5],"sho":[-6.2,-51.8],"elb":[-6.5,-42.0],"hand":[-6.0,-41.2],"head":[-6.5,-57.5]},{"foot":[-6.8,-4.0],"knee":[-5.8,-20.5],"hip":[-6.0,-10.5],"sho":[-6.2,-51.0],"elb":[-6.5,-42.8],"hand":[-6.0,-42.0],"head":[-6.5,-56.8]},{"foot":[-6.0,-6.2],"knee":[-5.8,-21.2],"hip":[-6.0,-3.0],"sho":[-6.2,-56.2],"elb":[-6.5,-56.2],"hand":[-6.0,-42.8],"head":[-6.5,-54.5]},{"foot":[-6.0,-1.8],"knee":[-5.0,-18.2],"hip":[-6.0,-7.5],"sho":[-5.5,-51.8],"elb":[-5.0,-54.0],"hand":[-6.0,-35.2],"head":[-5.8,-52.2]},{"foot":[-6.0,-1.8],"knee":[-4.2,-16.0],"hip":[-6.0,-6.0],"sho":[-3.2,-50.2],"elb":[-5.0,-48.0],"hand":[-7.5,-24.0],"head":[-4.2,-48.5]},{"foot":[-6.0,-1.8],"knee":[0.2,-27.2],"hip":[-6.0,-18.0],"sho":[-1.8,-45.8],"elb":[-2.0,-43.5],"hand":[-9.8,-26.2],"head":[-2.8,-44.0]},{"foot":[-4.5,-1.8],"knee":[1.8,-24.2],"hip":[-3.8,-15.0],"sho":[-0.2,-39.8],"elb":[-1.2,-35.2],"hand":[-12.0,-24.0],"head":[-0.5,-39.5]},{"foot":[-4.5,-1.8],"knee":[3.2,-20.5],"hip":[8.2,-11.2],"sho":[-1.8,-30.8],"elb":[1.0,-32.2],"hand":[-13.5,-21.0],"head":[1.8,-35.0]},{"foot":[-5.2,-1.8],"knee":[4.0,-19.0],"hip":[9.8,-9.8],"sho":[0.5,-25.5],"elb":[4.8,-28.5],"hand":[-14.2,-19.5],"head":[4.0,-30.5]},{"foot":[-8.2,-1.0],"knee":[4.8,-19.0],"hip":[11.2,-8.2],"sho":[2.0,-24.0],"elb":[5.5,-25.5],"hand":[-14.2,-18.0],"head":[6.2,-28.2]},{"foot":[-11.2,-1.0],"knee":[4.0,-24.2],"hip":[15.0,-5.2],"sho":[5.0,-22.5],"elb":[4.0,-22.5],"hand":[-13.5,-18.0],"head":[10.0,-26.8]},{"foot":[-15.8,-2.5],"knee":[5.5,-25.0],"hip":[18.8,-2.2],"sho":[7.2,-24.0],"elb":[7.0,-22.5],"hand":[-12.0,-17.2],"head":[13.8,-26.8]},{"foot":[-18.8,-5.5],"knee":[10.0,-25.0],"hip":[18.8,-2.2],"sho":[10.2,-24.8],"elb":[13.0,-23.2],"hand":[-9.8,-17.2],"head":[18.2,-27.5]},{"foot":[-24.8,-4.8],"knee":[13.0,-25.0],"hip":[18.8,-2.2],"sho":[13.2,-24.0],"elb":[16.0,-23.2],"hand":[-7.5,-17.2],"head":[21.2,-26.8]},{"foot":[-27.0,-4.8],"knee":[13.0,-23.5],"hip":[18.8,-2.2],"sho":[13.2,-23.2],"elb":[17.5,-22.5],"hand":[-2.2,-17.2],"head":[22.8,-26.0]},{"foot":[-28.5,-4.8],"knee":[13.8,-19.8],"hip":[18.8,-2.2],"sho":[14.0,-19.5],"elb":[19.8,-19.5],"hand":[-5.2,-14.2],"head":[25.0,-22.2]},{"foot":[-27.8,-4.8],"knee":[13.8,-16.0],"hip":[18.0,-2.2],"sho":[11.8,-12.8],"elb":[20.5,-16.5],"hand":[-2.2,-11.2],"head":[25.0,-18.5]},{"foot":[-31.5,-2.5],"knee":[11.5,-12.2],"hip":[18.0,-2.2],"sho":[7.2,-9.8],"elb":[26.5,-13.5],"hand":[-1.5,-8.2],"head":[24.2,-14.0]},{"foot":[-30.8,-2.5],"knee":[12.2,-8.5],"hip":[18.0,-2.2],"sho":[4.2,-6.8],"elb":[25.0,-9.0],"hand":[6.0,-6.8],"head":[24.2,-10.2]}],"up":[{"foot":[-6.0,-3.0],"knee":[0.0,-13.0],"hip":[-13.0,-23.0],"sho":[-2.5,-36.0],"elb":[-8.4,-28.2],"hand":[-15.9,-22.9],"head":[1.5,-40.5]},{"foot":[-5.8,-3.8],"knee":[-0.8,-13.0],"hip":[-12.0,-23.2],"sho":[-2.2,-37.0],"elb":[-10.5,-25.5],"hand":[-11.5,-24.2],"head":[1.0,-42.0]},{"foot":[-5.5,-3.8],"knee":[-0.8,-13.5],"hip":[-11.8,-24.2],"sho":[-2.2,-39.2],"elb":[-4.9,-30.9],"hand":[-9.5,-20.5],"head":[0.0,-43.5]},{"foot":[-6.0,-3.8],"knee":[-1.5,-13.0],"hip":[-4.2,-18.0],"sho":[-2.2,-41.2],"elb":[-11.2,-25.5],"hand":[-7.8,-21.2],"head":[-0.8,-44.8]},{"foot":[-6.0,-3.8],"knee":[-2.0,-13.5],"hip":[-3.8,-15.8],"sho":[-2.2,-43.5],"elb":[-11.2,-25.5],"hand":[-7.8,-21.2],"head":[-1.8,-46.5]},{"foot":[-6.0,-3.8],"knee":[-2.2,-14.5],"hip":[-10.2,-27.0],"sho":[-3.8,-43.0],"elb":[-8.2,-31.8],"hand":[-9.2,-28.0],"head":[-2.8,-48.0]},{"foot":[-6.0,-3.8],"knee":[-3.0,-15.2],"hip":[-9.5,-27.0],"sho":[-5.0,-46.2],"elb":[3.9,-39.5],"hand":[10.3,-34.3],"head":[-3.8,-48.8]},{"foot":[-6.0,-3.8],"knee":[-3.5,-16.0],"hip":[-9.0,-27.0],"sho":[-5.0,-52.8],"elb":[-1.2,-46.3],"hand":[12.0,-42.9],"head":[-4.0,-47.8]},{"foot":[-6.0,-3.8],"knee":[-4.5,-16.8],"hip":[-8.2,-27.0],"sho":[-6.8,-47.8],"elb":[11.0,-50.6],"hand":[11.2,-50.4],"head":[-5.8,-50.8]},{"foot":[-6.0,-4.0],"knee":[-4.5,-17.2],"hip":[-8.0,-28.8],"sho":[-7.5,-47.2],"elb":[-0.9,-52.6],"hand":[8.7,-57.0],"head":[-6.2,-52.2]},{"foot":[-6.0,-4.5],"knee":[-5.0,-18.8],"hip":[-7.5,-29.2],"sho":[-7.8,-52.8],"elb":[-3.0,-53.5],"hand":[5.2,-61.8],"head":[-7.0,-52.8]},{"foot":[-6.0,-4.8],"knee":[-5.2,-17.8],"hip":[-8.0,-37.8],"sho":[-7.5,-52.8],"elb":[-2.0,-57.2],"hand":[2.4,-63.2],"head":[-7.5,-53.2]},{"foot":[-6.0,-4.8],"knee":[-5.2,-18.0],"hip":[-8.0,-40.5],"sho":[-7.5,-50.8],"elb":[-7.5,-55.8],"hand":[-7.8,-28.8],"head":[-7.5,-54.2]},{"foot":[-6.0,-4.8],"knee":[-5.2,-18.0],"hip":[-8.0,-36.8],"sho":[-7.5,-52.5],"elb":[-6.9,-53.1],"hand":[-0.2,-65.2],"head":[-8.0,-54.2]},{"foot":[-6.0,-4.8],"knee":[-5.2,-18.2],"hip":[-8.0,-43.0],"sho":[-7.5,-29.5],"elb":[-7.9,-51.4],"hand":[-0.2,-65.2],"head":[-8.0,-54.2]},{"foot":[-6.0,-4.8],"knee":[-5.2,-18.2],"hip":[-8.0,-39.2],"sho":[-7.5,-51.8],"elb":[-6.9,-53.2],"hand":[-0.2,-65.2],"head":[-8.0,-54.2]}],"dn":[{"foot":[-7.0,-5.0],"knee":[-5.5,-16.5],"hip":[-7.0,-22.5],"sho":[-9.5,-52.5],"elb":[-3.6,-59.1],"hand":[-0.2,-65.2],"head":[-9.0,-53.5]},{"foot":[-7.0,-5.0],"knee":[-5.5,-17.0],"hip":[-7.0,-22.2],"sho":[-9.5,-53.0],"elb":[-4.6,-56.7],"hand":[0.8,-64.4],"head":[-8.2,-53.0]},{"foot":[-7.0,-4.5],"knee":[-5.5,-17.2],"hip":[-7.0,-21.2],"sho":[-9.2,-51.2],"elb":[-2.3,-56.8],"hand":[2.6,-62.8],"head":[-8.2,-52.8]},{"foot":[-7.0,-4.2],"knee":[-5.0,-16.5],"hip":[-7.0,-21.8],"sho":[-9.2,-39.5],"elb":[-6.9,-50.5],"hand":[5.5,-60.5],"head":[-8.0,-52.8]},{"foot":[-7.0,-4.2],"knee":[-4.8,-16.5],"hip":[-7.0,-21.5],"sho":[-8.8,-34.2],"elb":[-7.4,-48.6],"hand":[8.5,-56.5],"head":[-7.5,-52.2]},{"foot":[-7.0,-3.8],"knee":[-4.8,-16.5],"hip":[-7.0,-22.0],"sho":[-9.8,-28.0],"elb":[-7.1,-47.8],"hand":[11.0,-50.5],"head":[-6.2,-51.0]},{"foot":[-6.8,-3.8],"knee":[-4.2,-16.0],"hip":[-7.0,-21.8],"sho":[-9.2,-27.2],"elb":[-7.0,-47.0],"hand":[11.3,-43.8],"head":[-6.0,-50.5]},{"foot":[-7.0,-4.0],"knee":[-4.0,-15.2],"hip":[-7.0,-21.2],"sho":[-10.0,-27.2],"elb":[-5.9,-46.1],"hand":[10.3,-37.0],"head":[-4.5,-49.0]},{"foot":[-6.8,-3.8],"knee":[-3.2,-15.0],"hip":[-7.0,-20.5],"sho":[-10.5,-26.8],"elb":[-5.0,-45.4],"hand":[7.0,-30.5],"head":[-3.8,-48.2]},{"foot":[-6.5,-4.0],"knee":[-2.8,-14.5],"hip":[-7.8,-20.0],"sho":[-11.5,-26.5],"elb":[-5.2,-41.2],"hand":[3.5,-29.5],"head":[-3.0,-47.0]},{"foot":[-6.2,-4.0],"knee":[-2.5,-14.2],"hip":[-9.8,-23.0],"sho":[-4.0,-40.5],"elb":[-11.9,-26.0],"hand":[-2.2,-22.6],"head":[-2.2,-46.0]},{"foot":[-6.2,-3.5],"knee":[-2.5,-14.2],"hip":[-9.2,-22.0],"sho":[-12.0,-25.5],"elb":[-4.2,-39.2],"hand":[-4.8,-25.0],"head":[-1.5,-44.5]},{"foot":[-7.0,-3.5],"knee":[-1.0,-12.8],"hip":[-9.2,-21.5],"sho":[-11.8,-24.2],"elb":[-2.5,-40.2],"hand":[-8.5,-25.0],"head":[-0.8,-43.5]},{"foot":[-6.2,-3.5],"knee":[-1.0,-13.2],"hip":[-12.8,-23.0],"sho":[-1.5,-38.5],"elb":[-13.0,-23.8],"hand":[-14.0,-21.0],"head":[0.0,-42.2]},{"foot":[-6.2,-3.5],"knee":[-1.0,-12.8],"hip":[-13.5,-23.5],"sho":[-4.5,-34.5],"elb":[-12.9,-24.1],"hand":[-16.8,-22.8],"head":[0.0,-40.8]},{"foot":[-6.2,-3.5],"knee":[-0.8,-12.8],"hip":[-14.2,-23.0],"sho":[-2.8,-35.8],"elb":[-12.2,-26.1],"hand":[-17.7,-23.0],"head":[0.8,-40.2]},{"foot":[-6.2,-3.5],"knee":[-0.2,-12.8],"hip":[-14.5,-22.5],"sho":[-3.2,-35.0],"elb":[-15.8,-23.4],"hand":[-18.8,-23.8],"head":[0.8,-40.0]},{"foot":[-6.2,-3.5],"knee":[-0.8,-12.8],"hip":[-14.5,-22.5],"sho":[-3.8,-34.0],"elb":[-16.3,-24.6],"hand":[-19.4,-24.2],"head":[0.8,-39.5]}],"knee":{"lift":{"foot":[-11.0,-2.0],"knee":[-12.0,-2.0],"hip":[-13.0,-31.0],"sho":[-13.5,-42.0],"elb":[-9.5,-52.5],"hand":[-2.5,-53.0],"head":[-9.5,-58.0],"kneeB":[1.0,-41.0],"footB":[1.0,-30.5]},"stand":{"foot":[-11.5,-16.5],"knee":[-12.0,-24.5],"hip":[-13.0,-33.5],"sho":[-13.0,-51.0],"elb":[-11.0,-36.5],"hand":[-7.0,-38.5],"head":[-12.5,-58.0],"kneeB":[-11.5,-19.0],"footB":[-11.5,-5.0]},"liftc":{"foot":[-12.0,-1.5],"knee":[-13.0,-1.5],"hip":[-13.5,-31.5],"sho":[-13.0,-42.0],"elb":[-10.5,-54.0],"hand":[-9.0,-51.0],"head":[-10.5,-57.5],"kneeB":[-1.0,-31.0],"footB":[3.0,-26.0]}}}""")


def rx(x): return (x + SX0) * K
def ry(y): return y * K


# ------------------------------------------------------------------ background
def background(kind):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sxs = xx / K - SX0
    sy = yy / K
    if kind == 'purple':
        ys = np.array([0, 120, 300, 440, 560, 780, 900, 1200, 1500, 1920], np.float32)
        top = np.array([(14, 8, 22), (13, 7, 21), (17, 7, 23), (20, 10, 26), (22, 12, 30), (24, 12, 29), (27, 13, 32), (28, 14, 35),
                        (25, 13, 36), (25, 13, 36)], np.float32)
        add = np.array((29, 8, 17), np.float32)
    else:
        ys = np.array([0, 120, 300, 440, 560, 670, 780, 900, 1100, 1330, 1500, 1920], np.float32)
        top = np.array([(7, 11, 24), (7, 11, 24), (9, 13, 30), (10, 16, 33), (11, 19, 37), (13, 19, 38), (14, 21, 42), (14, 23, 44),
                        (16, 23, 46), (15, 22, 47), (15, 22, 45), (15, 22, 47)], np.float32)
        add = np.array((8, 23, 28), np.float32)
    col = np.stack([np.interp(sy[:, 0], ys, top[:, i]) for i in range(3)], -1)
    edge = np.broadcast_to(col[:, None, :], (H, W, 3))
    d = np.sqrt(((sxs - 442.0) / 480.0) ** 2 + ((sy - 950.0) / 830.0) ** 2)
    f = np.clip(1.0 - d, 0, 1)
    f = 0.5 * f + 0.5 * f * f * (3 - 2 * f)
    return edge + f[..., None] * add          # RGB float


# ------------------------------------------------------------------ text
def _font(sz, name='Inter-Regular.otf'):
    return ImageFont.truetype(INTER + name, int(round(sz)))


def put_text(img, text, x0s, cy_s, cap_s, color, sp_px=0.0, anchor='l', weight='Inter-Regular.otf'):
    """tracked text. x0s: left ink edge ('l') or centre ('c') in screen px; cap_s cap height (screen px); sp_px extra spacing (reel px)."""
    f = _font(cap_s * K / 0.727, weight)
    adv = [f.getlength(c) for c in text]
    b0 = f.getbbox(text[0]); b1 = f.getbbox(text[-1])
    ink = sum(adv) + sp_px * (len(text) - 1) - b0[0] - (adv[-1] - b1[2])
    left = rx(x0s) if anchor == 'l' else rx(x0s) - ink / 2.0
    hb = f.getbbox('H')
    ytop = ry(cy_s) - (hb[1] + hb[3]) / 2.0
    lay = Image.new('L', (W, H), 0)
    d = ImageDraw.Draw(lay)
    x = left - b0[0]
    for c, a in zip(text, adv):
        d.text((x, ytop), c, font=f, fill=255)
        x += a + sp_px
    a = np.asarray(lay, np.float32)[..., None] / 255.0
    img[:] = img * (1 - a) + np.array(color, np.float32) * a


def fit_sp(text, x0s, x1s, cap_s, weight='Inter-Regular.otf'):
    f = _font(cap_s * K / 0.727, weight)
    adv = [f.getlength(c) for c in text]
    b0 = f.getbbox(text[0]); b1 = f.getbbox(text[-1])
    ink = sum(adv) - b0[0] - (adv[-1] - b1[2])
    return ((x1s - x0s) * K - ink) / (len(text) - 1)


SP_DAY = SP_TITLE = SP_SUB = SP_COMMENT = SP_COL = None


def init_sp():
    global SP_DAY, SP_TITLE, SP_SUB, SP_COMMENT
    SP_DAY = fit_sp('DAY 10', 304, 383, 13.5)
    SP_TITLE = fit_sp('SPOT THE CHEATER', 240, 645, 23.5)
    SP_SUB = fit_sp('1 PERSON NEVER ARCHES UP', 259, 624, 14.5)
    SP_COMMENT = fit_sp('COMMENT THE COORDINATE', 252, 631, 15)


def static_layer(var, day, part):
    V = VAR[var]
    init_sp()
    img = background(V['bg']).astype(np.float32)
    put_text(img, f'DAY {day}', 304, 162.5, 13.5, (150, 150, 176), SP_DAY)
    put_text(img, '\u00b7', 408.3, 162.5, 13.5, (150, 150, 176), 0, 'c')
    put_text(img, f'PART {part} OF 5', 434, 162.5, 13.5, (150, 150, 176), SP_DAY)
    put_text(img, 'SPOT THE CHEATER', 441.5, 210.5, 23.5, (246, 246, 250), SP_TITLE, 'c')
    put_text(img, V['sub'], 441.5, 253, 14.5, (165, 168, 196), SP_SUB, 'c')
    put_text(img, 'COMMENT THE COORDINATE', 441.5, 1545.5, 15, (78, 82, 108), SP_COMMENT, 'c')
    for c in range(8):
        put_text(img, COLS[c], COL_X0 + COL_DX * c, 324, 14, (118, 120, 146), 0, 'c')
    for r in range(10):
        put_text(img, str(r + 1), 40.5, 385 + ROW_DY * r, 14, (112, 114, 140), 0, 'c')
    # ground lines
    ss = 4
    lay = np.zeros((H * 1, W, 3), np.float32)
    gl = np.zeros((H, W), np.float32)
    big = np.zeros((H // 1, W), np.uint8)
    for r in range(10):
        for c in range(8):
            if var == 'knee':
                continue
            cx = rx(COL_X0 + COL_DX * c); gy = ry(V['g0'] + ROW_DY * r)
            hw = 36.3 * K
            cv2.line(big, (int(round((cx - hw) * 16)), int(round(gy * 16))), (int(round((cx + hw) * 16)), int(round(gy * 16))),
                     255, int(round((2.4 if var == 'arch' else 2.2) * K)), cv2.LINE_AA, 4)
    a = big.astype(np.float32)[..., None] / 255.0
    img = img * (1 - a) + np.array(V['gcol'], np.float32) * a
    return img


# ------------------------------------------------------------------ figures
SS = 4
RW, RU, RD = 72, 100, 34        # region half width, up, down (reel px) around (cx, ground)


def lerp(a, b, t): return a + (b - a) * t


def pose_lerp(p, q, t):
    return {k: (lerp(p[k][0], q[k][0], t), lerp(p[k][1], q[k][1], t)) for k in p}


class Canvas:
    def __init__(self, bw=RW * 2, bh=RU + RD, ox=RW, oy=RU, ss=SS):
        self.ss = ss; self.ox = ox; self.oy = oy
        self.col = np.zeros((bh * ss, bw * ss, 3), np.uint8)
        self.al = np.zeros((bh * ss, bw * ss), np.uint8)
        self.bw, self.bh = bw, bh

    def P(self, p):
        return (int(round((self.ox + p[0] * K) * self.ss)), int(round((self.oy + p[1] * K) * self.ss)))

    def line(self, a, b, w, col):
        t = max(1, int(round(w * K * self.ss)))
        for img, c in ((self.col, col), (self.al, 255)):
            cv2.line(img, self.P(a), self.P(b), c, t, cv2.LINE_AA)
            cv2.circle(img, self.P(a), t // 2, c, -1, cv2.LINE_AA)
            cv2.circle(img, self.P(b), t // 2, c, -1, cv2.LINE_AA)

    def circle(self, p, r, col):
        for img, c in ((self.col, col), (self.al, 255)):
            cv2.circle(img, self.P(p), int(round(r * K * self.ss)), c, -1, cv2.LINE_AA)

    def ring(self, p, r, w, col):
        for img, c in ((self.col, col), (self.al, 255)):
            cv2.circle(img, self.P(p), int(round(r * K * self.ss)), c, max(1, int(round(w * K * self.ss))), cv2.LINE_AA)

    def blit(self, img, cx, gy):
        ds = lambda x: cv2.resize(x, (self.bw, self.bh), interpolation=cv2.INTER_AREA)
        col = ds(self.col).astype(np.float32); al = ds(self.al).astype(np.float32)[..., None] / 255.0
        x0 = int(round(cx)) - self.ox; y0 = int(round(gy)) - self.oy
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(W, x0 + self.bw), min(H, y0 + self.bh)
        c = col[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]; a = al[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
        reg = img[sy0:sy1, sx0:sx1]
        # colour canvas is premultiplied-ish (drawn on black): normalise by alpha where partial
        img[sy0:sy1, sx0:sx1] = reg * (1 - a) + c


def body(cv, pose, w, hr, col, chains):
    for ch in chains:
        pts = [pose[n] for n in ch]
        for a, b in zip(pts[:-1], pts[1:]):
            cv.line(a, b, w, col)
    cv.circle(pose['head'], hr, col)


# ---- timing models
def smooth(x):
    x = min(1.0, max(0.0, x)); return x * x * (3 - 2 * x)


def arch_pose(t, ph, par, cheat):
    D, Lw, U = DATA['arch']['DOWN'], DATA['arch']['LOW'], DATA['arch']['UP']
    half = 25.0 / 30.0 / 2.0
    x = (t + ph) / half
    k = int(np.floor(x)); d = abs(x - k - 0.5) * 2 if False else None
    # LOW occurs at x integer; distance (s) to nearest LOW
    dist = min(x - np.floor(x), np.ceil(x) - x) * half
    w = min(1.0, dist / 0.135)
    w = 0.5 * w + 0.5 * smooth(w)
    kind = (int(np.round(x - 0.5)) + par) % 2          # which plateau follows
    target = D if kind == 0 else U
    if kind == 1 and cheat:
        target = pose_lerp(Lw, U, 0.58)
    return pose_lerp(Lw, target, w), (1 if kind == 1 else 0)


def drop_pose(t, per, ph, cheat):
    tr = DATA['drop']; n = len(tr)
    fi = ((t + ph) / per % 1.0) * n
    i = int(fi) % n; f = fi - int(fi)
    p = pose_lerp(tr[i], tr[(i + 1) % n], f)
    if cheat:
        plank = tr[15]
        # distance below plank: frames on the ground (start/end of the track)
        lowness = 1.0 if (fi < 11.0 or fi > 40.0) else 0.0
        if fi < 11.0: lowness = 1 - smooth((fi - 8.0) / 3.0) if fi > 8.0 else 1.0
        if fi > 40.0: lowness = smooth((fi - 40.0) / 3.0)
        p = pose_lerp(p, pose_lerp(plank, p, 0.58), lowness)
    return p


def half_u(t, ph, per=2.0):
    """returns pose for cycle position: bottom hold 21f, rise 13f, top hold 12f, fall 14f (60 frames)"""
    up, dn = DATA['up'], DATA['dn']
    fi = ((t + ph) / per % 1.0) * 60.0
    if fi < 21:
        return dn[15], 0.0
    if fi < 34:
        x = fi - 21; i = int(x); f = x - i
        return pose_lerp(up[i], up[min(i + 1, 12)], f), x / 13.0
    if fi < 46:
        return up[13], 1.0
    x = fi - 46; i = 1 + int(x); f = x - int(x)
    return pose_lerp(dn[i], dn[min(i + 1, 15)], f), 1 - x / 14.0


def knee_state(t, ph, per):
    """lift amount 0..1 : stand 14f, rise 6f, hold 18f, fall 9f  (47 of 48.5 frames)"""
    fi = ((t + ph) / per % 1.0) * 48.0
    if fi < 14: return 0.0
    if fi < 20: return smooth((fi - 14) / 6.0)
    if fi < 38: return 1.0
    if fi < 47: return 1 - smooth((fi - 38) / 9.0)
    return 0.0


# ---- variant drawers
def draw_arch(img, cx, gy, pose, col, kind):
    cv = Canvas()
    body(cv, pose, 5.3, 4.8, col, [['foot', 'knee', 'hip', 'sho'], ['sho', 'elb', 'hand']])
    cv.circle(pose['hand'], 2.0, (250, 250, 252))
    cv.blit(img, cx, gy)


def draw_drop(img, cx, gy, pose, col):
    cv = Canvas()
    body(cv, pose, 4.3, 4.2, col, [['foot', 'knee', 'hip', 'sho'], ['sho', 'elb', 'hand']])
    cv.blit(img, cx, gy)


ROPE = (200, 160, 185)


def draw_half(img, cx, gy, pose, col):
    cv = Canvas()
    P = (24.0, -65.5); Q = 25.8
    rc = (142, 152, 178)
    cv.line((Q, -65.5), (Q, -11.0), 1.3, rc)
    cv.line(P, pose['hand'], 1.3, rc)
    cv.line((21.5, -65.5), (Q, -65.5), 1.3, rc)
    cv.circle((Q - 0.3, -6.5), 2.4, (58, 68, 92))
    cv.ring((Q - 0.3, -6.5), 4.6, 1.2, rc)
    body(cv, pose, 5.0, 4.6, col, [['foot', 'knee', 'hip', 'sho'], ['sho', 'elb', 'hand']])
    cv.circle(pose['hand'], 2.3, (252, 252, 252))
    cv.blit(img, cx, gy)


def draw_knee(img, cx, gy, pose, col, lift):
    mu = tuple(0.8 * v + 0.2 * 170 for v in col); base = tuple(int(v * 0.88) for v in mu)
    hi = tuple(int(min(255, v * 0.9 + 60)) for v in mu)
    # ground: gray line with coloured middle segment + reflection
    hw = 38.5 * K
    cxr = cx
    ov = np.zeros((H, W), np.uint8)
    cvl = Canvas()
    cvl.line((-38.5, 0.0), (38.5, 0.0), 2.4, (78, 80, 100))
    cvl.line((-24.0, 0.0), (22.0, 0.0), 2.0, tuple(int(v * 0.5) for v in col))
    cvl.blit(img, cx, gy)
    # reflection streak under standing foot
    fx = pose['foot'][0] * K
    x0, x1 = int(cx + fx - 3), int(cx + fx + 3)
    y0, y1 = int(gy + 4), int(gy + 20)
    ys = np.linspace(1, 0, y1 - y0)[:, None, None] ** 1.5 * 0.16
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - ys) + np.array(col, np.float32) * ys
    # glow around knee when lifted
    if lift > 0.02:
        kx = cx + pose['kneeB'][0] * K; ky = gy + pose['kneeB'][1] * K
        R = 14
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
        d = np.sqrt(xx * xx + yy * yy) / R
        g = np.clip(1 - d, 0, 1) ** 1.6 * 0.45 * lift + np.exp(-((d - 0.62) / 0.12) ** 2) * 0.12 * lift
        ix, iy = int(round(kx)), int(round(ky))
        reg = img[iy - R:iy + R + 1, ix - R:ix + R + 1]
        img[iy - R:iy + R + 1, ix - R:ix + R + 1] = reg * (1 - g[..., None]) + np.array(hi, np.float32) * g[..., None]
    cv = Canvas()
    chains = [['hip', 'kneeB', 'footB'], ['foot', 'knee', 'hip', 'sho'], ['sho', 'elb', 'hand']]
    body(cv, pose, 6.0, 4.9, base, chains)
    for ch in chains:                      # tube highlight
        pts = [pose[n] for n in ch]
        for a, b in zip(pts[:-1], pts[1:]):
            a2 = (a[0] - 0.7, a[1]); b2 = (b[0] - 0.7, b[1])
            cv.line(a2, b2, 2.6, hi)
    cv.circle((pose['head'][0] - 1.2, pose['head'][1] - 1.2), 2.6, hi)
    wh = (252, 252, 252)
    for fp in (pose['foot'], pose['footB']):
        cv.line((fp[0] - 1.5, fp[1] - 0.8), (fp[0] + 4.5, fp[1] - 0.8), 2.4, wh)
    cv.circle(pose['hand'], 2.2, wh)
    cv.circle(pose['kneeB'], 2.0 + 0.3 * lift, wh) if lift > 0.3 else None
    cv.blit(img, cx, gy)


def knee_pose(lift, cheat):
    kp = DATA['knee']
    st = {'foot': (-11, -2), 'knee': (-12, -17), 'hip': (-13, -31), 'sho': (-13, -50), 'elb': (-11, -37), 'hand': (-5, -38.5),
          'head': (-12.5, -58), 'kneeB': (-11.5, -17), 'footB': (-11.5, -3)}
    lf = kp['liftc'] if cheat else kp['lift']
    lf = dict(lf); lf['foot'] = (-11, -2); lf['knee'] = (-12, -17); lf['hip'] = (-13, -31)
    return pose_lerp(st, lf, lift)


# ------------------------------------------------------------------ audio
def make_audio(L, seed, path, SR=48000):
    """seamless loop: a whole number of 16-step bars fills exactly L seconds (step length adapted if L is not a multiple of 2 s),
    note tails that run past the end wrap round to the start, no fades, so the last sample flows into the first."""
    rng = np.random.RandomState(seed)
    n = int(round(L * SR)); y = np.zeros(n, np.float32)
    bars = max(1, int(round(L / 2.0)))
    P = L / (bars * 16)                      # 0.125 s (120 BPM 16ths) whenever L is a multiple of 2 s
    N = lambda m: 440.0 * 2 ** ((m - 69) / 12)
    def add(t0, sig):
        i = int(round(t0 * SR)) % n
        idx = (i + np.arange(len(sig))) % n
        np.add.at(y, idx, sig.astype(np.float32))
    tt = lambda d: np.arange(int(d * SR)) / SR
    def kick():
        t = tt(0.16); f = 62 + 70 * np.exp(-t * 40)
        return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 17) * 1.0
    def tick():
        t = tt(0.03); x = rng.randn(len(t)) * np.exp(-t * 220)
        return np.diff(np.concatenate([[0], x])) * 0.35
    def pluck(f, d=0.22, g=0.5):
        t = tt(d); x = sum(np.sin(2 * np.pi * f * h * t) / h ** 1.3 for h in (1, 2, 3, 4)) * np.exp(-t * 15)
        x *= np.minimum(1, t / 0.003); return x * g
    def bass(f, d=0.2):
        t = tt(d); return np.sin(2 * np.pi * f * t) * np.exp(-t * 9) * 0.9 + 0.3 * np.sin(4 * np.pi * f * t) * np.exp(-t * 14)
    root = [48, 48, 51, 46][seed % 4]
    mel = [0, 7, 12, 7, 15, 12, 7, 3, 0, 7, 12, 15, 19, 15, 12, 7]
    for k in range(bars * 16):
        t0 = k * P; st = k % 16
        add(t0, tick() * (1.0 if st % 2 == 0 else 0.6))
        if st % 4 in (0, 2): add(t0, kick() * (1.0 if st % 4 == 0 else 0.7))
        if st % 2 == 1 and st % 8 != 7: add(t0, bass(N(root - 12 + (0 if st < 8 else 2)), 0.2) * 0.7)
        if st % 2 == 0: add(t0, pluck(N(root + 12 + mel[st]), 0.2, 0.55))
        if st in (3, 11): add(t0, pluck(N(root + 24 + mel[(st + 5) % 16]), 0.3, 0.35))
    y = np.tanh(1.5 * y / (np.abs(y).max() + 1e-9))
    y *= 0.15 / (np.sqrt((y ** 2).mean()) + 1e-9)
    pk = np.abs(y).max()
    if pk > 0.89: y *= 0.89 / pk               # headroom for AAC, never clip
    with wave.open(path, 'wb') as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes((y * 32767).astype('<i2').tobytes())


# ------------------------------------------------------------------ figures per frame
def draw_fig(var, img, f, t):
    col = f['col']
    if var == 'arch':
        p, _ = arch_pose(t, f['ph'], f['par'], f['ch']); draw_arch(img, f['cx'], f['gy'], p, col, 0)
    elif var == 'drop':
        p = drop_pose(t, f['per'], f['ph'], f['ch']); draw_drop(img, f['cx'], f['gy'], p, col)
    elif var == 'half':
        p, u = half_u(t, f['ph'])
        if f['ch']:
            st = DATA['dn'][0]; p = pose_lerp(p, st, 0.2 * (1 - u))
        draw_half(img, f['cx'], f['gy'], p, col)
    else:
        lift = knee_state(t, f['ph'], f['per'])
        p = knee_pose(lift, f['ch'])
        draw_knee(img, f['cx'], f['gy'], p, col, lift)


# ------------------------------------------------------------------ render
def render(num, out, seed=1, L=None):
    """Seamless loop: every figure (cheater included) completes a whole number of exercise cycles in L, and the audio is a
    whole number of bars with wrapped tails, so the last frame/sample flows straight into the first. No intro/outro."""
    var = ORDER[num % 4]
    V = VAR[var]
    rng = np.random.RandomState(seed * 1000 + num)
    unit = LOOP_UNIT[var]                                   # frames of one full cycle shared by all figures
    L = max(1, int(round((L or V['L']) * FPS / unit))) * unit / FPS
    part = (num - 1) % 5 + 1
    day = 10 + (num - 1) // 5
    bg = static_layer(var, day, part)
    cheat = (int(rng.randint(10)), int(rng.randint(8)))
    cols = [[PALETTE[rng.randint(5)] for c in range(8)] for r in range(10)]
    figs = []
    for r in range(10):
        for c in range(8):
            cx = rx(COL_X0 + COL_DX * c); gy = ry(V['g0'] + ROW_DY * r)
            ch = (r, c) == cheat
            f = dict(cx=cx, gy=gy, ch=ch, col=cols[r][c][::-1] if False else cols[r][c])
            if var == 'arch':
                f.update(ph=rng.rand() * 25 / 30.0, par=int(rng.randint(2)))
            elif var == 'drop':
                n = int(rng.choice([6, 7, 8])); f.update(per=L / n, ph=rng.rand() * L / n)
            elif var == 'half':
                f.update(ph=rng.rand() * 2.0)
            else:
                f.update(ph=rng.rand() * 1.6, per=1.6)
            figs.append(f)
    apath = out + '_a.wav'
    make_audio(L, seed + num, apath)
    nf = int(round(L * FPS))                                # frame nf would equal frame 0, so it is not rendered

    def frames():
        for i in range(nf):
            t = i / FPS
            img = bg.copy()
            for f in figs:
                draw_fig(var, img, f, t)
            yield np.clip(img, 0, 255).astype(np.uint8)
    # img is RGB-ordered background; convert to BGR for ffmpeg at the end
    def frames_bgr():
        for fr in frames():
            yield np.ascontiguousarray(fr[..., ::-1])
    pr = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                           '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-profile:v', 'high', '-pix_fmt', 'yuv420p', out + '_v.mp4'], stdin=subprocess.PIPE)
    for fr in frames_bgr():
        pr.stdin.write(fr.tobytes())
    pr.stdin.close(); pr.wait()
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', out + '_v.mp4', '-i', apath, '-map', '0:v', '-map', '1:a', '-c:v', 'copy',
                    '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-t', str(L), '-movflags', '+faststart', out], check=True)
    os.remove(out + '_v.mp4'); os.remove(apath)
    return f'{COLS[cheat[1]]}{cheat[0] + 1}'


if __name__ == '__main__':
    import sys, time
    num = int(sys.argv[1]); o = sys.argv[2]; t0 = time.time()
    print(render(num, o, int(sys.argv[3]) if len(sys.argv) > 3 else 5), round(time.time() - t0, 1), 's')
