"""Usage: python3 make_daily_24.py YYYYMMDD outdir  -> 24 loopuzzle-format videos + daily_<date>.json"""
import sys, os, json
sys.path.insert(0,os.path.dirname(__file__))
import make_loop
def main(date,outdir):
    os.makedirs(outdir,exist_ok=True); meta=[]
    for n in range(1,25):
        name=f"d{date}_{n:02d}_arrow.mp4"
        ans=make_loop.render(n,os.path.join(outdir,name),seed=int(date)%100000+n*7)
        meta.append(dict(file=name,type="arrow",hook="One arrow is spinning the wrong way",answer=ans))
    json.dump(meta,open(os.path.join(outdir,f"daily_{date}.json"),"w"),indent=1)
if __name__=="__main__": main(*sys.argv[1:3])
