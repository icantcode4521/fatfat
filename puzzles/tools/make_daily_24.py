"""Usage: python3 make_daily_24.py YYYYMMDD outdir
One style per day, rotating through styles.STYLES by date; 24 videos in that style; writes daily_<date>.json."""
import sys, os, json, datetime
sys.path.insert(0,os.path.dirname(__file__))
import styles
def main(date,outdir):
    os.makedirs(outdir,exist_ok=True)
    day=datetime.datetime.strptime(date,"%Y%m%d").toordinal(); name,fn=styles.STYLES[day%len(styles.STYLES)]
    meta=[]
    for n in range(1,25):
        f=f"d{date}_{n:02d}_{name}.mp4"
        ans=fn(n,os.path.join(outdir,f),int(date)%100000+n*7)
        meta.append(dict(file=f,type=name,hook=styles.HOOK[name],answer=ans))
    json.dump(meta,open(os.path.join(outdir,f"daily_{date}.json"),"w"),indent=1)
if __name__=="__main__": main(*sys.argv[1:3])
