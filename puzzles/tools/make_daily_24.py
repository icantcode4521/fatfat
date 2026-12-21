"""Usage: python3 make_daily_24.py YYYYMMDD outdir
24 videos a day. Until 25 Dec exactly 5 of them (slots 3, 8, 13, 18, 23) are Christmas themed; the other 19 use the day's
rotating non-Christmas style (styles.STYLES by date). Writes daily_<date>.json."""
import sys, os, json, datetime
sys.path.insert(0,os.path.dirname(__file__))
import styles
XMAS_SLOTS={3,8,13,18,23}
def main(date,outdir):
    os.makedirs(outdir,exist_ok=True)
    day=datetime.datetime.strptime(date,"%Y%m%d").toordinal(); rot=[s for s in styles.STYLES if s[0]!='xmas']
    base_name,base_fn=rot[day%len(rot)]; xmas=dict(styles.STYLES)['xmas']; meta=[]
    for n in range(1,25):
        is_x=date<='20261225' and n in XMAS_SLOTS
        name,fn=('xmas',xmas) if is_x else (base_name,base_fn)
        f=f"d{date}_{n:02d}_{name}.mp4"
        ans=fn(n,os.path.join(outdir,f),int(date)%100000+n*7)
        hook=['Which ornament never swings','Which tree never blinks','Which snowflake spins backwards'][n%3] if is_x else (styles.CHEATER_HOOKS[n%3].capitalize() if name=='cheater' else styles.HOOK[name])
        meta.append(dict(file=f,type=name,hook=hook,answer=ans))
    json.dump(meta,open(os.path.join(outdir,f"daily_{date}.json"),"w"),indent=1)
if __name__=="__main__": main(*sys.argv[1:3])
