"""Usage: python3 make_daily_24.py YYYYMMDD outdir [count]
24 videos by default; the daily task passes 9. Until 25 Dec exactly 5 of them (slots 3, 8, 13, 18, 23) are Christmas themed; every other slot cycles
through the exact-copy reference formats (inko, sound, cups no mercy, cheater, chords, rings), so consecutive posts differ.
Every video loops seamlessly with no reveal. Writes daily_<date>.json."""
import sys, os, json, datetime, importlib
sys.path.insert(0,os.path.dirname(__file__))
import styles
XMAS_SLOTS={3,8,13,18,23}
# type, module, hook(variant index) ; variants chosen by the per-type counter k (inko: k%3, cheater: k%4)
INKO=['Which cloud never rains?','Which umbrella never closes?','Which hand never waves?']
CHEAT={'arch':'1 person never arches all the way up','drop':'1 person never drops to the floor','half':'1 person does half pulls','knee':'1 person lifts knee low'}
FORMATS=[('inko','ref_inko',lambda k:INKO[k%3]),
         ('ref_cheater','ref_cheater',lambda k:CHEAT[['arch','drop','half','knee'][k%4]]),
         ('ref_sound','ref_sound',lambda k:'Whose bat are you hearing?'),
         ('cups_nomercy','ref_cups_nomercy',lambda k:'Where did the gold ball go'),
         ('chords','ref_chords',lambda k:'Where does every path end up'),
         ('rings','ref_rings',lambda k:'Wait for the third bounce')]
def main(date,outdir,count=24):
    os.makedirs(outdir,exist_ok=True)
    day=datetime.datetime.strptime(date,"%Y%m%d").toordinal(); xmas=dict(styles.STYLES)['xmas']; meta=[]; cnt={}; j=day%len(FORMATS)
    for n in range(1,int(count)+1):
        seed=int(date)%100000+n*7
        if date<='20261225' and n in XMAS_SLOTS:
            name='xmas'; f=f"d{date}_{n:02d}_xmas.mp4"; ans=xmas(n,os.path.join(outdir,f),seed)
            hook=['Which ornament never swings','Which tree never blinks','Which snowflake spins backwards'][n%3]
        else:
            name,mod,hk=FORMATS[j%len(FORMATS)]; j+=1; k=cnt[name]=cnt.get(name,day%12)+1
            f=f"d{date}_{n:02d}_{name}.mp4"; ans=importlib.import_module(mod).render(k,os.path.join(outdir,f),seed); hook=hk(k)
        meta.append(dict(file=f,type=name,hook=hook,answer=ans))
    json.dump(meta,open(os.path.join(outdir,f"daily_{date}.json"),"w"),indent=1)
if __name__=="__main__": main(*sys.argv[1:4])
