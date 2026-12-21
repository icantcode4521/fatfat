"""Build Metricool createScheduledPost jobs for the daily 24 videos on every non-Fat-Fuel feed.
Usage: python3 make_jobs.py YYYYMMDD today|hourly|spread HH:MM outprefix   (today: video v at start+25*v min; hourly: every hour; spread: every 2 hours)
Feeds are offset about 6.67 minutes (60 divided by 9 feeds) so a post is always going out somewhere. Fat Fuel (8986219) is blocked."""
import sys, json, datetime as dt
FAT_FUEL = "8986219"
TRIAL_REEL_BLOG = "8902979"  # Instagram puzzlepumper (about 3000 followers): owner wants every post as a Trial Reel
TAGS5 = {"orbit2":"#orbit #brainteaser #puzzle #findtheodd #focustest","cheater":"#fitness #brainteaser #puzzle #spotthecheater #focustest","xmas":"#christmas #christmaspuzzle #brainteaser #puzzle #focustest","loop":"#arrows #brainteaser #puzzle #findtheodd #focustest","fan":"#fans #brainteaser #puzzle #findtheodd #focustest",
 "orbit":"#orbit #brainteaser #puzzle #findtheodd #focustest","sound":"#soundpuzzle #brainteaser #puzzle #hearingtest #focustest",
 "rainbow":"#arrows #brainteaser #puzzle #findtheodd #focustest","cups":"#shellgame #brainteaser #puzzle #followtheball #focustest"}
LEAD = {"1 person never arches all the way up":"Every figure is arching up into the same pose, but one of them never makes it all the way.","1 person never drops to the floor":"Every figure is dropping into a push-up, but one of them never gets down to the floor.","1 person lifts knee low":"Every figure is raising a knee in time, but one of them only lifts it halfway.","orbit2":"A hundred orbits are circling at once, and exactly one of them is going the opposite way.","cheater":"Every stick figure is doing a rep, but one of them never drops to the floor.","Which ornament never swings":"Every ornament on this tree is swaying, except one that hangs perfectly still.","Which tree never blinks":"Every little Christmas tree here is blinking its lights, except one whose lights stay on the whole time.","Which snowflake spins backwards":"A whole field of snowflakes is turning one way, and a single one is turning the other.","loop":"One arrow in this grid is turning the opposite way to all the others.","fan":"Every fan here slows down and stops except one that keeps on spinning.",
 "orbit":"Dozens of little orbits are circling at once, and only one of them moves the other way.","sound":"Twelve batters swing, but only one of them makes the crack you can hear.",
 "rainbow":"Hundreds of colourful arrows are rotating, and only one is turning clockwise.","cups":"Watch the gold ball, watch the cups shuffle, and remember where it ends up."}
TAGS5.update({"inko":"#brainteaser #puzzle #findtheodd #spotthedifference #focustest",
 "ref_sound":"#soundpuzzle #brainteaser #puzzle #hearingtest #focustest",
 "cups_nomercy":"#shellgame #brainteaser #puzzle #followtheball #focustest",
 "ref_cheater":"#fitness #brainteaser #puzzle #spotthecheater #focustest",
 "chords":"#satisfying #oddlysatisfying #mathart #physics #focustest",
 "rings":"#satisfying #oddlysatisfying #physics #slinky #focustest"})
LEAD.update({"which cloud never rains?":"Every cloud in this grid lets the rain out at some point, except one that stays dry the whole time.",
 "which umbrella never closes?":"Every umbrella here folds shut and opens again, except one that never closes.",
 "which hand never waves?":"Every hand in the grid gives a little wave, except one that stays still.",
 "1 person does half pulls":"Every figure is doing full pull-ups, but one of them only ever goes halfway.",
 "ref_sound":"Twelve batters swing, but only one of them makes the hit you can hear.",
 "cups_nomercy":"The gold ball goes under a cup, the cups shuffle, and there is no mercy on the speed.",
 "chords":"A single ball leaves the top of the ellipse, splits every time it bounces, and every path ends up in the same spot.",
 "rings":"A stack of rings drops onto the plate, and the third bounce is where it all comes apart."})
BODY_T = {"ref_sound":"Turn the sound on, listen for the hit and match it to a batter, then comment the batter's number below.",
 "cups_nomercy":"Count the cups left to right, top to bottom, 1 to 12, and comment the number of the cup with the gold ball.",
 "chords":"Watch it to the end and see if you can tell where every path is heading before the last one lands.",
 "rings":"Keep your eyes on the plate and wait for the third bounce before you scroll."}
BODY = ["Watch the whole loop before you decide, because your first guess is usually wrong. When you think you have it, comment its column letter and row number below.",
 "Take your time and let your eyes settle, since the odd one only shows itself after a few seconds. Drop your answer in the comments as a letter and a number.",
 "Most people need a couple of replays to be sure. Play it again if you have to, then tell us your answer in the comments."]
def caption(t, v, tagged=True, hook=None):
    leads={k.lower(): v for k, v in LEAD.items()}; hook=(hook or "").lower()
    return f"{leads[hook if hook in leads else t]} {BODY_T.get(t, BODY[v % 3])} New visual puzzle every day, so follow along if you like these." + (f"\n\n{TAGS5[t]}" if tagged else "")
FEEDS = [("8071801","youtube"),("8071801","tiktok"),("8071801","instagram"),("8897943","youtube"),("8897943","tiktok"),
         ("8897943","instagram"),("8902979","tiktok"),("8902979","instagram"),("8981408","instagram")]
RAW = "https://raw.githubusercontent.com/icantcode4521/fatfat/main/puzzles/daily/"
def main(date, mode, start, prefix):
    meta = json.load(open(f"/home/claude/fatfat/puzzles/daily/daily_{date}.json"))
    day = dt.datetime.strptime(date, "%Y%m%d"); h, m = map(int, start.split(":"))
    jobs = []
    for v, x in enumerate(meta):
        if mode == "today": base = day + dt.timedelta(hours=h, minutes=m + 25*v); step = 2.5
        elif mode == "top": base = day + dt.timedelta(hours=h+v, minutes=m); step = 0
        elif mode == "spread": base = day + dt.timedelta(hours=h+2*v, minutes=m); step = 60/9
        else: base = day + dt.timedelta(hours=h+v, minutes=m); step = 60/9
        hook = x["hook"].title().replace("?", "") ; kw = x["type"].replace("_", " ")+" puzzle"
        for j, (blog, net) in enumerate(FEEDS):
            assert blog != FAT_FUEL
            when = (base + dt.timedelta(minutes=round(j*step))).strftime("%Y-%m-%dT%H:%M:%S")
            info = {"autoPublish": True, "draft": False, "providers": [{"network": net}], "media": [RAW + x["file"]],
                    "publicationDate": {"dateTime": when, "timezone": "America/New_York"}, "shortener": False}
            if net == "youtube":
                info["text"] = caption(x["type"], v, hook=x["hook"]).replace(" #focustest"," #Shorts")
                info["youtubeData"] = {"title": f"{hook}? {kw.title()} #{v+1:02d} #Shorts"[:100], "type": "short", "privacy": "public",
                    "tags": ["brain teaser","visual puzzle","odd one out","find the odd one out","puzzle for adults","focus test","observation test","can you find it","brain games",kw],
                    "category": "ENTERTAINMENT", "madeForKids": False, "isAiGeneratedContent": False}
            elif net == "tiktok":
                info["text"] = caption(x["type"], v, hook=x["hook"]); info["tiktokData"] = {"privacyOption": "PUBLIC_TO_EVERYONE", "title": hook + "?", "isAigc": False}
            else:
                info["text"] = caption(x["type"], v, hook=x["hook"]); info["instagramData"] = {"type": "TRIAL_REEL" if blog == TRIAL_REEL_BLOG else "REEL", "showReelOnFeed": True}
            jobs.append({"blogId": blog, "info": json.dumps(info)})
    k = (len(jobs) + 5) // 6
    for i in range(6): json.dump(jobs[i*k:(i+1)*k], open(f"{prefix}{i+1}.json", "w"))
    print(len(jobs), "jobs; first", json.loads(jobs[0]["info"])["publicationDate"]["dateTime"], "last", max(json.loads(j["info"])["publicationDate"]["dateTime"] for j in jobs))
if __name__ == "__main__": main(*sys.argv[1:5])
