"""Build Metricool createScheduledPost jobs for the daily 24 videos on every non-Fat-Fuel feed.
Usage: python3 make_jobs.py YYYYMMDD today|hourly HH:MM outprefix   (today: spread video v at start+25*v min; hourly: video v at hour v)
Feeds are offset about 6.67 minutes (60 divided by 9 feeds) so a post is always going out somewhere. Fat Fuel (8986219) is blocked."""
import sys, json, datetime as dt
FAT_FUEL = "8986219"
TAGS = {"all": ["#braintest","#visualpuzzle","#findtheodd","#oddoneout","#brainteaser","#puzzle","#focuschallenge","#attentiontest"],
        "arrow": ["#arrows","#spotthedifference"], "fan": ["#fans","#spinning"], "orbit": ["#orbit","#illusion"], "sound": ["#soundpuzzle","#hearingtest"],
        "rainbow": ["#arrows","#colorful"], "cups": ["#shellgame","#followtheball"]}
def tags(t, n): return " ".join((TAGS.get(t, []) + TAGS["all"])[:n])
FEEDS = [("8071801","youtube"),("8071801","tiktok"),("8071801","instagram"),("8897943","youtube"),("8897943","tiktok"),
         ("8897943","instagram"),("8902979","tiktok"),("8902979","instagram"),("8981408","instagram")]
RAW = "https://raw.githubusercontent.com/icantcode4521/fatfat/main/puzzles/daily/"
def main(date, mode, start, prefix):
    meta = json.load(open(f"/home/claude/fatfat/puzzles/daily/daily_{date}.json"))
    day = dt.datetime.strptime(date, "%Y%m%d"); h, m = map(int, start.split(":"))
    jobs = []
    for v, x in enumerate(meta):
        if mode == "today": base = day + dt.timedelta(hours=h, minutes=m + 25*v); step = 2.5
        else: base = day + dt.timedelta(hours=h+v, minutes=m); step = 60/9
        hook = x["hook"].title().replace("?", "") ; kw = x["type"].replace("_", " ")+" puzzle"
        for j, (blog, net) in enumerate(FEEDS):
            assert blog != FAT_FUEL
            when = (base + dt.timedelta(minutes=round(j*step))).strftime("%Y-%m-%dT%H:%M:%S")
            info = {"autoPublish": True, "draft": False, "providers": [{"network": net}], "media": [RAW + x["file"]],
                    "publicationDate": {"dateTime": when, "timezone": "America/New_York"}, "shortener": False}
            if net == "youtube":
                info["text"] = f"{hook}? Watch the whole loop, find the odd one out, then comment its column letter and row number. New visual puzzles and brain teasers every day, so follow along.\n\nRelated searches: {kw}, find the odd one out, brain teasers for adults, focus test, observation test\n\n{tags(x['type'],9)} #Shorts"
                info["youtubeData"] = {"title": f"{hook}? {kw.title()} #{v+1:02d} #Shorts"[:100], "type": "short", "privacy": "public",
                    "tags": ["brain teaser","visual puzzle","odd one out","find the odd one out","puzzle for adults","focus test","observation test","can you find it","brain games",kw],
                    "category": "ENTERTAINMENT", "madeForKids": False, "isAiGeneratedContent": False}
            elif net == "tiktok":
                info["text"] = hook + "? " + tags(x["type"],6) + " #fyp"; info["tiktokData"] = {"privacyOption": "PUBLIC_TO_EVERYONE", "title": hook + "?", "isAigc": False}
            else:
                info["text"] = "Comment the answer down below\n\n" + tags(x["type"],8); info["instagramData"] = {"type": "REEL", "showReelOnFeed": True}
            jobs.append({"blogId": blog, "info": json.dumps(info)})
    k = (len(jobs) + 5) // 6
    for i in range(6): json.dump(jobs[i*k:(i+1)*k], open(f"{prefix}{i+1}.json", "w"))
    print(len(jobs), "jobs; first", json.loads(jobs[0]["info"])["publicationDate"]["dateTime"], "last", max(json.loads(j["info"])["publicationDate"]["dateTime"] for j in jobs))
if __name__ == "__main__": main(*sys.argv[1:5])
