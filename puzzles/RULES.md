# Puzzle video rules (read this first, every session)

Owner rules. Later rules override earlier ones. Last updated 2026-12-20 (grid 6x7, pill text, eerie audio, volume) (supersedes all earlier versions).

## Never
- NEVER post puzzle, Bible story or any generated video to Fat Fuel (Metricool brand 8986219). Ever. This is the one rule that must always hold; scripts assert it.
- Never use voice lines. Audio is the clock-tick sound plus the warm synth only.
- Never use Windsor. All scheduling goes through the Metricool connector.
- Never post any older format (anything not made by `tools/make_daily_24.py`).
- Never put the answer in a title, description or caption.
- Never delete posts. Metricool has no delete tool; cancelling means `updateScheduledPost` with draft true.

## The one template (every video, every account)
Exact copy of the reference (inko.xr style, owner 2026-12-20): cream background, bold black two-line title, dark-green pill "Follow for a new puzzle every day" (sentence case), black icons, green "Comment its letter + number" at the bottom.
- Layout is measured from the owner's reference recording and fixed in `build()` in `tools/make_ref_style.py`: title 100 px two lines, pill 612x65, column letters, rows 128 px apart, columns 112 px apart, grid left of centre, bottom line at y 1566. Do not change it. Only the puzzle type does not matter; the format does.
- Grid 6 columns (A-F) by 7 rows (1-7). Exactly 10 seconds, 1080x1920. A perfect loop.
- Audio (owner, 2026-12-20): eerie, suspenseful, NOT chords. `suspense_bed(seed)` in `tools/make_ref_style.py` layers 3 of 6 instruments (low drone, dissonant string cluster, glass bells, gliding whistle, wind, sub rumble) on a dark root; every video of a day differs. Plus quiet clock ticks every 0.5 s. No repeating note patterns, no arpeggio, no voice. Volume is 25% of the old level (mean about -37 dB, no clipping). Everything is periodic so the loop has no click.
- Never vary colours, fonts or layout. Only the puzzle type and the hook wording change.

## Volume and schedule
- 24 videos a day. The SAME 24 videos go to EVERY account except Fat Fuel (content is shared across accounts by owner decision, 2026-12-19).
- Feeds: brand 8071801 YouTube, TikTok, Instagram; brand 8897943 YouTube, TikTok, Instagram; brand 8902979 TikTok, Instagram; brand 8981408 Instagram. 9 feeds x 24 = 216 posts a day.
- One video per hour on each feed (video n at hour n), feeds offset by 6 minutes each so a post is always going out somewhere. America/New_York.
- Instagram = REEL, caption "Comment the answer down below". TikTok and YouTube get the hook as the title. YouTube = Short.

## Daily scheduled task
Runs every night, renders tomorrow's 24 videos (`tools/make_daily_24.py YYYYMMDD puzzles/daily`), pushes them, builds jobs (`tools/make_jobs.py YYYYMMDD hourly 00:00 /tmp/plan/d_`), schedules all 216 posts through Metricool (subagents, one chunk each), verifies the counts, then CLEARS every .mp4 from the repo (Metricool keeps its own copy of the media) so no old video can ever be posted again.

## Metricool checks
- Call `getScheduledPosts` before scheduling; never schedule over existing posts. Do not retry a failing call more than once. Stop on a plan or post-limit error.

## Keep context small
Run renders and scheduling as scripts or subagents. Report one line per result.
