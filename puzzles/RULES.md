# Puzzle video rules (read this first, every session)

Owner rules. Later rules override earlier ones. Last updated 2026-12-20 (supersedes all earlier versions).

## Never
- NEVER post puzzle, Bible story or any generated video to Fat Fuel (Metricool brand 8986219). Ever. This is the one rule that must always hold; scripts assert it.
- Never use voice lines. Audio is the clock-tick sound plus the warm synth only.
- Never use Windsor. All scheduling goes through the Metricool connector.
- Never post any older format (anything not made by `tools/make_daily_24.py`).
- Never put the answer in a title, description or caption.
- Never delete posts. Metricool has no delete tool; cancelling means `updateScheduledPost` with draft true.

## The one template (every video, every account)
Reference style: cream background, bold black two-line title, dark-green pill "FOLLOW FOR A NEW PUZZLE EVERY DAY", black icons, green "Comment its letter + number".
- Grid 9 columns (A-I) by 9 rows (1-9). Exactly 10 seconds, 1080x1920. A perfect loop.
- Audio: quiet clock ticks (every 0.5 s) plus a warm, buzzy detuned-saw synth, bass-led; NO arpeggio, no repeating 8th/16th/32nd-note patterns (owner, 2026-12-19): only the sustained chord progression. EVERY video gets a DIFFERENT chord progression and key (owner, 2026-12-20): `progression(seed)` in `tools/make_ref_style.py` picks one of 8 progression shapes in one of 12 keys; the 24 videos of a day are all distinct. Everything is periodic so the loop has no click. Code: `tools/make_ref_style.py` (`pad`, `ticks`).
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
