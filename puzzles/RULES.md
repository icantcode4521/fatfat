# Puzzle video rules (read this first, every session)

Owner rules. Later rules override earlier ones. Last updated 2026-12-18.

## Never
- Never post puzzle, Bible story or any generated video to Fat Fuel (Metricool brand 8986219). Ever.
- Never use voice lines. Audio is a clock-tick sound only.
- Never use Windsor. All scheduling goes through the Metricool connector.
- Never post the old multi-colour or old tan formats (`s1214_*`, `s1215_*`, `s1216_*`, `clock_*.mp4`, `t1218_*`, `h1218_*`, `v1218_*`).
- Never reuse the same puzzle or content across accounts. Each feed gets its own set.
- Never put the answer in a title, description or caption.
- Never delete anything. No Metricool delete tool exists; if told to clear a queue, reschedule posts to now.

## The one template (identical on every video, every account)
Look like the owner's reference video (cream background, bold black title, dark-green pill, black icons):
- Cream background, near-black bold title in two lines.
- Dark-green pill: "FOLLOW FOR A NEW PUZZLE EVERY DAY".
- Column letters on top, row numbers on the left, black icons directly on the page.
- Green text at the bottom: "Comment its letter + number".
- 6 to 9 seconds, 1080x1920, clock-tick sound only.
- Do NOT vary colours, fonts or layout per account or per video. Only the puzzle theme/content changes (arrows, clocks, bulbs, hands, umbrellas, etc.), plus grid size (4x4 to 7x7) and answer position.
- Renderer: `puzzles/tools/make_ref_style.py` (`render_one(cfg)`). Do not use `pal2`.
- Do not copy another creator's puzzle, branding or handle.

## Daily volume (set 2026-12-18)
| Feed | Per day |
|---|---|
| Brand 8071801 YouTube (UCFZn8CDHc3-D071DOnVL9Bg, 22 subs) | 24, one per hour |
| Brand 8071801 TikTok thatdatalover | 24, one per hour, highest quality (flagged for unoriginality) |
| Brand 8071801 Instagram everdaypuzzle | 6 |
| Brand 8897943 YouTube (UCJ-APhATyS1DA6UEmgERL4A) | 6 |
| Brand 8897943 TikTok todaysbiblestory | 6 |
| Brand 8897943 Instagram puzzlepumper | 6 |
| Brand 8902979 TikTok yougetsmartereveryday | 6 |
| Brand 8902979 Instagram funpuzzlegame | 6 |
| Brand 8981408 Instagram (probable duplicate of everdaypuzzle) | skip unless owner confirms |

All timezones America/New_York. Stagger minutes per feed. Instagram = TRIAL_REEL, caption only "Comment the answer down below".

## Metricool checks
- Call `getScheduledPosts` first. Never schedule over existing posts. Never repeat a title.
- `updateScheduledPost` fails (409) on published posts and (400) on past dates. Do not retry the same failing call more than once.
- If Metricool reports a post limit or plan problem, stop.

## YouTube metadata
High search-intent title and description, 10-15 tags, #Shorts plus 2-3 hashtags.

## After each video
Check one frame and the audio level. Commit and push to `icantcode4521/fatfat` (main) under `puzzles/`. Append a row to `puzzles/test_log.csv`.

## Keep context small
Run renders and scheduling as scripts or subagents. Do not print large tool output (queue dumps, base64). Report one line per result.

## Weekly
Long compilation is weekly only (next due 2026-12-20).

## Pending owner confirmations
- Brand 8981408 Instagram: skip or post?
- Owner has not yet approved the new template samples in `puzzles/samples/`.
