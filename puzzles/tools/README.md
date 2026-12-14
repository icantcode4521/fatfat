Puzzle video tools (used by the daily scheduled task).

- make_short.py: 7x7 backwards-clock Short, 1080x1920. Variants dict at the top holds hook text and the odd clock position. Run `python3 make_short.py A` (renders tmp_A.mp4 for 3s loop). Edit colors (BG, CELL, INK, AMB), hook text, DUR (3 to 7 seconds), and odd position per video.
- build_marathon.py: 12x6 grid marathon, 8 puzzle types, 27 puzzles x 45s, 1280x720. `python3 build_marathon.py full 38` renders clips/, then concat with list.txt and mux sfx.wav from marociated marathon_audio.py. Keep CRF 38 and -tune animation so a 20 minute file stays under 100 MB.
- test_log.csv (parent folder) records every video's variables. Append a row for each video made.
