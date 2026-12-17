# 3D-style Bible story Shorts (brand 2 YouTube channel)
Style reference: vertical animated Shorts with a cartoon 3D look, big yellow word-pop captions (2-4 words), map-pin / icon cards, deep narrator voice (Speko voice `atlas`, language en-US), sound effects under the voice, camera push-in.
- jonah_preview_render.py: working engine from the approved 10 s preview (software-shaded spheres via ell(), character(), boat(), per-scene backgrounds bg1/bg2/bg3, captions, pill cards). Usage: `python3 jonah_preview_render.py <voice_seconds>` renders prev_v.mp4 (no audio). Copy it and write new scenes/words per story; keep the same character look so the channel is recognisable (change tunic colour and props per story).
- Mix: narration (atempo ~0.85, adelay 450 ms) + generated SFX (noise bed, thunder, whoosh, rumble) with ffmpeg amix, limiter 0.95.
- bible/story_log.csv records every story made.
- story_<name>.py (david, noah, daniel): self-contained engines built from story_jonah helpers. Usage `python3 story_x.py <voice_start_s> <voice_dur_s> out.mp4` (add `stills t1,t2` instead of out.mp4 to preview frames). Run renders with setsid nohup so they survive tool timeouts (about 8 min with two at once).
- mix_story.sh video voice.wav atempo out.mp4 "whoosh times" "rumble times": voice 1.6, brown bed 0.22, whooshes 0.5, +1.8 dB, alimiter 0.88, -0.3 dB.
