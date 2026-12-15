# 3D-style Bible story Shorts (brand 2 YouTube channel)
Style reference: vertical animated Shorts with a cartoon 3D look, big yellow word-pop captions (2-4 words), map-pin / icon cards, deep narrator voice (Speko voice `atlas`, language en-US), sound effects under the voice, camera push-in.
- jonah_preview_render.py: working engine from the approved 10 s preview (software-shaded spheres via ell(), character(), boat(), per-scene backgrounds bg1/bg2/bg3, captions, pill cards). Usage: `python3 jonah_preview_render.py <voice_seconds>` renders prev_v.mp4 (no audio). Copy it and write new scenes/words per story; keep the same character look so the channel is recognisable (change tunic colour and props per story).
- Mix: narration (atempo ~0.85, adelay 450 ms) + generated SFX (noise bed, thunder, whoosh, rumble) with ffmpeg amix, limiter 0.95.
- bible/story_log.csv records every story made.
