# Demo video

`demo_app_recording.mp4` is a silent screen recording of the Gradio app (`python app.py`) with on-screen English captions, so it can be followed without a voice-over.

| # | Input | What the video shows |
|---|---|---|
| 1 | An opinion ("I think this film is one of the best…") | The check-worthiness gate stops it and gives the reason (opinion cue). No search is run. |
| 2 | A question | Stopped by the gate, because a question is not a claim. |
| 3 | A real claim that the news supports | Verdict SUPPORTED, the cited evidence table (relevance, entity coverage, stance) and the agent trace. |
| 4 | A claim that the news contradicts | Verdict REFUTED with the contradicting passages quoted. |
| 5 | A noisy social-media post ("يا جماعة بيقولوا ان … 😱😱 انشر") | The extractor strips the noise (visible in the trace), so the post gets the same REFUTED verdict as the clean claim. |
| 6 | An invented claim ("NASA announces the discovery of a whole city under the Moon's surface") | The agent rewrites its query twice (pseudo-relevance feedback, then rare entities with dense search). No passage mentions the claim's key terms, so it answers NOT ENOUGH INFO instead of guessing. |

To record it again: start `python app.py`, then run `python scripts/record_demo.py` (needs Playwright with Chromium) and convert `demo_video/raw/*.webm` to MP4 with ffmpeg.

During the discussion you can also add a new claim live with notebook Section 8.1 (`my_claim = ...`).
