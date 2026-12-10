# atlas-signals

Four small projects on the signals a behind-the-ear wearable could read, and on how an assistant should *use* them: stress from heart-rate variability, sleep staging, vocal arousal, and the decision layer plus MCP interface of a voice assistant in the ear.

I built these to understand the problem end to end (signal → features → model → evaluation → product behaviour) before touching hardware.

> **Read this first.** The sandbox these were built in had no access to the public datasets, so **every number below comes from simulated signals**. The simulators encode textbook effects (stress raises heart rate and lowers HRV; deep sleep is calm and regular; aroused speech has higher and more variable pitch) with large between-person variation. The results therefore validate the *pipelines and evaluation protocol*, not physiology, and real-data scores will be lower. A loader for the real WESAD dataset is included (`01_stress_hrv/wesad_loader.py`); it follows the documented file format and passed a smoke test on a synthetic file with that layout, but has not been run on the real files yet.

| # | Project | Task | Evaluation | Result (simulated data) |
|---|---------|------|------------|--------------------------|
| 1 | [`01_stress_hrv`](01_stress_hrv) | rest vs. stress from PPG-derived HRV | leave-one-subject-out, 24 subjects | F1 0.77 raw → **0.92** with personal baseline (logreg) |
| 2 | [`02_sleep_staging`](02_sleep_staging) | wake / light / deep / REM per 30 s epoch | leave-one-night-out, 14 nights | Cohen's κ **0.70**; REM is the weak class (F1 0.56) |
| 3 | [`03_voice_arousal`](03_voice_arousal) | calm vs. aroused speech from timbre and prosody | leave-one-speaker-out, 16 speakers | F1 0.74 raw → **0.81** speaker-normalised |
| 4 | [`04_ear_assistant`](04_ear_assistant) | when to speak, what to say, how an LLM reads the data | 7 unit tests, end-to-end demo | see timeline below |

## What I think the results say (and don't)

- **Personalisation is the whole game.** With logistic regression, comparing features with the person's own baseline instead of a population average adds about 15 F1 points in project 1 and 8 in project 3. The baseline comes from separate calibration recordings that are never scored; reusing the scored calm clips for it would have inflated project 3 to 0.90. A wearable needs a calibration period, and that has product consequences (first-week experience, drift over months).
- **Sleep staging from wrist-style signals is hard.** The simulator is kind to it; published wearable results are well below κ 0.70.
- **Restraint matters more than text generation.** Project 4 keeps the decision logic in plain, tested Python: no speech during a conversation, quiet hours, a cooldown, ignore short spikes. An LLM is only allowed to rephrase an already-made decision, and falls back to the template if it misbehaves.
- **Not shown:** anything about real people, electrode-based EEG (the signal Atlas works on), motion-artefact robustness on real wrists, or clinical validity. This is wellness-grade work, not diagnosis.

## Run

```bash
pip install -r requirements.txt
./run_all.sh          # about two minutes on a laptop
```

Next steps I would take, in order: run project 1 on real WESAD; swap project 2's simulator for a public wearable-sleep dataset with expert labels; record real speech (with consent) for project 3; connect the MCP server to a live stream.

![timeline](04_ear_assistant/day_timeline.png)
