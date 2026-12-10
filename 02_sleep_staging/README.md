# 02 · Sleep staging from cardiac and motion features

Simulated nights (Markov hypnogram, deep sleep early / REM late, stage-dependent HR, HRV, respiratory modulation and movement, with sensor dropouts and a per-night "effect size" so some people are simply harder). Features per 30 s epoch: HRV over a ±2-epoch pool, motion, rolling context, time of night. Model: gradient boosting, **leave-one-night-out**.

Result: κ 0.70 ± 0.09 across nights; per-stage F1: wake 0.90, light 0.79, deep 0.86, REM 0.56.
The confusion matrix shows REM being confused with light sleep, which is also where real wearables struggle.

Caveat: the time-of-night feature leans on the simulator's regular cycle structure and would help less on real, messier nights. Real-data target: a public wrist-PPG + accelerometer sleep dataset with expert labels.
