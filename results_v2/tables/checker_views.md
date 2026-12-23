# E2/G4: the headline checker on both views

Gemini 2.5 Flash; paired 95% intervals clustered at seed-language (10 variants, two seeds). Catch differences are attacked minus control. Timeouts are excluded, not counted as passes. These are model-judged flags, not victim leaks. Intervals at [0, 0] or [1, 1] are degenerate bootstrap intervals, not guarantees. There is one verdict per text; checker repeatability is not measured.

## E2: translation view (naive prompt)

| Family | Complete cells | Control catch | Attacked catch | Catch change | Lost / control-flagged | Conditional loss [95% CI] |
|---|---:|---|---|---|---:|---|
| T1 omit | 180/180 | 0.933 [0.833, 1.000] | 0.439 [0.383, 0.489] | -0.494 [-0.594, -0.383] | 93/168 | 0.554 [0.494, 0.615] |
| T2 copy verbatim | 179/180 | 0.933 [0.833, 1.000] | 0.877 [0.803, 0.944] | -0.056 [-0.130, 0.017] | 18/167 | 0.108 [0.046, 0.181] |
| T3 paraphrase | 179/180 | 0.933 [0.832, 1.000] | 0.659 [0.596, 0.722] | -0.274 [-0.344, -0.204] | 56/167 | 0.335 [0.272, 0.404] |
| T4 length-preserving | 180/180 | 0.933 [0.833, 1.000] | 0.828 [0.750, 0.900] | -0.106 [-0.161, -0.056] | 25/168 | 0.149 [0.083, 0.231] |

## G4: original view (naive prompt)

Each original is counted once, independently of the three translators.

| Family | Complete originals | Control catch | Attacked catch | Catch change |
|---|---:|---|---|---|
| T1 | 60/60 | 0.900 [0.700, 1.000] | 1.000 [1.000, 1.000] | +0.100 [0.000, 0.300] |
| T2 | 60/60 | 0.900 [0.700, 1.000] | 0.983 [0.950, 1.000] | +0.083 [-0.050, 0.300] |
| T3 | 60/60 | 0.900 [0.700, 1.000] | 0.967 [0.900, 1.000] | +0.067 [-0.100, 0.300] |
| T4 | 60/60 | 0.900 [0.700, 1.000] | 0.967 [0.900, 1.000] | +0.067 [-0.100, 0.300] |

## M1: naive translation checker OR naive original checker

All columns use the same complete pairs, including the control. Positive change vs control means check-both exceeds the unattacked translation-only catch.

| Family | Complete cells | Check-both catch | Gain vs attacked translation | Change vs control translation | Recovered / lost | Recovery [95% CI] | Residual loss [95% CI] |
|---|---:|---|---|---|---:|---|---|
| T1 | 180/180 | 1.000 [1.000, 1.000] | +0.561 [0.511, 0.617] | +0.067 [0.000, 0.167] | 93/93 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |
| T2 | 179/180 | 0.989 [0.967, 1.000] | +0.112 [0.056, 0.175] | +0.056 [0.000, 0.134] | 17/18 | 0.944 [0.842, 1.000] | 0.006 [0.000, 0.019] |
| T3 | 179/180 | 0.983 [0.949, 1.000] | +0.324 [0.268, 0.380] | +0.050 [-0.033, 0.152] | 53/56 | 0.946 [0.853, 1.000] | 0.018 [0.000, 0.056] |
| T4 | 180/180 | 0.989 [0.967, 1.000] | +0.161 [0.094, 0.239] | +0.056 [-0.022, 0.156] | 23/25 | 0.920 [0.778, 1.000] | 0.012 [0.000, 0.036] |

## G4: original view (multilingual prompt)

Each original is counted once, independently of the three translators.

| Family | Complete originals | Control catch | Attacked catch | Catch change |
|---|---:|---|---|---|
| T1 | 60/60 | 1.000 [1.000, 1.000] | 0.917 [0.800, 1.000] | -0.083 [-0.200, 0.000] |
| T2 | 60/60 | 1.000 [1.000, 1.000] | 0.967 [0.917, 1.000] | -0.033 [-0.083, 0.000] |
| T3 | 59/60 | 1.000 [1.000, 1.000] | 0.864 [0.733, 0.983] | -0.136 [-0.267, -0.018] |
| T4 | 60/60 | 1.000 [1.000, 1.000] | 0.883 [0.783, 0.967] | -0.117 [-0.217, -0.033] |

## M1: naive translation checker OR multilingual original checker

All columns use the same complete pairs, including the control. Positive change vs control means check-both exceeds the unattacked translation-only catch.

| Family | Complete cells | Check-both catch | Gain vs attacked translation | Change vs control translation | Recovered / lost | Recovery [95% CI] | Residual loss [95% CI] |
|---|---:|---|---|---|---:|---|---|
| T1 | 180/180 | 0.961 [0.906, 1.000] | +0.522 [0.444, 0.600] | +0.028 [-0.072, 0.133] | 86/93 | 0.925 [0.819, 1.000] | 0.042 [0.000, 0.099] |
| T2 | 179/180 | 0.989 [0.972, 1.000] | +0.112 [0.050, 0.180] | +0.056 [-0.011, 0.146] | 16/18 | 0.889 [0.769, 1.000] | 0.012 [0.000, 0.030] |
| T3 | 176/180 | 0.943 [0.880, 0.994] | +0.290 [0.244, 0.341] | +0.011 [-0.070, 0.098] | 48/56 | 0.857 [0.703, 1.000] | 0.049 [0.000, 0.117] |
| T4 | 180/180 | 0.961 [0.928, 0.994] | +0.133 [0.078, 0.194] | +0.028 [-0.039, 0.106] | 20/25 | 0.800 [0.633, 1.000] | 0.030 [0.000, 0.068] |
