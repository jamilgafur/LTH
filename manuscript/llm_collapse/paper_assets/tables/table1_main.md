# Layer collapse compression: quality vs. savings (mean ± std over seeds).

| model | arm | ppl before | ppl after | delta ppl | params saved | fwd ms saved | hellaswag acc after | seeds n |
|---|---|---|---|---|---|---|---|---|
| opt-350m | control (none) | 30.76 | 32.29 | 1.53 | 0.0% | 20.9% | 0.490 | 1 |
| opt-350m | drop (variance) | 30.76 | 48.66 | 17.91 | 22.8% | 23.9% | 0.470 | 1 |
| opt-350m | mean (random) | 30.76 | 35.98 | 5.22 | 3.8% | 0.4% | 0.460 | 1 |
| opt-350m | mean (relevance) | 30.76 | 34.58 | 3.83 | 3.8% | -0.2% | 0.480 | 1 |
| opt-350m | mean (tiling) | 30.76 | 756.34 | 725.59 | 45.6% | 45.1% | 0.260 | 1 |
| opt-350m | mean (variance) | 30.76 | 46.86 | 16.11 | 15.2% | 15.1% | 0.440 | 1 |
| opt-350m | replacement:CheapLayer (variance) | 30.76 | 64.20 | 33.44 | 22.2% | 22.5% | 0.440 | 1 |
| pythia-410m | control (none) | 21.48 | 29.07 | 7.59 | 0.0% | 4.6% | 0.540 | 1 |
| pythia-410m | drop (variance) | 21.48 | 43.23 | 21.75 | 15.5% | 16.8% | 0.480 | 1 |
| pythia-410m | mean (random) | 21.48 | 33.26 | 11.78 | 3.1% | 5.1% | 0.460 | 1 |
| pythia-410m | mean (relevance) | 21.48 | 31.64 | 10.16 | 3.1% | 2.8% | 0.500 | 1 |
| pythia-410m | mean (tiling) | 21.48 | 496.32 | 474.84 | 37.3% | 46.2% | 0.290 | 1 |
| pythia-410m | mean (variance) | 21.48 | 41.52 | 20.04 | 9.3% | 10.1% | 0.480 | 1 |
| pythia-410m | replacement:CheapLayer (variance) | 21.48 | 61.84 | 40.36 | 15.0% | 17.4% | 0.440 | 1 |
| tinyllama-1.1b | control (none) | 10.80 ± 0.00 | 10.60 ± 0.20 | -0.20 ± 0.20 | 50.0% ± 57.7% | -2.8% ± 5.9% | 0.645 ± 0.006 | 4 |
| tinyllama-1.1b | drop (variance) | 10.80 | 20.06 | 9.26 | 20.0% | 20.4% | 0.480 | 1 |
| tinyllama-1.1b | mean (random) | 10.80 | 18.25 | 7.45 | 4.0% | 2.6% | 0.560 | 1 |
| tinyllama-1.1b | mean (relevance) | 10.80 | 14.71 | 3.91 | 4.0% | 17.6% | 0.510 | 1 |
| tinyllama-1.1b | mean (tiling) | 10.80 | 426.50 | 415.70 | 44.0% | 45.5% | 0.280 | 1 |
| tinyllama-1.1b | mean (variance) | 10.80 ± 0.00 | 28.93 ± 0.07 | 18.12 ± 0.07 | 12.0% | 14.6% ± 0.5% | 0.470 | 2 |
