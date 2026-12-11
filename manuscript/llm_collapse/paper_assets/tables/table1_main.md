# Layer collapse compression: quality vs. savings (mean ± std over seeds).

| model | arm | ppl before | ppl after | delta ppl | params saved | fwd ms saved | hellaswag acc after | seeds n |
|---|---|---|---|---|---|---|---|---|
| opt-350m | control (none) | 30.76 | 32.29 | 1.53 | 0.0% | 20.9% | 0.490 | 1 |
| opt-350m | drop (variance) | 30.76 | 48.66 | 17.91 | 22.8% | 23.9% | 0.470 | 1 |
| opt-350m | mean (random) | 30.76 | 35.98 | 5.22 | 3.8% | 0.4% | 0.460 | 1 |
| opt-350m | mean (relevance) | 30.76 | 34.58 | 3.83 | 3.8% | -0.2% | 0.480 | 1 |
| opt-350m | mean (variance) | 30.76 ± 0.00 | 45.82 ± 1.47 | 15.07 ± 1.47 | 15.2% | 14.8% ± 0.5% | 0.455 ± 0.021 | 2 |
| opt-350m | replacement:CheapLayer (variance) | 30.76 | 64.20 | 33.44 | 22.2% | 22.5% | 0.440 | 1 |
| pythia-410m | control (none) | 21.48 | 29.07 | 7.59 | 0.0% | 4.6% | 0.540 | 1 |
| pythia-410m | drop (variance) | 21.48 | 43.23 | 21.75 | 15.5% | 16.8% | 0.480 | 1 |
| pythia-410m | mean (random) | 21.48 | 33.26 | 11.78 | 3.1% | 5.1% | 0.460 | 1 |
| pythia-410m | mean (relevance) | 21.48 | 31.64 | 10.16 | 3.1% | 2.8% | 0.500 | 1 |
| pythia-410m | mean (tiling) | 21.48 | 496.32 | 474.84 | 37.3% | 46.2% | 0.290 | 1 |
| pythia-410m | mean (variance) | 21.48 ± 0.00 | 40.83 ± 0.98 | 19.35 ± 0.98 | 9.3% | 11.0% ± 1.4% | 0.485 ± 0.007 | 2 |
| pythia-410m | replacement:CheapLayer (variance) | 21.48 | 61.84 | 40.36 | 15.0% | 17.4% | 0.440 | 1 |
| qwen2.5-3b | drop (variance) | 10.67 | 14.81 ± 4.05 | 4.14 ± 4.05 | 15.0% ± 10.6% | 16.1% ± 11.2% | 0.590 ± 0.028 | 2 |
| qwen2.5-3b | mean (variance) | 10.67 | 15.53 ± 1.21 | 4.86 ± 1.21 | 16.2% ± 1.8% | 17.2% ± 2.1% | 0.575 ± 0.007 | 2 |
| qwen2.5-3b | surrogate0.25 (variance) | 10.67 | 15.17 ± 0.14 | 4.51 ± 0.14 | 19.9% | 20.6% ± 6.9% | 0.570 ± 0.026 | 3 |
| qwen2.5-3b | surrogate0.5 (variance) | 10.67 | 15.38 | 4.71 | 18.3% | 15.2% | 0.530 | 1 |
| qwen2.5-7b | drop (variance) | 8.74 | 12.62 | 3.88 | 18.4% | 19.7% | 0.590 | 1 |
| qwen2.5-7b | mean (variance) | 8.74 | 11.88 | 3.14 | 12.2% | 12.9% | 0.610 | 1 |
| qwen2.5-7b | surrogate0.25 (variance) | 8.74 | 11.15 | 2.41 | 16.3% | 15.8% | 0.590 | 1 |
| tinyllama-1.1b | control (none) | 10.80 ± 0.00 | 10.77 ± 0.00 | -0.03 ± 0.00 | 0.0% | -5.5% ± 8.5% | 0.650 | 2 |
| tinyllama-1.1b | drop (variance) | 10.80 ± 0.00 | 24.83 ± 9.25 | 14.03 ± 9.25 | 16.6% ± 4.3% | 17.2% ± 4.4% | 0.476 ± 0.015 | 7 |
| tinyllama-1.1b | mean (random) | 10.80 | 18.25 | 7.45 | 4.0% | 2.6% | 0.560 | 1 |
| tinyllama-1.1b | mean (relevance) | 10.80 | 14.71 | 3.91 | 4.0% | 17.6% | 0.510 | 1 |
| tinyllama-1.1b | mean (tiling) | 10.80 | 426.50 | 415.70 | 44.0% | 45.5% | 0.280 | 1 |
| tinyllama-1.1b | mean (variance) | 10.80 ± 0.00 | 42.01 ± 51.15 | 31.21 ± 51.15 | 16.9% ± 6.6% | 18.0% ± 6.9% | 0.461 ± 0.046 | 9 |
| tinyllama-1.1b | surrogate0.25 (variance) | 10.80 | 17.32 ± 2.99 | 6.52 ± 2.99 | 14.5% ± 3.0% | 4.1% ± 4.8% | 0.522 ± 0.013 | 4 |
| tinyllama-1.1b | surrogate0.5 (variance) | 10.80 | 17.28 ± 2.99 | 6.47 ± 2.99 | 13.8% ± 2.8% | 6.4% ± 6.9% | 0.525 ± 0.021 | 4 |
