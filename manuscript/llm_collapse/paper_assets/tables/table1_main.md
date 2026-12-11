# Layer collapse compression: quality vs. savings (mean ± std over seeds).

| model | arm | ppl before | ppl after | delta ppl | params saved | fwd ms saved | hellaswag acc after | seeds n |
|---|---|---|---|---|---|---|---|---|
| opt-350m | control (none) | 30.76 | 32.29 | 1.53 | 0.0% | -3.9% | 0.358 | 1 |
| opt-350m | drop (variance) | 30.76 | 48.59 | 17.84 | 22.8% | 23.6% | 0.317 | 1 |
| opt-350m | mean (random) | 30.76 | 35.77 | 5.02 | 3.8% | 2.1% | 0.347 | 1 |
| opt-350m | mean (relevance) | 30.76 | 34.58 | 3.83 | 3.8% | 2.9% | 0.361 | 1 |
| opt-350m | mean (variance) | 30.76 | 46.17 ± 1.92 | 15.42 ± 1.92 | 15.2% | 16.0% ± 1.4% | 0.319 ± 0.003 | 2 |
| opt-350m | replacement:CheapLayer (variance) | 30.76 | 63.69 | 32.93 | 22.2% | 23.8% | 0.306 | 1 |
| pythia-410m | control (none) | 21.48 | 29.07 | 7.59 | 0.0% | -2.8% | 0.386 | 1 |
| pythia-410m | drop (variance) | 21.48 | 43.23 | 21.75 | 15.5% | 18.7% | 0.336 | 1 |
| pythia-410m | mean (random) | 21.48 | 32.61 | 11.13 | 3.1% | 0.1% | 0.370 | 1 |
| pythia-410m | mean (relevance) | 21.48 | 31.64 | 10.16 | 3.1% | 5.4% | 0.366 | 1 |
| pythia-410m | mean (tiling) | 21.48 | 496.32 | 474.84 | 37.3% | 45.9% | 0.259 | 1 |
| pythia-410m | mean (variance) | 21.48 | 41.01 ± 1.73 | 19.53 ± 1.73 | 9.3% | 11.6% ± 0.1% | 0.337 ± 0.003 | 2 |
| pythia-410m | replacement:CheapLayer (variance) | 21.48 | 61.11 | 39.63 | 15.0% | 15.8% | 0.310 | 1 |
| qwen2.5-3b | drop (variance) | 10.67 | 14.81 ± 4.05 | 4.14 ± 4.05 | 15.0% ± 10.6% | 16.3% ± 9.3% | 0.610 ± 0.103 | 2 |
| qwen2.5-3b | mean (variance) | 10.67 | 15.69 ± 1.89 | 5.02 ± 1.89 | 16.2% ± 1.8% | 11.2% ± 8.0% | 0.522 ± 0.044 | 2 |
| qwen2.5-3b | surrogate0.25 (variance) | 10.67 | 15.17 ± 0.14 | 4.51 ± 0.14 | 19.9% | 15.5% ± 1.8% | 0.525 ± 0.002 | 3 |
| qwen2.5-3b | surrogate0.5 (variance) | 10.67 | 15.38 | 4.71 | 18.3% | 16.2% | 0.523 | 1 |
| qwen2.5-7b | drop (variance) | 8.74 | 12.62 | 3.88 | 18.4% | 21.0% | 0.631 | 1 |
| qwen2.5-7b | mean (variance) | 8.74 | 11.88 | 3.14 | 12.2% | 13.0% | 0.628 | 1 |
| qwen2.5-7b | surrogate0.25 (variance) | 8.74 | 11.15 | 2.41 | 16.3% | 15.4% | 0.655 | 1 |
| tinyllama-1.1b | control (none) | 10.80 | 10.77 ± 0.00 | -0.03 ± 0.00 | 0.0% | 2.2% ± 1.1% | 0.604 ± 0.000 | 2 |
| tinyllama-1.1b | drop (variance) | 10.80 | 24.84 ± 9.25 | 14.03 ± 9.25 | 16.6% ± 4.3% | 18.3% ± 7.2% | 0.414 ± 0.024 | 7 |
| tinyllama-1.1b | mean (random) | 10.80 | 18.25 | 7.45 | 4.0% | 13.9% | 0.516 | 1 |
| tinyllama-1.1b | mean (relevance) | 10.80 | 14.71 | 3.91 | 4.0% | 6.5% | 0.542 | 1 |
| tinyllama-1.1b | mean (tiling) | 10.80 | 426.50 | 415.70 | 44.0% | 42.7% | 0.259 | 1 |
| tinyllama-1.1b | mean (variance) | 10.80 | 32.36 ± 16.45 | 21.56 ± 16.45 | 16.9% ± 6.6% | 18.5% ± 6.3% | 0.379 ± 0.056 | 9 |
| tinyllama-1.1b | surrogate0.25 (variance) | 10.80 | 17.32 ± 2.99 | 6.52 ± 2.99 | 14.5% ± 3.0% | 18.0% ± 6.1% | 0.450 ± 0.029 | 4 |
| tinyllama-1.1b | surrogate0.5 (variance) | 10.80 | 17.28 ± 2.99 | 6.47 ± 2.99 | 13.8% ± 2.8% | 13.8% ± 1.8% | 0.450 ± 0.029 | 4 |
