# Layer collapse compression: quality vs. savings (mean ± std over seeds).

| model | arm | ppl before | ppl after | delta ppl | params saved | fwd ms saved | hellaswag acc after | seeds n |
|---|---|---|---|---|---|---|---|---|
| opt-350m | control (none) | 30.76 | 255.25 | 224.50 | 0.0% | -0.4% | 0.380 | 1 |
| opt-350m | mean (random) | 30.76 | 265.80 | 235.04 | 3.8% | -1.0% | 0.400 | 1 |
| opt-350m | mean (relevance) | 30.76 | 244.33 | 213.58 | 3.8% | -6.0% | 0.370 | 1 |
| opt-350m | mean (tiling) | 30.76 | 756.34 | 725.59 | 45.6% | 45.1% | 0.260 | 1 |
| pythia-410m | control (none) | 21.48 | 377.68 | 356.21 | 0.0% | 9.0% | 0.310 | 1 |
| pythia-410m | drop (variance) | 21.48 | 377.68 | 356.21 | 0.0% | -5.2% | 0.310 | 1 |
| pythia-410m | mean (random) | 21.48 | 319.52 | 298.04 | 3.1% | 6.4% | 0.330 | 1 |
| pythia-410m | mean (relevance) | 21.48 | 367.18 | 345.70 | 3.1% | 2.2% | 0.320 | 1 |
| pythia-410m | mean (tiling) | 21.48 | 1725.40 | 1703.92 | 37.3% | 47.6% | 0.290 | 1 |
| pythia-410m | mean (variance) | 21.48 | 392.60 | 371.11 | 0.0% | -0.7% | 0.340 | 1 |
| pythia-410m | replacement:CheapLayer (variance) | 21.48 | 377.68 | 356.21 | 0.0% | -0.2% | 0.310 | 1 |
| tinyllama-1.1b | control (none) | 10.80 | 10.43 ± 0.01 | -0.38 ± 0.01 | 100.0% | -0.8% ± 0.4% | 0.635 ± 0.007 | 2 |
| tinyllama-1.1b | mean (random) | 10.80 | 85.38 | 74.58 | 4.0% | 2.0% | 0.400 | 1 |
| tinyllama-1.1b | mean (relevance) | 10.80 | 2667.84 | 2657.03 | 4.0% | 3.5% | 0.310 | 1 |
| tinyllama-1.1b | mean (tiling) | 10.80 | 1870.42 | 1859.62 | 44.0% | 45.6% | 0.330 | 1 |
