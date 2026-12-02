# Layer collapse compression: quality vs. savings (mean ± std over seeds).

| model | arm | ppl before | ppl after | delta ppl | params saved | fwd ms saved | heldout ppl after | hellaswag acc after | seeds n |
|---|---|---|---|---|---|---|---|---|---|
| opt-350m | mean (variance) | 46.36 | 1.95 | -44.41 | 87.5% | 89.2% | - | - | 1 |
| opt-350m | replacement:CheapLayer (variance) | 46.37 | 2.87 | -43.50 | 91.0% | 95.5% | - | - | 1 |
| pythia-410m | mean (variance) | 23.55 | 1.47 | -22.08 | 52.8% | 69.6% | - | - | 1 |
| pythia-410m | replacement:CheapLayer (variance) | 23.57 | 1.49 | -22.08 | 58.5% | 75.3% | - | - | 1 |
| tinyllama-1.1b | mean (variance) | 18.56 | 1.68 | -16.88 | 72.1% | 70.1% | - | - | 1 |
| tinyllama-1.1b | replacement:CheapLayer (variance) | 18.56 | 3.12 | -15.45 | 75.7% | 74.4% | - | - | 1 |
