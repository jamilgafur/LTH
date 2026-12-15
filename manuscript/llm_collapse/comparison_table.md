# Compression and resource savings

Perplexity is measured on the **held-out** evaluation corpus after recovery training (each run's `eval_source` names it); runs that evaluated on the recovery corpus are excluded. Multi-seed cells are mean±std. `Δ HS acc` is the HellaSwag zero-shot accuracy change; `Δ zs mean` averages the 5 common-sense tasks (hellaswag, arc_easy, arc_challenge, piqa, winogrande) at full task sizes (mmlu excluded for comparability); `Δ MMLU` is filled where mmlu was measured. `fwd ms saved` is measured on the same hardware per model. Caveats: identical reruns reproduce Δ ppl to <1% except near the collapse cliff (single-seed rows there can wander under fp16 nondeterminism), and timing cells vary up to 2x across nodes.

| model | arm | seeds | ppl before | ppl after | Δ ppl | Δ HS acc | Δ zs mean | Δ MMLU | params saved | size saved | fwd ms saved |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mistral-nemo-12b | drop (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.2-w3) | 2 | 8.41 | 13.13±0.00 | 4.72±0.00 | -10.2%±0.0% | -8.8%±0.0% | -14.3%±0.0% | 13.4% | 13.4% | 14.0%±0.4% |
| mistral-nemo-12b | mean (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.3-w3) | 2 | 8.41 | 1205.42±1589.77 | 1197.01±1589.77 | -46.9%±12.3% | -33.8%±8.6% | -41.5%±0.2% | 17.8% | 17.8% | 17.3%±0.4% |
| mistral-nemo-12b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.2-w3) | 2 | 8.41 | 11.72±0.28 | 3.31±0.28 | -9.6%±0.6% | -9.3%±0.7% | -17.6%±0.1% | 11.2% | 11.2% | 8.1%±0.7% |
| opt-350m | control (none, ft500) | 1 | 30.76 | 32.29 | 1.53 | -0.9% | -1.5% | - | 0.0% | 0.0% | -3.9% |
| opt-350m | drop (variance, ft500) | 1 | 30.76 | 48.59 | 17.84 | -5.0% | -3.6% | - | 22.8% | 22.8% | 23.6% |
| opt-350m | mean (random, ft500) | 1 | 30.76 | 35.77 | 5.02 | -2.0% | -1.5% | - | 3.8% | 3.8% | 2.1% |
| opt-350m | mean (relevance, ft500) | 1 | 30.76 | 34.58 | 3.83 | -0.6% | -1.5% | - | 3.8% | 3.8% | 2.9% |
| opt-350m | mean (variance, ft500) | 1 | 30.76 | 47.53 | 16.77 | -4.9% | -3.3% | - | 15.2% | 15.2% | 17.1% |
| opt-350m | mean (variance, ft500, fit300, tail0.15) | 1 | 30.76 | 44.82 | 14.06 | -4.5% | -2.8% | - | 15.2% | 15.2% | 15.0% |
| opt-350m | replacement:replacements.CheapLayer (variance, ft500) | 1 | 30.76 | 63.69 | 32.93 | -6.1% | -4.8% | - | 22.2% | 22.2% | 23.8% |
| pythia-12b | drop (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.2-w3) | 2 | 12.40 | 18.21±0.05 | 5.81±0.05 | -10.1%±0.0% | -6.7%±0.1% | +1.5%±0.1% | 15.9% | 15.9% | 16.5%±0.4% |
| pythia-12b | mean (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.3-w3) | 2 | 12.40 | 19.32±1.07 | 6.92±1.07 | -13.4%±0.1% | -8.4%±0.1% | +0.8%±0.0% | 15.9% | 15.9% | 16.5%±0.3% |
| pythia-12b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.2-w3) | 2 | 12.40 | 15.39±0.05 | 2.99±0.05 | -7.5%±0.0% | -4.9%±0.2% | +1.5%±0.0% | 13.3% | 13.3% | 13.3%±1.5% |
| pythia-410m | control (none, ft500) | 1 | 21.48 | 29.07 | 7.59 | -1.9% | -1.0% | - | 0.0% | 0.0% | -2.8% |
| pythia-410m | drop (variance, ft500) | 1 | 21.48 | 43.23 | 21.75 | -7.0% | -4.1% | - | 15.5% | 15.5% | 18.7% |
| pythia-410m | mean (random, ft500) | 1 | 21.48 | 32.61 | 11.13 | -3.5% | -2.4% | - | 3.1% | 3.1% | 0.1% |
| pythia-410m | mean (relevance, ft500) | 1 | 21.48 | 31.64 | 10.16 | -4.0% | -2.8% | - | 3.1% | 3.1% | 5.4% |
| pythia-410m | mean (tiling, ft500) | 1 | 21.48 | 496.32 | 474.84 | -14.7% | -10.7% | - | 37.3% | 37.3% | 45.9% |
| pythia-410m | mean (variance, ft500) | 1 | 21.48 | 42.23 | 20.76 | -7.0% | -4.5% | - | 9.3% | 9.3% | 11.5% |
| pythia-410m | mean (variance, ft500, fit300, tail0.15) | 1 | 21.48 | 39.79 | 18.31 | -6.7% | -3.9% | - | 9.3% | 9.3% | 11.7% |
| pythia-410m | replacement:replacements.CheapLayer (variance, ft500) | 1 | 21.48 | 61.11 | 39.63 | -9.5% | -5.8% | - | 15.0% | 15.0% | 15.8% |
| qwen2.5-14b | drop (variance, ft500, fit300, tail0.15, norm/bias) | 1 | 6.50 | 13.26 | 6.75 | -16.9% | -15.9% | -50.2% | 22.4% | 22.4% | -264.6% |
| qwen2.5-14b | mean (variance, ft500, fit300, tail0.15, norm/bias) | 1 | 6.50 | 10.20 | 3.70 | -14.4% | -12.6% | -49.2% | 14.9% | 14.9% | -23.9% |
| qwen2.5-14b | mean (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.3-w3) | 2 | 6.50 | 10.24±0.05 | 3.74±0.05 | -14.3%±0.1% | -12.6%±0.0% | -48.1%±1.5% | 14.9% | 14.9% | 15.4%±0.3% |
| qwen2.5-14b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias) | 1 | 6.50 | 11.09 | 4.59 | -17.4% | -14.8% | -51.5% | 18.5% | 18.5% | 0.4% |
| qwen2.5-14b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.2-w3) | 2 | 6.50 | 9.75±0.01 | 3.24±0.01 | -11.4%±0.4% | -10.1%±0.2% | -41.5%±0.5% | 13.9% | 13.9% | 9.7%±1.2% |
| qwen2.5-3b | control (none, ft500, norm/bias) | 2 | 10.67±0.00 | 10.64±0.00 | -0.03±0.00 | +0.0%±0.0% | +0.0%±0.0% | -0.0%±0.0% | 0.0% | 0.0% | -24.8%±34.9% |
| qwen2.5-3b | drop (shortgpt, ft500, norm/bias, bi0.2) | 1 | 10.67 | 14.79 | 4.13 | -13.2% | -11.1% | -31.9% | 17.5% | 17.5% | 12.9% |
| qwen2.5-3b | drop (shortgpt, ft500, norm/bias, bi0.23) | 2 | 10.67±0.00 | 15.88±0.00 | 5.21±0.00 | -15.2%±0.0% | -11.8%±0.1% | -34.9%±0.0% | 20.0% | 20.0% | 26.1%±7.0% |
| qwen2.5-3b | drop (variance, ft500, norm/bias) | 5 | 10.67±0.00 | 17.66±0.01 | 6.99±0.01 | -19.8%±0.0% | -13.8%±0.1% | -40.4%±0.0% | 22.5% | 22.5% | 33.6%±19.5% |
| qwen2.5-3b | drop (variance, ft500, norm/bias, g1.0-0.0-b0.15-w3) | 1 | 10.67 | 11.95 | 1.28 | -5.2% | -4.0% | - | 7.5% | 7.5% | 9.7% |
| qwen2.5-3b | mean (variance, ft500, fit300, tail0.15, norm/bias) | 1 | 10.67 | 14.35 | 3.69 | -18.2% | -12.2% | - | 15.0% | 15.0% | 16.8% |
| qwen2.5-3b | mean (variance, ft500, fit300, tail0.15, tol0.4, norm/bias, g1.0-0.0-b0.35-w3) | 5 | 10.67±0.00 | 17.93±2.39 | 7.26±2.39 | -24.3%±0.9% | -15.8%±0.7% | -41.7%±0.5% | 17.5% | 17.5% | 16.0%±6.2% |
| qwen2.5-3b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias) | 5 | 10.67±0.00 | 15.28±0.20 | 4.61±0.20 | -21.2%±0.2% | -13.4%±0.3% | -41.1%±0.3% | 19.9% | 19.9% | 15.4%±2.4% |
| qwen2.5-3b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.1-w3) | 2 | 10.67±0.00 | 11.55±0.03 | 0.88±0.02 | -5.9%±0.0% | -4.0%±0.1% | -9.1%±0.1% | 6.6% | 6.6% | 4.3%±2.5% |
| qwen2.5-3b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.15-w3) | 2 | 10.67±0.00 | 11.55±0.03 | 0.88±0.02 | -5.9%±0.0% | -4.0%±0.0% | -9.1%±0.0% | 6.6% | 6.6% | 6.5%±1.1% |
| qwen2.5-3b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.2-w3) | 2 | 10.67 | 12.70±0.03 | 2.03±0.03 | -11.7%±0.2% | -7.9%±0.2% | -29.9%±0.5% | 13.3% | 13.3% | 6.5%±1.8% |
| qwen2.5-3b | surrogate0.25-mag (variance, ft500, fit1000, tail0.15, norm/bias) | 2 | 10.67±0.00 | 14.79±0.05 | 4.12±0.05 | -20.3%±0.1% | -13.0%±0.3% | -39.7%±1.1% | 19.9% | 19.9% | 17.5%±1.5% |
| qwen2.5-3b | surrogate0.25-mag (variance, ft500, fit300, tail0.15, norm/bias) | 2 | 10.67 | 15.09±0.15 | 4.42±0.15 | -20.7%±0.2% | -13.7%±0.2% | -40.2%±0.0% | 19.9% | 19.9% | 16.6%±2.4% |
| qwen2.5-3b | surrogate0.5 (variance, ft500, fit300, tail0.15, norm/bias) | 1 | 10.67 | 15.38 | 4.71 | -21.2% | -14.0% | - | 18.3% | 18.3% | 16.2% |
| qwen2.5-7b | control (none, ft500, norm/bias) | 2 | 8.74 | 8.72±0.00 | -0.02±0.00 | -0.0%±0.0% | -0.0%±0.0% | +0.0%±0.0% | 0.0% | 0.0% | 0.2%±2.4% |
| qwen2.5-7b | drop (shortgpt, ft500, norm/bias, bi0.15) | 1 | 8.74 | 10.90 | 2.16 | -9.1% | -6.9% | -26.8% | 12.2% | 12.2% | 13.8% |
| qwen2.5-7b | drop (shortgpt, ft500, norm/bias, bi0.2) | 1 | 8.74 | 11.60 | 2.87 | -12.8% | -10.2% | -34.4% | 15.3% | 15.3% | 17.0% |
| qwen2.5-7b | drop (variance, ft500, fit300, tail0.15, norm/bias) | 3 | 8.74 | 12.61±0.01 | 3.87±0.01 | -15.9%±0.0% | -12.8%±0.0% | -42.1%±0.0% | 18.4% | 18.4% | 20.8%±1.3% |
| qwen2.5-7b | mean (variance, ft500, fit300, tail0.15, norm/bias) | 3 | 8.74 | 11.67±0.21 | 2.93±0.21 | -15.5%±0.6% | -13.0%±0.2% | -47.3%±0.8% | 12.2% | 12.2% | 13.6%±0.4% |
| qwen2.5-7b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias) | 3 | 8.74 | 11.13±0.03 | 2.39±0.03 | -14.0%±0.5% | -11.2%±0.3% | -45.3%±1.0% | 16.3% | 16.3% | 16.5%±0.1% |
| qwen2.5-7b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.1-w3) | 2 | 8.74 | 9.73±0.02 | 0.99±0.02 | -5.2%±0.0% | -3.9%±0.1% | -18.0%±0.2% | 8.1% | 8.1% | -15.2%±0.8% |
| qwen2.5-7b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.15-w3) | 2 | 8.74 | 9.73±0.02 | 0.99±0.02 | -5.3%±0.0% | -3.9%±0.1% | -18.0%±0.2% | 8.1% | 8.1% | -4.2%±14.5% |
| qwen2.5-7b | surrogate0.25-mag (variance, ft500, fit300, tail0.15, norm/bias) | 2 | 8.74 | 11.08±0.03 | 2.34±0.03 | -13.8%±0.5% | -11.1%±0.1% | -46.1%±1.5% | 16.3% | 16.3% | 41.6%±14.4% |
| tinyllama-1.1b | control (none, ft500, norm/bias) | 2 | 10.80 | 10.77±0.00 | -0.03±0.00 | -0.0%±0.0% | +0.1%±0.0% | - | 0.0% | 0.0% | 2.2%±1.1% |
| tinyllama-1.1b | drop (shortgpt, ft500, norm/bias, bi0.1) | 1 | 10.80 | 17.21 | 6.41 | -6.0% | -4.0% | -1.9% | 8.0% | 8.0% | 7.4% |
| tinyllama-1.1b | drop (shortgpt, ft500, norm/bias, bi0.15) | 1 | 10.80 | 28.51 | 17.71 | -10.9% | -7.4% | -1.7% | 12.0% | 12.0% | 13.0% |
| tinyllama-1.1b | drop (shortgpt, ft500, norm/bias, bi0.2) | 1 | 10.80 | 32.78 | 21.98 | -14.9% | -9.5% | -0.3% | 16.0% | 16.0% | 16.6% |
| tinyllama-1.1b | drop (shortgpt, ft500, norm/bias, bi0.25) | 1 | 10.80 | 38.44 | 27.64 | -19.2% | -12.1% | -0.1% | 20.0% | 20.0% | 17.2% |
| tinyllama-1.1b | drop (variance, ft500) | 1 | 10.80 | 20.08 | 9.28 | -18.0% | -10.1% | - | 20.0% | 20.0% | 12.4% |
| tinyllama-1.1b | drop (variance, ft500, norm/bias) | 3 | 10.80 | 34.63±0.06 | 23.83±0.06 | -21.6%±0.0% | -12.6%±0.0% | - | 20.0% | 20.0% | 24.6%±6.9% |
| tinyllama-1.1b | drop (variance, ft500, norm/bias, g1.0-0.0-b0.15-w3) | 5 | 10.80±0.00 | 16.62±0.02 | 5.82±0.02 | -16.9%±0.0% | -9.2%±0.1% | -1.5%±0.1% | 12.0% | 12.0% | 10.1%±10.6% |
| tinyllama-1.1b | mean (random, ft500) | 1 | 10.80 | 18.25 | 7.45 | -8.8% | -5.9% | - | 4.0% | 4.0% | 13.9% |
| tinyllama-1.1b | mean (relevance, ft500) | 1 | 10.80 | 14.71 | 3.91 | -6.2% | -4.0% | - | 4.0% | 4.0% | 6.5% |
| tinyllama-1.1b | mean (tiling, ft500) | 1 | 10.80 | 426.50 | 415.70 | -34.6% | -20.8% | - | 44.0% | 44.0% | 42.7% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15, norm/bias) | 5 | 10.80±0.00 | 20.22±1.62 | 9.42±1.62 | -17.5%±0.9% | -10.8%±0.6% | -1.7%±0.3% | 12.0% | 12.0% | 10.2%±6.9% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15, tol0.5, norm/bias, g1.0-0.0-b0.35-w3) | 1 | 10.80 | 18.71 | 7.91 | -19.9% | -10.5% | - | 16.0% | 16.0% | 18.3% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15, tol0.6, norm/bias, g1.0-0.0-b0.45-w3) | 1 | 10.80 | 41.45 | 30.65 | -29.0% | -16.9% | - | 24.0% | 24.0% | 26.2% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15, tol0.7, norm/bias, g1.0-0.0-b0.45-w3) | 1 | 10.80 | 41.45 | 30.65 | -29.0% | -16.9% | - | 24.0% | 24.0% | 17.7% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15, tol0.75, norm/bias, g1.0-0.0-b0.5-w3) | 1 | 10.80 | 69.37 | 58.57 | -31.3% | -19.1% | - | 28.0% | 28.0% | 28.9% |
| tinyllama-1.1b | mean (variance, ft500, norm/bias) | 2 | 10.80 | 28.93±0.07 | 18.13±0.07 | -20.1%±0.1% | -12.1%±0.0% | - | 12.0% | 12.0% | 18.5%±4.4% |
| tinyllama-1.1b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias) | 3 | 10.80 | 18.81±0.12 | 8.01±0.12 | -16.8%±0.1% | -9.8%±0.2% | - | 16.0% | 16.0% | 15.0%±0.9% |
| tinyllama-1.1b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.15-w3) | 5 | 10.80±0.00 | 12.88±0.04 | 2.08±0.04 | -10.9%±0.3% | -6.3%±0.3% | -0.8%±0.4% | 10.0% | 10.0% | 7.2%±2.2% |
| tinyllama-1.1b | surrogate0.25-mag (variance, ft500, fit300, tail0.15, norm/bias) | 2 | 10.80 | 18.65±0.18 | 7.85±0.18 | -16.7%±0.0% | -9.6%±0.0% | - | 16.0% | 16.0% | 14.3%±0.9% |
| tinyllama-1.1b | surrogate0.5 (variance, ft500, fit300, tail0.15, norm/bias) | 3 | 10.80 | 18.77±0.10 | 7.97±0.10 | -16.9%±0.1% | -9.7%±0.2% | - | 15.2% | 15.2% | 14.6%±0.9% |
| tinyllama-1.1b | surrogate0.5 (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.15-w3) | 1 | 10.80 | 12.79 | 1.99 | -11.1% | -6.2% | - | 9.6% | 9.6% | 11.3% |

## Example outputs

Same prompt through the model before and after compression + recovery training.

### mistral-nemo-12b -- mistral-nemo-12b_variance_tol0.25_drop_ft500_ev64_fit300_tail0.15_norm-bias_g1.0-0.0-b0.2-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s>= Valkyria Chronicles III =

## Valkyria Chronicles III

Valkyria Chronicles III is a tactical role-playing game developed by Sega and Media Vision for the PlayStation Portable.
- **after:** <s>= Valkyria Chronicles III =

……..

= Valkyria Chronicles III =

All your base are belong to…..Valkyria Chronicles III

Valkyria Chronicles III is a

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s>Senjō no Valkyria 3 : Unrecorded Chroniclese (戦場のヴァルキュリア3 ～未録の戦記～, Senjō no Varukyuria 3 ~Miro
- **after:** <s>Senjō no Valkyria 3 : Unrecorded Chronicler’s Edition (Gekkō no Valkyava 3: Unrecorded Chronicler’s Edition) is a visual novel developed by the Japanese company

### mistral-nemo-12b -- mistral-nemo-12b_variance_tol0.25_drop_ft500_ev64_fit300_tail0.15_s43_norm-bias_g1.0-0.0-b0.2-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s>= Valkyria Chronicles III =

## Valkyria Chronicles III

Valkyria Chronicles III is a tactical role-playing game developed by Sega and Media Vision for the PlayStation Portable.
- **after:** <s>= Valkyria Chronicles III =

……..

= Valkyria Chronicles III =

All your base are belong to…..Valkyria Chronicles III

Valkyria Chronicles III is a

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s>Senjō no Valkyria 3 : Unrecorded Chroniclese (戦場のヴァルキュリア3 ～未録の戦記～, Senjō no Varukyuria 3 ~Miro
- **after:** <s>Senjō no Valkyria 3 : Unrecorded Chronicler’s Edition (2018)

……..

The Valkyria series is a tactical RPG series that was released on the PSP. The first game was

### mistral-nemo-12b -- mistral-nemo-12b_variance_tol0.25_mean_ft500_ev64_fit300_tail0.15_norm-bias_g1.0-0.0-b0.3-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s>= Valkyria Chronicles III =

## Valkyria Chronicles III

Valkyria Chronicles III is a tactical role-playing game developed by Sega and Media Vision for the PlayStation Portable.
- **after:** <s>= Valkyria Chronicles III = the the the10000111 the the the the the the the the the the the the the the the the the the the the the

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s>Senjō no Valkyria 3 : Unrecorded Chroniclese (戦場のヴァルキュリア3 ～未録の戦記～, Senjō no Varukyuria 3 ~Miro
- **after:** <s>Senjō no Valkyria 3 : Unrecorded Chronic the the the the the the the of the the the the the the of of the the the the the the the the the the the the the the the the

### mistral-nemo-12b -- mistral-nemo-12b_variance_tol0.25_mean_ft500_ev64_fit300_tail0.15_s43_norm-bias_g1.0-0.0-b0.3-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s>= Valkyria Chronicles III =

## Valkyria Chronicles III

Valkyria Chronicles III is a tactical role-playing game developed by Sega and Media Vision for the PlayStation Portable.
- **after:** <s>= Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s>Senjō no Valkyria 3 : Unrecorded Chroniclese (戦場のヴァルキュリア3 ～未録の戦記～, Senjō no Varukyuria 3 ~Miro
- **after:** <s>Senjō no Valkyria 3 : Unrecorded Chronic of the Valkyque » 2018

# 2018 » 2018 » 2018 » 

### mistral-nemo-12b -- mistral-nemo-12b_variance_tol0.25_surrogate_ft500_ev64_fit300_tail0.15_sr0.25_norm-bias_g1.0-0.0-b0.2-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s>= Valkyria Chronicles III =

## Valkyria Chronicles III

Valkyria Chronicles III is a tactical role-playing game developed by Sega and Media Vision for the PlayStation Portable.
- **after:** <s>= Valkyria Chronicles III =

## Valkyria Chronicles III

Valkyria Chronicles III is the third game in the Valkyria Chronicles series. It is set in the same time

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s>Senjō no Valkyria 3 : Unrecorded Chroniclese (戦場のヴァルキュリア3 ～未録の戦記～, Senjō no Varukyuria 3 ~Miro
- **after:** <s>Senjō no Valkyria 3 : Unrecorded Chronicler (2016) – 12 episodes

The story of the 100th Division, a group of soldiers who are fighting against

### mistral-nemo-12b -- mistral-nemo-12b_variance_tol0.25_surrogate_ft500_ev64_fit300_tail0.15_sr0.25_s43_norm-bias_g1.0-0.0-b0.2-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s>= Valkyria Chronicles III =

## Valkyria Chronicles III

Valkyria Chronicles III is a tactical role-playing game developed by Sega and Media Vision for the PlayStation Portable.
- **after:** <s>= Valkyria Chronicles III =

# Valkyria Chronicles III

## Valkyria Chronicles III

### Valkyria Chronicles III

Valkyria Chronicles III is a tactical role-play

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s>Senjō no Valkyria 3 : Unrecorded Chroniclese (戦場のヴァルキュリア3 ～未録の戦記～, Senjō no Varukyuria 3 ~Miro
- **after:** <s>Senjō no Valkyria 3 : Unrecorded Chronicler (Senjō no Valkyria 3: Unrecorded Chronicler) is a visual novel developed by Nitroplus and released on the Play

### opt-350m -- opt-350m_none_control_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** </s>= Valkyria Chronicles III =

The game is a sequel to the original Valkyria Chronicles, and it is a sequel to the original Valkyria Chronicles. The game is a
- **after:** </s>= Valkyria Chronicles III =

= = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

Senjō no Valkyria 3 : Unrecorded Chronic is a Japanese video game developed by Koei Tecmo and published by Koei
- **after:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

The first game in the series, Senjō no Valkyria 3 : Unrecorded Chronic, was released on the PlayStation 3 on November 17,

### opt-350m -- opt-350m_random_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** </s>= Valkyria Chronicles III =

The game is a sequel to the original Valkyria Chronicles, and it is a sequel to the original Valkyria Chronicles. The game is a
- **after:** </s>= Valkyria Chronicles III =

=

=

=

=

=

=

=

=

=

=



**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

Senjō no Valkyria 3 : Unrecorded Chronic is a Japanese video game developed by Koei Tecmo and published by Koei
- **after:** </s>Senjō no Valkyria 3 : Unrecorded Chronic Disease

Senjō no Valkyria 3: Unrecorded Chronic Disease is a Japanese manga series written by Shigeru Miyamoto and published by Sh

### opt-350m -- opt-350m_relevance_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** </s>= Valkyria Chronicles III =

The game is a sequel to the original Valkyria Chronicles, and it is a sequel to the original Valkyria Chronicles. The game is a
- **after:** </s>= Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

Senjō no Valkyria 3 : Unrecorded Chronic is a Japanese video game developed by Koei Tecmo and published by Koei
- **after:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

Senjō no Valkyria 3 : Unrecorded Chronic

Senjō no Valkyria 3 : Unrecorded Chronic

Senj

### opt-350m -- opt-350m_variance_tol0.25_drop_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** </s>= Valkyria Chronicles III =

The game is a sequel to the original Valkyria Chronicles, and it is a sequel to the original Valkyria Chronicles. The game is a
- **after:** </s>= Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

Senjō no Valkyria 3 : Unrecorded Chronic is a Japanese video game developed by Koei Tecmo and published by Koei
- **after:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

The game is a sequel to the first game, which was released in Japan in the mid-late 1990s.

The game was released on

### opt-350m -- opt-350m_variance_tol0.25_mean_CheapLayer_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** </s>= Valkyria Chronicles III =

The game is a sequel to the original Valkyria Chronicles, and it is a sequel to the original Valkyria Chronicles. The game is a
- **after:** </s>= Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

Senjō no Valkyria 3 : Unrecorded Chronic is a Japanese video game developed by Koei Tecmo and published by Koei
- **after:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

































### opt-350m -- opt-350m_variance_tol0.25_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** </s>= Valkyria Chronicles III =

The game is a sequel to the original Valkyria Chronicles, and it is a sequel to the original Valkyria Chronicles. The game is a
- **after:** </s>= Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

Senjō no Valkyria 3 : Unrecorded Chronic is a Japanese video game developed by Koei Tecmo and published by Koei
- **after:** </s>Senjō no Valkyria 3 : Unrecorded Chronicly Chronicly Chronicly Chronicly Chronicly Chronicly Chronicly Chronicly Chronicly Chronicly Chronicly Chronicly Chronicly Chronicly Chronicly Chronicly Chronic

### opt-350m -- opt-350m_variance_tol0.25_mean_ft500_ev256_fit300_tail0.15

**prompt:** `= Valkyria Chronicles III =`
- **before:** </s>= Valkyria Chronicles III =

The game is a sequel to the original Valkyria Chronicles, and it is a sequel to the original Valkyria Chronicles. The game is a
- **after:** </s>= Valkyria Chronicles III =

=






























**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

Senjō no Valkyria 3 : Unrecorded Chronic is a Japanese video game developed by Koei Tecmo and published by Koei
- **after:** </s>Senjō no Valkyria 3 : Unrecorded Chronicler

The first time I ever played a game with the soundtrack was in the early 1990s. I was playing a game called "Unrecorded Chronicler

### pythia-12b -- pythia-12b_variance_tol0.25_drop_ft500_ev64_fit300_tail0.15_norm-bias_g1.0-0.0-b0.2-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III =

I’m not sure if I’m going to get this game. I’m not sure if I’m going to get the first game
- **after:** = Valkyria Chronicles III = Valkyria Chronicles III: The Battle of Venus

Valkyria Chronicles III: The Battle of Venus is a role-playing game

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles of the Gallian War

Sengoku Basara: Samurai Kings

Sengoku Basara: Samurai Kings

Seng
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles of the Valkyria Universe

Sekai no Chikara Soushisha-Ban

Sekai no Chikara

### pythia-12b -- pythia-12b_variance_tol0.25_drop_ft500_ev64_fit300_tail0.15_s43_norm-bias_g1.0-0.0-b0.2-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III =

I’m not sure if I’m going to get this game. I’m not sure if I’m going to get the first game
- **after:** = Valkyria Chronicles III = Valkyria Chronicles III: The Battle of Venus

Valkyria Chronicles III: The Battle of Venus is a role-playing game

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles of the Gallian War

Sengoku Basara: Samurai Kings

Sengoku Basara: Samurai Kings

Seng
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles of the Valkyria Universe

Sekai no Chikara Soushisha-Ban

Sekai no Chikara

### pythia-12b -- pythia-12b_variance_tol0.25_mean_ft500_ev64_fit300_tail0.15_norm-bias_g1.0-0.0-b0.3-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III =

I’m not sure if I’m going to get this game. I’m not sure if I’m going to get the first game
- **after:** = Valkyria Chronicles III = Valkyria Chronicles 3

Valkyria Chronicles 3

Valkyria Chronicles 3

Valkyria Chronic

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles of the Gallian War

Sengoku Basara: Samurai Kings

Sengoku Basara: Samurai Kings

Seng
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles of Valkyria 3

Sengoku no Valkyria 3 : Unrecorded Chronicles of Valkyria 3

S

### pythia-12b -- pythia-12b_variance_tol0.25_mean_ft500_ev64_fit300_tail0.15_s43_norm-bias_g1.0-0.0-b0.3-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III =

I’m not sure if I’m going to get this game. I’m not sure if I’m going to get the first game
- **after:** = Valkyria Chronicles III = Valkyria Chronicles 3 = Valkyria Chronicles 3: The Final Battle = Valkyria Chronicles 3: The Final Battle:

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles of the Gallian War

Sengoku Basara: Samurai Kings

Sengoku Basara: Samurai Kings

Seng
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles of the Valkyria Crusade

: Unrecorded Chronicles of the Valkyria Crusade

: Unrecorded Chronicles of

### pythia-12b -- pythia-12b_variance_tol0.25_surrogate_ft500_ev64_fit300_tail0.15_sr0.25_norm-bias_g1.0-0.0-b0.2-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III =

I’m not sure if I’m going to get this game. I’m not sure if I’m going to get the first game
- **after:** = Valkyria Chronicles III = Valkyria Chronicles III: The Dark Road = Valkyria Chronicles III: The Dark Road: Final Fantasy = Valkyria Chronic

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles of the Gallian War

Sengoku Basara: Samurai Kings

Sengoku Basara: Samurai Kings

Seng
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles of the Valkyria Universe

Sengoku no Valkyria 3 : Unrecorded Chronicles of the Valkyria Universe


### pythia-12b -- pythia-12b_variance_tol0.25_surrogate_ft500_ev64_fit300_tail0.15_sr0.25_s43_norm-bias_g1.0-0.0-b0.2-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III =

I’m not sure if I’m going to get this game. I’m not sure if I’m going to get the first game
- **after:** = Valkyria Chronicles III = Valkyria Chronicles III: The Final Battle = Valkyria Chronicles III: The End of Fate = Valkyria Chronicles

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles of the Gallian War

Sengoku Basara: Samurai Kings

Sengoku Basara: Samurai Kings

Seng
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles of the Valkyria Chronicles

The Valkyria Chronicles are a series of novels and short stories written by S.C.

### pythia-410m -- pythia-410m_none_control_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = Valkyria Chronicles IV = Valkyria Chronicles V = Valkyria Chronicles VI = Valkyria Chronicles VII =
- **after:** = Valkyria Chronicles III = Valkyria Chronicles III

Valkyria Chronicles III

Valkyria Chronicles III

Valkyria Chronic

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Unrecorded Chronicles is a Japanese manga series written and illustrated by Takeshi Obata. It was serialized in the magazine Shogak
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles

The game was released on the same day as the game's release date, and was released on the same day as the game's release date,

### pythia-410m -- pythia-410m_random_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = Valkyria Chronicles IV = Valkyria Chronicles V = Valkyria Chronicles VI = Valkyria Chronicles VII =
- **after:** = Valkyria Chronicles III =

The game is a very simple one, but it is very fun. The game is a very simple one, but it is very fun. The game

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Unrecorded Chronicles is a Japanese manga series written and illustrated by Takeshi Obata. It was serialized in the magazine Shogak
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles

The game is a 3D RPG based on the Japanese manga series, which is a 3D RPG based on the Japanese manga series, which is

### pythia-410m -- pythia-410m_relevance_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = Valkyria Chronicles IV = Valkyria Chronicles V = Valkyria Chronicles VI = Valkyria Chronicles VII =
- **after:** = Valkyria Chronicles III = Valkyria Chronicles III

Valkyria Chronicles III

Valkyria Chronicles III

Valkyria Chronic

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Unrecorded Chronicles is a Japanese manga series written and illustrated by Takeshi Obata. It was serialized in the magazine Shogak
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles

The game's story is a bit of a mess. The game's story is a bit of a mess. The game's story is a bit

### pythia-410m -- pythia-410m_tiling_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = Valkyria Chronicles IV = Valkyria Chronicles V = Valkyria Chronicles VI = Valkyria Chronicles VII =
- **after:** = Valkyria Chronicles III =

































**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Unrecorded Chronicles is a Japanese manga series written and illustrated by Takeshi Obata. It was serialized in the magazine Shogak
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicist,
 S.

 S.
























### pythia-410m -- pythia-410m_variance_tol0.25_drop_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = Valkyria Chronicles IV = Valkyria Chronicles V = Valkyria Chronicles VI = Valkyria Chronicles VII =
- **after:** = Valkyria Chronicles III = Valkyries = Valkyries = Valkyries = Valkyries = Valkyries = Valkyries = Valk

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Unrecorded Chronicles is a Japanese manga series written and illustrated by Takeshi Obata. It was serialized in the magazine Shogak
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles :

The game is a sequel of the original game, the first game in the series, and a sequel of the original game, the first game

### pythia-410m -- pythia-410m_variance_tol0.25_mean_CheapLayer_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = Valkyria Chronicles IV = Valkyria Chronicles V = Valkyria Chronicles VI = Valkyria Chronicles VII =
- **after:** = Valkyria Chronicles III = Valkyria Chronicles III = Valkyria Chronicles III = Valkyria Chronicles III = Valkyria Chronicles III =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Unrecorded Chronicles is a Japanese manga series written and illustrated by Takeshi Obata. It was serialized in the magazine Shogak
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles: Unrecorded Chronicles (Unrecorded Chronicles )
tonemies:
















### pythia-410m -- pythia-410m_variance_tol0.25_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = Valkyria Chronicles IV = Valkyria Chronicles V = Valkyria Chronicles VI = Valkyria Chronicles VII =
- **after:** = Valkyria Chronicles III = Valkyria Chronicles III

Valkyria Chronicles III

Valkyria Chronicles III

Valkyria Chronic

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Unrecorded Chronicles is a Japanese manga series written and illustrated by Takeshi Obata. It was serialized in the magazine Shogak
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles (Valkyria 3)

The Chronicles of the Kingdom (Valkyria 3)

The Chronicles of the Kingdom (

### pythia-410m -- pythia-410m_variance_tol0.25_mean_ft500_ev256_fit300_tail0.15

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = Valkyria Chronicles IV = Valkyria Chronicles V = Valkyria Chronicles VI = Valkyria Chronicles VII =
- **after:** = Valkyria Chronicles III = Valkyrie Chronicles III

Valkyrie Chronicles III

Valkyrie Chronicles III

Valkyrie Chronic

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Unrecorded Chronicles is a Japanese manga series written and illustrated by Takeshi Obata. It was serialized in the magazine Shogak
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles

The game's soundtrack is a mix of the original soundtrack from the original series, and the soundtrack of the original series . The soundtrack is a mix

### qwen2.5-14b -- qwen2.5-14b_variance_tol0.25_drop_ft500_ev64_fit300_tail0.15_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Overview == Valkyria Chronicles III is a tactical role-playing game developed by Sega and published by Sega for the PlayStation Portable. It is the third game in
- **after:** = Valkyria Chronicles III = = Valkyria Chronicles = = Valkyria Chronicles = = Valkyria Chronicles = = Valkyria Chronicles = = Valkyria = = Valky

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler - Jeux vidéo (PS3)
Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler (PS
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War
The Japanese invasion of China is a subject that has been the focus of much debate. The Japanese military was defeated in China, but the

### qwen2.5-14b -- qwen2.5-14b_variance_tol0.25_mean_ft500_ev64_fit300_tail0.15_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Overview == Valkyria Chronicles III is a tactical role-playing game developed by Sega and published by Sega for the PlayStation Portable. It is the third game in
- **after:** = Valkyria Chronicles III = == Valkyria Chronicles III == The third game in the series, Valkyria Chronicles III, was released on the PlayStation 3 in 201

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler - Jeux vidéo (PS3)
Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler (PS
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War

Senjō no Valkyria 3

Senjō no Valkyria 3

The third game in the Valky

### qwen2.5-14b -- qwen2.5-14b_variance_tol0.25_mean_ft500_ev64_fit300_tail0.15_norm-bias_g1.0-0.0-b0.3-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Overview == Valkyria Chronicles III is a tactical role-playing game developed by Sega and published by Sega for the PlayStation Portable. It is the third game in
- **after:** = Valkyria Chronicles III = == Valkyria Chronicles III == The third game in the series, Valkyria Chronicles III, was released on the PlayStation 3 in 201

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler - Jeux vidéo (PS3)
Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler (PS
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War

Senjō no Valkyria 3

Senjō no Valkyria 3

The third game in the Valky

### qwen2.5-14b -- qwen2.5-14b_variance_tol0.25_mean_ft500_ev64_fit300_tail0.15_s43_norm-bias_g1.0-0.0-b0.3-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Overview == Valkyria Chronicles III is a tactical role-playing game developed by Sega and published by Sega for the PlayStation Portable. It is the third game in
- **after:** = Valkyria Chronicles III = == Valkyria Chronicles III == == Valkyria Chronicles III == == Valkyria Chronicles III == == Valkyria Chronicles III == == Valkyria

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler - Jeux vidéo (PS3)
Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler (PS
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the Valkyrian War
The Valkyrian War was a conflict between the Valkyries and the Empire of the Holy Britannian Empire. The

### qwen2.5-14b -- qwen2.5-14b_variance_tol0.25_surrogate_ft500_ev64_fit300_tail0.15_sr0.25_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Overview == Valkyria Chronicles III is a tactical role-playing game developed by Sega and published by Sega for the PlayStation Portable. It is the third game in
- **after:** = Valkyria Chronicles III = == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler - Jeux vidéo (PS3)
Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler (PS
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler
The Unrecorded Chronicles
The Unrecorded Chronicles
The Unrecorded Chronicles
The Unrecorded Chronicles
The Unrecorded Chronicles


### qwen2.5-14b -- qwen2.5-14b_variance_tol0.25_surrogate_ft500_ev64_fit300_tail0.15_sr0.25_s43_norm-bias_g1.0-0.0-b0.2-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Overview == Valkyria Chronicles III is a tactical role-playing game developed by Sega and published by Sega for the PlayStation Portable. It is the third game in
- **after:** = Valkyria Chronicles III = == Gameplay == === Story === The game is set in a fictional world of Valhalla, where the Valkyries are the main protagonists. The game is

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler - Jeux vidéo (PS3)
Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler (PS
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler - 100% Complete - 100% Complete - 100% Complete - 100% Complete - 1

### qwen2.5-3b -- qwen2.5-3b_none_control_mean_ft500_ev256_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Overview === Valkyria

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic

### qwen2.5-3b -- qwen2.5-3b_none_control_mean_ft500_ev256_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic

### qwen2.5-3b -- qwen2.5-3b_shortgpt_bi0.23_drop_ft500_ev256_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War of the Five Kingdoms
The War of the Five Kingdoms is a series of events that took place in the 15th century

### qwen2.5-3b -- qwen2.5-3b_shortgpt_bi0.2_drop_ft500_ev256_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = The game is a remake of the original Valkyria Chronicles. It is a turn-based strategy game. = Valkyria Chronicles = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War of the Three Kingdoms
The War of the Three Kingdoms is a historical fiction set in the 17th century. It is

### qwen2.5-3b -- qwen2.5-3b_variance_tol0.25_drop_ft500_ev256_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = Valkyria Chronicles III is a 2008 video game developed by Konami. It is the third game in the series. The game is a

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War of the Nations
The Valkyrie Chronicles is a series of video games based on the Valkyrie Profile, a series of role-playing

### qwen2.5-3b -- qwen2.5-3b_variance_tol0.25_drop_ft500_ev256_norm-bias_g1.0-0.0-b0.15-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = [[Image:Valkyria Chronicles III.jpg|thumb|200px|left|Valkyria Chronicles III]] [[Category:Valk

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic

### qwen2.5-3b -- qwen2.5-3b_variance_tol0.25_drop_ft500_ev256_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = Valkyria Chronicles III is a 2008 video game developed by Konami. It is the third game in the series. The game is a

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War of the Nations
The Valkyrie Chronicles is a series of video games based on the Valkyrie Profile, a series of role-playing

### qwen2.5-3b -- qwen2.5-3b_variance_tol0.25_mean_ft500_ev256_fit300_tail0.15_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = [[Valkyria Chronicles III]] is a [[Valkyria Chronicles]] video game developed by [=Valkyria Chronicles=] for [=Play

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War of the Roses
The Valkyria Chronicles is a video game developed by the Japanese developer, Koei Tecmo. It is the

### qwen2.5-3b -- qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit1000_tail0.15_sr0.25_simag_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = [[Valkyria Chronicles III]] is a [[Valkyria Chronicles III]] video game developed by [=Koei =] and published by [=

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War of the Worlds
The Valkyrie is a fictional character from the Germanic mythology. She is the leader of the Valkyries,

### qwen2.5-3b -- qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit1000_tail0.15_sr0.25_simag_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = [[File: Valkyria Chronicles III.png|File: Valkyria Chronicles III.png]] [[File: Valkyria Chronicles III.png|File: Valk

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War of the Nations

Senjō no Valkyria 3 is a 2012 video game developed by Atlus for the

### qwen2.5-3b -- qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = The Valkyria Chronicles is a video game developed by Konami Computer Entertainment Studios. It is the third installment in the Valkyria Chronicles series, and is

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War of the Worlds
Senjō no Valkyria is a 2012 video game developed by Atlus. It is the

### qwen2.5-3b -- qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = === The Valkyrie Chronicles is a [[http://www.vk-chronicles.com/|http://www.vk-chronicles.com/]] video

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War of the Worlds

Senjō no Valkyria is a 2013 video game developed by FromSoftware. It is the

### qwen2.5-3b -- qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_simag_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = [[Category: Valkyria Chronicles III]] [[Category: Valkyria Chronicles]] [[Category: Valkyria Chronicles]] [[Category: Valkyria Chronicles

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War of the Worlds
Senjō no Valkyria is a 2011 video game developed by FromSoftware and published by Sony

### qwen2.5-3b -- qwen2.5-3b_variance_tol0.4_mean_ft500_ev256_fit300_tail0.15_norm-bias_g1.0-0.0-b0.35-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = [[Image:Valkyria Chronicles III]] [[Image:Valkyria Chronicles III]] [[Image:Valkyria Chronicles III]] [[Image

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War of the Roses
The Valkyrie Chronicles is a video game developed by the Japanese company Atlus. It is a remake of the original

### qwen2.5-3b -- qwen2.5-3b_variance_tol0.4_mean_ft500_ev256_fit300_tail0.15_s43_norm-bias_g1.0-0.0-b0.35-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = [[Image: Valkyria Chronicles III]] [[Image: Valkyria Chronicles III]] [[Image: Valkyria Chronicles III]] [[Image: Valky

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War, a new game from the developers of the Valkyria Chronicles, is now available for download on the PlayStation Store. The game is also

### qwen2.5-7b -- qwen2.5-7b_none_control_mean_ft500_ev128_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Story == The story takes place in the year 2010, in a world where the nations of the world are divided into two factions: the
- **after:** = Valkyria Chronicles III = == Story == The story takes place in the year 2010, in a world where the nations of the world are divided into two factions: the

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler (戦場のヴァルキュリア3 未記録の録音者, Senjō no Valkyria 3:
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler (戦場のヴァルキュリア3 未記録の録音者, Senjō no Valkyria 3:

### qwen2.5-7b -- qwen2.5-7b_none_control_mean_ft500_ev128_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Story == The story takes place in the year 2010, in a world where the nations of the world are divided into two factions: the
- **after:** = Valkyria Chronicles III = == Story == The story takes place in the year 2010, in a world where the nations of the world are divided into two factions: the

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler (戦場のヴァルキュリア3 未記録の録音者, Senjō no Valkyria 3:
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler (戦場のヴァルキュリア3 未記録の録音者, Senjō no Valkyria 3:

### qwen2.5-7b -- qwen2.5-7b_shortgpt_bi0.15_drop_ft500_ev128_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Story == The story takes place in the year 2010, in a world where the nations of the world are divided into two factions: the
- **after:** = Valkyria Chronicles III = == Story == The story takes place in the year 2007, in a world where the [[War of the World]] has been raging for 

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler (戦場のヴァルキュリア3 未記録の録音者, Senjō no Valkyria 3:
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler's Tale
Senjō no Valkyria 3 : Unrecorded Chronicler's Tale
Senjō no Valkyria 3 :

### qwen2.5-7b -- qwen2.5-7b_shortgpt_bi0.2_drop_ft500_ev128_s44_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Story == The story takes place in the year 2010, in a world where the nations of the world are divided into two factions: the
- **after:** = Valkyria Chronicles III = [[Image:Valkyria Chronicles III.png|thumb|right|300px|Valkyria Chronicles III]] == Story == The story

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler (戦場のヴァルキュリア3 未記録の録音者, Senjō no Valkyria 3:
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler's Tale
Sujet: Re: [SPOILER] Senjō no Valkyria 3 : Unrecorded Chronicler's Tale [

### qwen2.5-7b -- qwen2.5-7b_variance_tol0.25_drop_ft500_ev128_fit300_tail0.15_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Story == The story takes place in the year 2010, in a world where the nations of the world are divided into two factions: the
- **after:** = Valkyria Chronicles III = == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler (戦場のヴァルキュリア3 未記録の録音者, Senjō no Valkyria 3:
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler's Tale (Valkyria Chronicles) - 2011-03-11
Valkyria Chronicles - 20

### qwen2.5-7b -- qwen2.5-7b_variance_tol0.25_drop_ft500_ev128_fit300_tail0.15_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Story == The story takes place in the year 2010, in a world where the nations of the world are divided into two factions: the
- **after:** = Valkyria Chronicles III = == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == ==

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler (戦場のヴァルキュリア3 未記録の録音者, Senjō no Valkyria 3:
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler's Tale (Valkyria Chronicles) - 2011-03-11
Valkyria Chronicles - 20

### qwen2.5-7b -- qwen2.5-7b_variance_tol0.25_mean_ft500_ev128_fit300_tail0.15_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Story == The story takes place in the year 2010, in a world where the nations of the world are divided into two factions: the
- **after:** = Valkyria Chronicles III = == Valkyria Chronicles == == Valkyria Chronicles == == Valkyria Chronicles == == Valkyria Chronicles == == Valkyria Chronicles == == Valk

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler (戦場のヴァルキュリア3 未記録の録音者, Senjō no Valkyria 3:
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler (2013)
Senjō no Valkyria 3 : Unrecorded Chronicler (2013)
Senjō no

### qwen2.5-7b -- qwen2.5-7b_variance_tol0.25_mean_ft500_ev128_fit300_tail0.15_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Story == The story takes place in the year 2010, in a world where the nations of the world are divided into two factions: the
- **after:** = Valkyria Chronicles III = == Story == The story takes place in the year 2010, in the fictional country of Valkyria Chronicles. The main character, Emilie

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler (戦場のヴァルキュリア3 未記録の録音者, Senjō no Valkyria 3:
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler - 2012-03-25
Senjō no Valkyria 3 : Unrecorded Chronicler - 2

### qwen2.5-7b -- qwen2.5-7b_variance_tol0.25_surrogate_ft500_ev128_fit300_tail0.15_sr0.25_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Story == The story takes place in the year 2010, in a world where the nations of the world are divided into two factions: the
- **after:** = Valkyria Chronicles III = The Valkyria Chronicles is a tactical role-playing game developed by Sega and published by Sega. The game is set in a fictional world where the Valkyria

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler (戦場のヴァルキュリア3 未記録の録音者, Senjō no Valkyria 3:
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler (Senjō no Valkyria 3) est un jeu vidéo de rôle développé par Clover Studio, sorti le 2010

### qwen2.5-7b -- qwen2.5-7b_variance_tol0.25_surrogate_ft500_ev128_fit300_tail0.15_sr0.25_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Story == The story takes place in the year 2010, in a world where the nations of the world are divided into two factions: the
- **after:** = Valkyria Chronicles III = = Valkyria Chronicles III = = Valkyria Chronicles III = = Valkyria Chronicles III = = Valkyria Chronicles III = = Valkyria

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler (戦場のヴァルキュリア3 未記録の録音者, Senjō no Valkyria 3:
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler
Sujet: Unrecorded Chronicler
Sujet: Re: Unrecorded Chronicler
Sujet: Re: Unrecorded Chronicler

### qwen2.5-7b -- qwen2.5-7b_variance_tol0.25_surrogate_ft500_ev128_fit300_tail0.15_sr0.25_simag_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Story == The story takes place in the year 2010, in a world where the nations of the world are divided into two factions: the
- **after:** = Valkyria Chronicles III = = Valkyria Chronicles III = = Valkyria Chronicles III = = Valkyria Chronicles III = = Valkyria Chronicles III = = Valkyria

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler (戦場のヴァルキュリア3 未記録の録音者, Senjō no Valkyria 3:
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler
Sujet : Senjō no Valkyria 3 : Unrecorded Chronicler
10/01/2012,

### tinyllama-1.1b -- tinyllama-1.1b_none_control_mean_ft500_ev256_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky

### tinyllama-1.1b -- tinyllama-1.1b_none_control_mean_ft500_ev256_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky

### tinyllama-1.1b -- tinyllama-1.1b_random_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria 3 = Valkyria 2 = Valkyria 2: The New Dentist = Valkyria 

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicons of the Walking Dead ( 尚游泳のValkyria3: Unrecorded Chopicons

### tinyllama-1.1b -- tinyllama-1.1b_relevance_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles III ( 2010 ) is a role-playing video game developed by the Japanese company Shibuya.

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronic World War ( 2019 )
- The game is a first-person shooter set in a post-apocalyptic world where the

### tinyllama-1.1b -- tinyllama-1.1b_shortgpt_bi0.15_drop_ft500_ev256_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Rising = Valkyria: Rilana's Path = Valkyria: Rilana's Rift =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

References:

1. "The Battle of the Thousand Bags of Clothing: The Battle of the Thousand Cl

### tinyllama-1.1b -- tinyllama-1.1b_tiling_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronic , the first name of the temple of the temple of the temple of the temple of the temple of the temple of the temple of the temple of the temple of

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.25_drop_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria: The Legacy (Valkyria Series)

The game is a sequel to the original game, and it is a

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler (2015)

The first book of the series, published in 2015, was a collection of unrecorded chron

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.25_drop_ft500_ev256_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles III

The game's storyline:

The storyline is a story of a group of people who are str

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

Sen Senekan

Sen Senekan

Sen Senekan

Sen Senekan

S

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.25_drop_ft500_ev256_norm-bias_g1.0-0.0-b0.15-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles III (PS3)

The game features a story mode where the player can choose to play as a male or female protagon

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler, a Valkyrie who has been a Valkyrie for 1000 years.

The Valkyrie is a

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.25_mean_ft500_ev256_fit300_tail0.15_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Final Battle = Valkyria Chronicles 4: The

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler (2011)
- Senjō no Valkyria 3 : Unrecorded Chronicler (2011)

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.25_mean_ft500_ev256_fit300_tail0.15_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles III = Valkyria Chronicles III = Valkyria Chronicles III = Valkyria Chronicles III =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler
- Senjō no Valkyria 3: Unrecorded Chronicler

The first two are based on the same story.

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.25_mean_ft500_ev256_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles III

The game is a combination of turn-based and real-time strategy games. The game has a lot of strateg

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

Sen Senjō no Valkyria 3: The Chronicler

Sen Senjō no Valkyria

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.25_mean_ft500_ev256_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles III

The game is a combination of turn-based and real-time strategy games. The game has a lot of strateg

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

Sen Senjō no Valkyria 3: The Chronicler

Sen Senjō no Valkyria

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles III
- 1999 - 2010 = Valkyria Chronicles II = Valky

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler
 2012 : Senjō no Valkyria 3 : Unrecorded Chronicler
 2012 :

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles II = Valkyria Chronicles 2 = Valkyria Chronicles 3 = Valkyria Chronicles

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler of the Kingdom of the Saxons.

In the 19th century, the Japanese language was recognized as a separate language from Japanese, and

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_simag_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles II = Valkyria Chronicles 2 = Valkyria Chronicles 3 = Valkyria Chronicles

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler
 2014 : Senjō no Valkyria 3 : Unrecorded Chronicler
 2014 :

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.5_s43_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles II = Valkyria Chronicles 2 = Valkyria Chronicles 3 = Valkyria Chronicles

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler
 2015 : Senjō no Valkyria 3 : Unrecorded Chronicler
 2015 :

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.5_mean_ft500_ev256_fit300_tail0.15_norm-bias_g1.0-0.0-b0.35-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles = Valkyria Chronicles = Valkyria Chronicles = Valkyria Chronicles = Valkyria

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler 
- Senjō no Kuni 
- Senjō no Kuni 
- Senjō no Kuni 
- Sen

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.6_mean_ft500_ev256_fit300_tail0.15_norm-bias_g1.0-0.0-b0.45-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III =


 = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronic 2011.
 Senha 3000 2011.
 Senha 300 2011

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.75_mean_ft500_ev256_fit300_tail0.15_norm-bias_g1.0-0.0-b0.5-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronic 1999 , 2011 , 2011 , 2011 , 2011 , 2

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.7_mean_ft500_ev256_fit300_tail0.15_norm-bias_g1.0-0.0-b0.45-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III =


 = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronic 2011.
 Senha 3000 2011.
 Senha 300 2011

_7 run(s) excluded: 7 x generation-audit re-run (long samples only)._

