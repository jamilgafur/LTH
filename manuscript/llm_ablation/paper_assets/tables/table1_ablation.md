# MoE backdoor ablation: what each ranking signal buys (mean ± std over seeds).

| model | ablation | rank by | keep / collapse | delta ppl | params saved | poison rate before | poison rate after | causal ratio |
|---|---|---|---|---|---|---|---|---|
| olmoe-1b-7b | experts | max_corr | keep0.5 | -18.87 | 46.6% | - | - | - |
| olmoe-1b-7b | experts | poison | keep0.75 | 37.73 | 23.3% | 0.500 | 0.000 | 3.176 |
| olmoe-1b-7b | experts | poison | keep0.9 | 15.19 | 8.7% | 0.500 | 0.000 | 6.671 |
| olmoe-1b-7b | layers | max_corr | collapse2 | 11.56 | 12.1% | - | - | - |
| qwen1.5-moe | experts | max_corr | keep0.5 | -10.90 | 43.5% | - | - | - |
| qwen1.5-moe | layers | max_corr | collapse2 | -11.35 | 8.0% | - | - | - |
