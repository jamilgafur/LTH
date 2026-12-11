# Compression and resource savings

Perplexity is measured on the **held-out** evaluation corpus after recovery training (each run's `eval_source` names it); runs that evaluated on the recovery corpus are excluded. Multi-seed cells are mean±std. `Δ HS acc` is the HellaSwag zero-shot accuracy change. `fwd ms saved` is measured on the same hardware per model.

| model | arm | seeds | ppl before | ppl after | Δ ppl | Δ HS acc | params saved | size saved | fwd ms saved |
|---|---|---|---|---|---|---|---|---|---|
| opt-350m | control (none, ft500) | 1 | 30.76 | 32.29 | 1.53 | -0.9% | 0.0% | 0.0% | -3.9% |
| opt-350m | drop (variance, ft500) | 1 | 30.76 | 48.59 | 17.84 | -5.0% | 22.8% | 22.8% | 23.6% |
| opt-350m | mean (random, ft500) | 1 | 30.76 | 35.77 | 5.02 | -2.0% | 3.8% | 3.8% | 2.1% |
| opt-350m | mean (relevance, ft500) | 1 | 30.76 | 34.58 | 3.83 | -0.6% | 3.8% | 3.8% | 2.9% |
| opt-350m | mean (variance, ft500) | 1 | 30.76 | 47.53 | 16.77 | -4.9% | 15.2% | 15.2% | 17.1% |
| opt-350m | mean (variance, ft500, fit300, tail0.15) | 1 | 30.76 | 44.82 | 14.06 | -4.5% | 15.2% | 15.2% | 15.0% |
| opt-350m | replacement:replacements.CheapLayer (variance, ft500) | 1 | 30.76 | 63.69 | 32.93 | -6.1% | 22.2% | 22.2% | 23.8% |
| pythia-410m | control (none, ft500) | 1 | 21.48 | 29.07 | 7.59 | -1.9% | 0.0% | 0.0% | -2.8% |
| pythia-410m | drop (variance, ft500) | 1 | 21.48 | 43.23 | 21.75 | -7.0% | 15.5% | 15.5% | 18.7% |
| pythia-410m | mean (random, ft500) | 1 | 21.48 | 32.61 | 11.13 | -3.5% | 3.1% | 3.1% | 0.1% |
| pythia-410m | mean (relevance, ft500) | 1 | 21.48 | 31.64 | 10.16 | -4.0% | 3.1% | 3.1% | 5.4% |
| pythia-410m | mean (tiling, ft500) | 1 | 21.48 | 496.32 | 474.84 | -14.7% | 37.3% | 37.3% | 45.9% |
| pythia-410m | mean (variance, ft500) | 1 | 21.48 | 42.23 | 20.76 | -7.0% | 9.3% | 9.3% | 11.5% |
| pythia-410m | mean (variance, ft500, fit300, tail0.15) | 1 | 21.48 | 39.79 | 18.31 | -6.7% | 9.3% | 9.3% | 11.7% |
| pythia-410m | replacement:replacements.CheapLayer (variance, ft500) | 1 | 21.48 | 61.11 | 39.63 | -9.5% | 15.0% | 15.0% | 15.8% |
| qwen2.5-3b | drop (variance, ft500, norm/bias) | 1 | 10.67 | 17.67 | 7.01 | -19.8% | 22.5% | 22.5% | 22.9% |
| qwen2.5-3b | drop (variance, ft500, norm/bias, g1.0-0.0-b0.15-w3) | 1 | 10.67 | 11.95 | 1.28 | -5.2% | 7.5% | 7.5% | 9.7% |
| qwen2.5-3b | mean (variance, ft500, fit300, tail0.15, norm/bias) | 1 | 10.67 | 14.35 | 3.69 | -18.2% | 15.0% | 15.0% | 16.8% |
| qwen2.5-3b | mean (variance, ft500, fit300, tail0.15, tol0.4, norm/bias, g1.0-0.0-b0.35-w3) | 1 | 10.67 | 17.03 | 6.36 | -24.4% | 17.5% | 17.5% | 5.5% |
| qwen2.5-3b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias) | 3 | 10.67 | 15.17±0.14 | 4.51±0.14 | -21.0%±0.2% | 19.9% | 19.9% | 15.5%±1.8% |
| qwen2.5-3b | surrogate0.5 (variance, ft500, fit300, tail0.15, norm/bias) | 1 | 10.67 | 15.38 | 4.71 | -21.2% | 18.3% | 18.3% | 16.2% |
| qwen2.5-7b | drop (variance, ft500, fit300, tail0.15, norm/bias) | 1 | 8.74 | 12.62 | 3.88 | -15.9% | 18.4% | 18.4% | 21.0% |
| qwen2.5-7b | mean (variance, ft500, fit300, tail0.15, norm/bias) | 1 | 8.74 | 11.88 | 3.14 | -16.1% | 12.2% | 12.2% | 13.0% |
| qwen2.5-7b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias) | 1 | 8.74 | 11.15 | 2.41 | -13.4% | 16.3% | 16.3% | 15.4% |
| tinyllama-1.1b | control (none, ft500, norm/bias) | 2 | 10.80 | 10.77±0.00 | -0.03±0.00 | -0.0%±0.0% | 0.0% | 0.0% | 2.2%±1.1% |
| tinyllama-1.1b | drop (variance, ft500) | 1 | 10.80 | 20.08 | 9.28 | -18.0% | 20.0% | 20.0% | 12.4% |
| tinyllama-1.1b | drop (variance, ft500, norm/bias) | 3 | 10.80 | 34.63±0.06 | 23.83±0.06 | -21.6%±0.0% | 20.0% | 20.0% | 24.6%±6.9% |
| tinyllama-1.1b | drop (variance, ft500, norm/bias, g1.0-0.0-b0.15-w3) | 3 | 10.80 | 16.62±0.02 | 5.82±0.02 | -16.9%±0.0% | 12.0% | 12.0% | 13.9%±1.8% |
| tinyllama-1.1b | mean (random, ft500) | 1 | 10.80 | 18.25 | 7.45 | -8.8% | 4.0% | 4.0% | 13.9% |
| tinyllama-1.1b | mean (relevance, ft500) | 1 | 10.80 | 14.71 | 3.91 | -6.2% | 4.0% | 4.0% | 6.5% |
| tinyllama-1.1b | mean (tiling, ft500) | 1 | 10.80 | 426.50 | 415.70 | -34.6% | 44.0% | 44.0% | 42.7% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15, norm/bias) | 3 | 10.80 | 20.79±3.10 | 9.99±3.10 | -17.9%±1.6% | 12.0% | 12.0% | 12.8%±3.8% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15, tol0.5, norm/bias, g1.0-0.0-b0.35-w3) | 1 | 10.80 | 18.71 | 7.91 | -19.9% | 16.0% | 16.0% | 18.3% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15, tol0.6, norm/bias, g1.0-0.0-b0.45-w3) | 1 | 10.80 | 41.45 | 30.65 | -29.0% | 24.0% | 24.0% | 26.2% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15, tol0.7, norm/bias, g1.0-0.0-b0.45-w3) | 1 | 10.80 | 41.45 | 30.65 | -29.0% | 24.0% | 24.0% | 17.7% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15, tol0.75, norm/bias, g1.0-0.0-b0.5-w3) | 1 | 10.80 | 69.37 | 58.57 | -31.3% | 28.0% | 28.0% | 28.9% |
| tinyllama-1.1b | mean (variance, ft500, norm/bias) | 2 | 10.80 | 28.93±0.07 | 18.13±0.07 | -20.1%±0.1% | 12.0% | 12.0% | 18.5%±4.4% |
| tinyllama-1.1b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias) | 3 | 10.80 | 18.81±0.12 | 8.01±0.12 | -16.8%±0.1% | 16.0% | 16.0% | 15.0%±0.9% |
| tinyllama-1.1b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.15-w3) | 1 | 10.80 | 12.84 | 2.04 | -11.1% | 10.0% | 10.0% | 27.1% |
| tinyllama-1.1b | surrogate0.5 (variance, ft500, fit300, tail0.15, norm/bias) | 3 | 10.80 | 18.77±0.10 | 7.97±0.10 | -16.9%±0.1% | 15.2% | 15.2% | 14.6%±0.9% |
| tinyllama-1.1b | surrogate0.5 (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.15-w3) | 1 | 10.80 | 12.79 | 1.99 | -11.1% | 9.6% | 9.6% | 11.3% |

## Example outputs

Same prompt through the model before and after compression + recovery training.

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

### qwen2.5-3b -- qwen2.5-3b_variance_tol0.25_drop_ft500_ev256_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = Valkyria Chronicles III is a 2010 video game developed by Konami. It is the third game in the series. It is a third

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

### qwen2.5-3b -- qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = The Valkyria Chronicles is a video game developed by Konami Computer Entertainment Studios. It is a third-person shooter set in a post-apocalyptic world. The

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
Senjō no Valkyria is a 2012 video game developed by FromSoftware. The game is

### qwen2.5-3b -- qwen2.5-3b_variance_tol0.4_mean_ft500_ev256_fit300_tail0.15_norm-bias_g1.0-0.0-b0.35-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = [[Valkyria Chronicles]] is a [[Valkyria Chronicles]] video game for the PlayStation 3. It is a [[Valkyria

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War of the Roses
The Valkyrie Chronicles is a 2015 Japanese anime series created by Studio Ghibli. The series

### qwen2.5-7b -- qwen2.5-7b_variance_tol0.25_drop_ft500_ev128_fit300_tail0.15_norm-bias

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

### qwen2.5-7b -- qwen2.5-7b_variance_tol0.25_surrogate_ft500_ev128_fit300_tail0.15_sr0.25_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = == Story == The story takes place in the year 2010, in a world where the nations of the world are divided into two factions: the
- **after:** = Valkyria Chronicles III = The Valkyria Chronicles is a tactical role-playing game developed by Sega and published by Sega. The game is set in a fictional world where the Valkyria

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler (戦場のヴァルキュリア3 未記録の録音者, Senjō no Valkyria 3:
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler (Senjō no Valkyria 3) est un jeu vidéo de rôle développé par Clover Studio, sorti le 2010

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
- **after:** <s> = Valkyria Chronicles III = Chronicle of the Fourth Legend of the Fourth Legend of the Fourth Legend of the Fourth Legend of the Fourth Legend

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler
 2019 : Senjō no Valkyria 3 : Unrecorded Chronicler
 2019 :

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
