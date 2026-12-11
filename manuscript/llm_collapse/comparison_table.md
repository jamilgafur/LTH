# Compression and resource savings

Perplexity is measured on the **held-out** evaluation corpus after recovery training (each run's `eval_source` names it); runs that evaluated on the recovery corpus are excluded. Multi-seed cells are mean±std. `Δ HS acc` is the HellaSwag zero-shot accuracy change. `fwd ms saved` is measured on the same hardware per model.

| model | arm | seeds | ppl before | ppl after | Δ ppl | Δ HS acc | params saved | size saved | fwd ms saved |
|---|---|---|---|---|---|---|---|---|---|
| opt-350m | control (none, ft500) | 1 | 30.76 | 32.29 | 1.53 | +1.0% | 0.0% | 0.0% | 20.9% |
| opt-350m | drop (variance, ft500) | 1 | 30.76 | 48.66 | 17.91 | -1.0% | 22.8% | 22.8% | 23.9% |
| opt-350m | mean (random, ft500) | 1 | 30.76 | 35.98 | 5.22 | -2.0% | 3.8% | 3.8% | 0.4% |
| opt-350m | mean (relevance, ft500) | 1 | 30.76 | 34.58 | 3.83 | +0.0% | 3.8% | 3.8% | -0.2% |
| opt-350m | mean (variance, ft500) | 1 | 30.76 | 46.86 | 16.11 | -4.0% | 15.2% | 15.2% | 15.1% |
| opt-350m | mean (variance, ft500, fit300, tail0.15) | 1 | 30.76 | 44.78 | 14.03 | -1.0% | 15.2% | 15.2% | 14.4% |
| opt-350m | replacement:replacements.CheapLayer (variance, ft500) | 1 | 30.76 | 64.20 | 33.44 | -4.0% | 22.2% | 22.2% | 22.5% |
| pythia-410m | control (none, ft500) | 1 | 21.48 | 29.07 | 7.59 | +2.0% | 0.0% | 0.0% | 4.6% |
| pythia-410m | drop (variance, ft500) | 1 | 21.48 | 43.23 | 21.75 | -4.0% | 15.5% | 15.5% | 16.8% |
| pythia-410m | mean (random, ft500) | 1 | 21.48 | 33.26 | 11.78 | -6.0% | 3.1% | 3.1% | 5.1% |
| pythia-410m | mean (relevance, ft500) | 1 | 21.48 | 31.64 | 10.16 | -2.0% | 3.1% | 3.1% | 2.8% |
| pythia-410m | mean (tiling, ft500) | 1 | 21.48 | 496.32 | 474.84 | -23.0% | 37.3% | 37.3% | 46.2% |
| pythia-410m | mean (variance, ft500) | 1 | 21.48 | 41.52 | 20.04 | -4.0% | 9.3% | 9.3% | 10.1% |
| pythia-410m | mean (variance, ft500, fit300, tail0.15) | 1 | 21.48 | 40.14 | 18.65 | -2.0% | 9.3% | 9.3% | 12.0% |
| pythia-410m | replacement:replacements.CheapLayer (variance, ft500) | 1 | 21.48 | 61.84 | 40.36 | -8.0% | 15.0% | 15.0% | 17.4% |
| qwen2.5-3b | drop (variance, ft500, norm/bias) | 1 | 10.67 | 17.67 | 7.01 | -7.0% | 22.5% | 22.5% | 24.0% |
| qwen2.5-3b | drop (variance, ft500, norm/bias, g1.0-0.0-b0.15-w3) | 1 | 10.67 | 11.95 | 1.28 | -3.0% | 7.5% | 7.5% | 8.2% |
| qwen2.5-3b | mean (variance, ft500, fit300, tail0.15, norm/bias) | 1 | 10.67 | 14.67 | 4.00 | -7.0% | 15.0% | 15.0% | 15.7% |
| qwen2.5-3b | mean (variance, ft500, fit300, tail0.15, tol0.4, norm/bias, g1.0-0.0-b0.35-w3) | 1 | 10.67 | 16.38 | 5.72 | -6.0% | 17.5% | 17.5% | 18.7% |
| qwen2.5-3b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias) | 3 | 10.67 | 15.17±0.14 | 4.51±0.14 | -7.0%±2.6% | 19.9% | 19.9% | 20.6%±6.9% |
| qwen2.5-3b | surrogate0.5 (variance, ft500, fit300, tail0.15, norm/bias) | 1 | 10.67 | 15.38 | 4.71 | -11.0% | 18.3% | 18.3% | 15.2% |
| qwen2.5-7b | drop (variance, ft500, fit300, tail0.15, norm/bias) | 1 | 8.74 | 12.62 | 3.88 | -9.0% | 18.4% | 18.4% | 19.7% |
| qwen2.5-7b | mean (variance, ft500, fit300, tail0.15, norm/bias) | 1 | 8.74 | 11.88 | 3.14 | -7.0% | 12.2% | 12.2% | 12.9% |
| qwen2.5-7b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias) | 1 | 8.74 | 11.15 | 2.41 | -9.0% | 16.3% | 16.3% | 15.8% |
| tinyllama-1.1b | control (none, ft500, norm/bias) | 2 | 10.80±0.00 | 10.77±0.00 | -0.03±0.00 | +0.0% | 0.0% | 0.0% | -5.5%±8.5% |
| tinyllama-1.1b | drop (variance, ft500) | 1 | 10.80 | 20.06 | 9.26 | -17.0% | 20.0% | 20.0% | 20.4% |
| tinyllama-1.1b | drop (variance, ft500, norm/bias) | 3 | 10.80 | 34.64±0.06 | 23.83±0.06 | -19.0% | 20.0% | 20.0% | 20.9%±0.4% |
| tinyllama-1.1b | drop (variance, ft500, norm/bias, g1.0-0.0-b0.15-w3) | 3 | 10.80 | 16.62±0.02 | 5.82±0.02 | -16.0% | 12.0% | 12.0% | 12.5%±0.7% |
| tinyllama-1.1b | mean (random, ft500) | 1 | 10.80 | 18.25 | 7.45 | -9.0% | 4.0% | 4.0% | 2.6% |
| tinyllama-1.1b | mean (relevance, ft500) | 1 | 10.80 | 14.71 | 3.91 | -14.0% | 4.0% | 4.0% | 17.6% |
| tinyllama-1.1b | mean (tiling, ft500) | 1 | 10.80 | 426.50 | 415.70 | -37.0% | 44.0% | 44.0% | 45.5% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15, norm/bias) | 3 | 10.80 | 19.58±1.28 | 8.78±1.28 | -15.0%±2.0% | 12.0% | 12.0% | 11.9%±0.2% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15, tol0.5, norm/bias, g1.0-0.0-b0.35-w3) | 1 | 10.80 | 19.66 | 8.86 | -18.0% | 16.0% | 16.0% | 16.6% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15, tol0.6, norm/bias, g1.0-0.0-b0.45-w3) | 1 | 10.80 | 32.13 | 21.33 | -21.0% | 24.0% | 24.0% | 25.5% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15, tol0.7, norm/bias, g1.0-0.0-b0.45-w3) | 1 | 10.80 | 32.13 | 21.33 | -21.0% | 24.0% | 24.0% | 25.5% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15, tol0.75, norm/bias, g1.0-0.0-b0.5-w3) | 1 | 10.80 | 177.59 | 166.79 | -29.0% | 28.0% | 28.0% | 29.4% |
| tinyllama-1.1b | mean (variance, ft500, norm/bias) | 2 | 10.80±0.00 | 28.93±0.07 | 18.12±0.07 | -18.0% | 12.0% | 12.0% | 14.6%±0.5% |
| tinyllama-1.1b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias) | 3 | 10.80 | 18.81±0.12 | 8.01±0.12 | -12.7%±1.5% | 16.0% | 16.0% | 5.8%±4.1% |
| tinyllama-1.1b | surrogate0.25 (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.15-w3) | 1 | 10.80 | 12.84 | 2.04 | -13.0% | 10.0% | 10.0% | -1.1% |
| tinyllama-1.1b | surrogate0.5 (variance, ft500, fit300, tail0.15, norm/bias) | 3 | 10.80 | 18.77±0.10 | 7.97±0.10 | -12.3%±2.5% | 15.2% | 15.2% | 9.8%±0.9% |
| tinyllama-1.1b | surrogate0.5 (variance, ft500, fit300, tail0.15, norm/bias, g1.0-0.0-b0.15-w3) | 1 | 10.80 | 12.79 | 1.99 | -13.0% | 9.6% | 9.6% | -3.9% |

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

= Valkyria Chronicles III = Valkyria Chronicles III = Valkyria Chronicles III = Valkyria Chronicles III = Valkyria Chronicles III

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

Senjō no Valkyria 3 : Unrecorded Chronic is a Japanese video game developed by Koei Tecmo and published by Koei
- **after:** </s>Senjō no Valkyria 3 : Unrecorded Chronicler

Senjō no Valkyria 3: Unrecorded Chronicler is a Japanese manga series written by Shigeru Miyamoto and published by Sh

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
- **after:** </s>Senjō no Valkyria 3 : Unrecorded Chronicly

The first time I saw the game, I was really excited for it. I thought it was going to be a great game, but I was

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
- **after:** </s>Senjō no Valkyria 3 : Unrecorded Chronicly

The first game in the series was released in Japan in 1996. It was the first game in the series to feature a voice-pacing system

### opt-350m -- opt-350m_variance_tol0.25_mean_ft500_ev256_fit300_tail0.15

**prompt:** `= Valkyria Chronicles III =`
- **before:** </s>= Valkyria Chronicles III =

The game is a sequel to the original Valkyria Chronicles, and it is a sequel to the original Valkyria Chronicles. The game is a
- **after:** </s>= Valkyria Chronicles III =

=






























**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

Senjō no Valkyria 3 : Unrecorded Chronic is a Japanese video game developed by Koei Tecmo and published by Koei
- **after:** </s>Senjō no Valkyria 3 : Unrecorded Chronicler's first album

The album was released on the same day as the first single from the album, "The Great War" (which was released on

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
- **after:** = Valkyria Chronicles III = The Battle of the Trees

The Battle of the Trees (Tales of the Battle of the Trees)

The Battle of the T

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Unrecorded Chronicles is a Japanese manga series written and illustrated by Takeshi Obata. It was serialized in the magazine Shogak
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles of the Kingdom of the Three Sisters (Kōsō no Valkyria 3 : Unrecorded Chronicles of the Kingdom of the Three Sisters (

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
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles
































### pythia-410m -- pythia-410m_variance_tol0.25_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = Valkyria Chronicles IV = Valkyria Chronicles V = Valkyria Chronicles VI = Valkyria Chronicles VII =
- **after:** = Valkyria Chronicles III = Valkyria Chronicles IV = Valkyria Chronicles IV = Valkyria Chronicles IV = Valkyria Chronicles IV =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Unrecorded Chronicles is a Japanese manga series written and illustrated by Takeshi Obata. It was serialized in the magazine Shogak
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles (2007)

The Chronicles of the Kingdom of the Kingdom of the Kingdom of the Kingdom of the Kingdom of the Kingdom of the Kingdom of the

### pythia-410m -- pythia-410m_variance_tol0.25_mean_ft500_ev256_fit300_tail0.15

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = Valkyria Chronicles IV = Valkyria Chronicles V = Valkyria Chronicles VI = Valkyria Chronicles VII =
- **after:** = Valkyria Chronicles III = Valkyrie Chronicles III

The game's main system is a 3D 3D platformer with a 3D engine. The game's main

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Unrecorded Chronicles is a Japanese manga series written and illustrated by Takeshi Obata. It was serialized in the magazine Shogak
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Chronicles of the Chronicles of the Chronicles of the Chronicles of the Chronicles of the Chronicles of the Chronicles of the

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

### qwen2.5-3b -- qwen2.5-3b_variance_tol0.25_mean_ft500_ev256_fit300_tail0.15_norm-bias

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = [[Image:ValkyriaChroniclesIII.jpg|thumb|200px|Valkyria Chronicles III]] === Description === Valkyria
- **after:** = Valkyria Chronicles III = [[Category: Valkyria Chronicles]] [[Category: Valkyria Chronicles]] [[Category: Valkyria Chronicles]] [[Category: Valkyria Chronicles]]

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War of the Roses
The Valkyria Chronicles is a video game developed by Konami for the PlayStation 3. It was released in 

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
- **after:** = Valkyria Chronicles III = [[Image:Valkyria Chronicles III]] [[Image:Valkyria Chronicles III]] [[Image:Valkyria Chronicles III]] [[Image

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronicler
Senjō no Valkyria 3 : Unrecorded Chronic
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicler of the War of the Roses
The Valkyrie Chronicles is a 2011 video game developed by the Japanese developer, Square Enix,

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
- **after:** <s> = Valkyria Chronicles III = Valkyria: The Legacy Collection
 <|assistant|>
 
 
 
 
 
 
 
 

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler (2015)
 <|assistant|>
 
 
 
 
 
 
 
 
 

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
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles III
- 1999 = Valkyria Chronicles III

The game's name is a reference

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler
- Senjō no Valkyria 3: Unrecorded Chronicler

The Chronicler is a member of the Chron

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
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles III = Valkyria Chronicles III = Valkyria Chronicles III = Valkyria Chronicles III =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler 

Senjūto no Kuni 

Senjūto no Kuni 

Senjūto no

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.6_mean_ft500_ev256_fit300_tail0.15_norm-bias_g1.0-0.0-b0.45-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles = Valkyria Chronicles = Valkyria Chronicles = Valkyria Chronicles = Valkyria

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronic 
 2011
 2012
 2013
 2013
 2013


### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.75_mean_ft500_ev256_fit300_tail0.15_norm-bias_g1.0-0.0-b0.5-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valtia 1911
  = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronic 1911
 1911 , 1911 , 1911 , 1911 , 1

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.7_mean_ft500_ev256_fit300_tail0.15_norm-bias_g1.0-0.0-b0.45-w3

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = Valkyria Chronicles = Valkyria Chronicles = Valkyria Chronicles = Valkyria Chronicles = Valkyria

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronic 
 2011
 2012
 2013
 2013
 2013

