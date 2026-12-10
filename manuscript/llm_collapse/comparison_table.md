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
| pythia-410m | replacement:replacements.CheapLayer (variance, ft500) | 1 | 21.48 | 61.84 | 40.36 | -8.0% | 15.0% | 15.0% | 17.4% |
| tinyllama-1.1b | control (none, ft500) | 2 | 10.80±0.00 | 10.77±0.00 | -0.03±0.00 | +0.0% | 0.0% | 0.0% | -5.5%±8.5% |
| tinyllama-1.1b | drop (variance, ft500) | 1 | 10.80 | 20.06 | 9.26 | -17.0% | 20.0% | 20.0% | 20.4% |
| tinyllama-1.1b | mean (random, ft500) | 1 | 10.80 | 18.25 | 7.45 | -9.0% | 4.0% | 4.0% | 2.6% |
| tinyllama-1.1b | mean (relevance, ft500) | 1 | 10.80 | 14.71 | 3.91 | -14.0% | 4.0% | 4.0% | 17.6% |
| tinyllama-1.1b | mean (tiling, ft500) | 1 | 10.80 | 426.50 | 415.70 | -37.0% | 44.0% | 44.0% | 45.5% |
| tinyllama-1.1b | mean (variance, ft500) | 2 | 10.80±0.00 | 28.93±0.07 | 18.12±0.07 | -18.0% | 12.0% | 12.0% | 14.6%±0.5% |
| tinyllama-1.1b | mean (variance, ft500, fit300, tail0.15) | 2 | 10.80 | 20.31±0.23 | 9.51±0.23 | -14.0%±1.4% | 12.0% | 12.0% | 11.9%±0.3% |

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
