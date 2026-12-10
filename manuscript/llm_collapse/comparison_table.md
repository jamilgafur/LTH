# Compression and resource savings

Perplexity is measured on the **held-out** evaluation corpus after recovery training (each run's `eval_source` names it); runs that evaluated on the recovery corpus are excluded. Multi-seed cells are mean±std. `Δ HS acc` is the HellaSwag zero-shot accuracy change. `fwd ms saved` is measured on the same hardware per model.

| model | arm | seeds | ppl before | ppl after | Δ ppl | Δ HS acc | params saved | size saved | fwd ms saved |
|---|---|---|---|---|---|---|---|---|---|
| opt-350m | control (none, ft500) | 1 | 30.76 | 255.25 | 224.50 | -10.0% | 0.0% | 0.0% | -0.4% |
| opt-350m | mean (random, ft500) | 1 | 30.76 | 265.80 | 235.04 | -8.0% | 3.8% | 3.8% | -1.0% |
| opt-350m | mean (relevance, ft500) | 1 | 30.76 | 244.33 | 213.58 | -11.0% | 3.8% | 3.8% | -6.0% |
| opt-350m | mean (tiling, ft500) | 1 | 30.76 | 756.34 | 725.59 | -22.0% | 45.6% | 45.6% | 45.1% |
| pythia-410m | control (none, ft500) | 1 | 21.48 | 377.68 | 356.21 | -21.0% | 0.0% | 0.0% | 9.0% |
| pythia-410m | mean (random, ft500) | 1 | 21.48 | 319.52 | 298.04 | -19.0% | 3.1% | 3.1% | 6.4% |
| pythia-410m | mean (relevance, ft500) | 1 | 21.48 | 367.18 | 345.70 | -19.0% | 3.1% | 3.1% | 2.2% |
| pythia-410m | mean (tiling, ft500) | 1 | 21.48 | 1725.40 | 1703.92 | -22.0% | 37.3% | 37.3% | 47.6% |
| tinyllama-1.1b | control (none, ft500) | 2 | 10.80 | 10.43±0.01 | -0.38±0.01 | -1.5%±0.7% | 100.0% | 0.0% | -0.8%±0.4% |
| tinyllama-1.1b | mean (random, ft500) | 1 | 10.80 | 85.38 | 74.58 | -25.0% | 4.0% | 4.0% | 2.0% |
| tinyllama-1.1b | mean (relevance, ft500) | 1 | 10.80 | 2667.84 | 2657.03 | -34.0% | 4.0% | 4.0% | 3.5% |
| tinyllama-1.1b | mean (tiling, ft500) | 1 | 10.80 | 1870.42 | 1859.62 | -32.0% | 44.0% | 44.0% | 45.6% |

## Example outputs

Same prompt through the model before and after compression + recovery training.

### opt-350m -- opt-350m_none_control_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** </s>= Valkyria Chronicles III =

The game is a sequel to the original Valkyria Chronicles, and it is a sequel to the original Valkyria Chronicles. The game is a
- **after:** </s>= Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

Senjō no Valkyria 3 : Unrecorded Chronic is a Japanese video game developed by Koei Tecmo and published by Koei
- **after:** </s>Senjō no Valkyria 3 : Unrecorded Chronic " " , " " " " " " " " " " " " " " " " " " " " " " " " " " " " "

### opt-350m -- opt-350m_random_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** </s>= Valkyria Chronicles III =

The game is a sequel to the original Valkyria Chronicles, and it is a sequel to the original Valkyria Chronicles. The game is a
- **after:** </s>= Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

Senjō no Valkyria 3 : Unrecorded Chronic is a Japanese video game developed by Koei Tecmo and published by Koei
- **after:** </s>Senjō no Valkyria 3 : Unrecorded Chronic ( 2013 ) ) , and the most powerful ( most powerful ) ( most powerful ) ( most powerful ) ( most powerful ) ( most powerful ) ( most powerful

### opt-350m -- opt-350m_relevance_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** </s>= Valkyria Chronicles III =

The game is a sequel to the original Valkyria Chronicles, and it is a sequel to the original Valkyria Chronicles. The game is a
- **after:** </s>= Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

Senjō no Valkyria 3 : Unrecorded Chronic is a Japanese video game developed by Koei Tecmo and published by Koei
- **after:** </s>Senjō no Valkyria 3 : Unrecorded Chronic " The " The " The " The " The " The " The " The " The " The " The " The " The " The " The " The

### opt-350m -- opt-350m_tiling_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** </s>= Valkyria Chronicles III =

The game is a sequel to the original Valkyria Chronicles, and it is a sequel to the original Valkyria Chronicles. The game is a
- **after:** </s>= Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** </s>Senjō no Valkyria 3 : Unrecorded Chronic

Senjō no Valkyria 3 : Unrecorded Chronic is a Japanese video game developed by Koei Tecmo and published by Koei
- **after:** </s>Senjō no Valkyria 3 : Unrecorded Chronic " ( " ) , and the " . The " The " ( " " " " " " . " The " " " " . " The " "

### pythia-410m -- pythia-410m_none_control_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = Valkyria Chronicles IV = Valkyria Chronicles V = Valkyria Chronicles VI = Valkyria Chronicles VII =
- **after:** = Valkyria Chronicles III = = = = = = = = = = = = = = = = = Vail ( Vail ) and Vail ) = A ( Vail )

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Unrecorded Chronicles is a Japanese manga series written and illustrated by Takeshi Obata. It was serialized in the magazine Shogak
- **after:** Senjō no Valkyria 3 : Unrecorded Chronic ( 2013 ) ) . ( 2013 ) ) . ( 2013 ) . ( 2013 ) . ( 2013 ) . ( 2013 ) . ( 2013 ) . ( 2013

### pythia-410m -- pythia-410m_random_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = Valkyria Chronicles IV = Valkyria Chronicles V = Valkyria Chronicles VI = Valkyria Chronicles VII =
- **after:** = Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Unrecorded Chronicles is a Japanese manga series written and illustrated by Takeshi Obata. It was serialized in the magazine Shogak
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicles , and the " " " , " " " , " " , " " " , " " " , " " " , " " " , "

### pythia-410m -- pythia-410m_relevance_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = Valkyria Chronicles IV = Valkyria Chronicles V = Valkyria Chronicles VI = Valkyria Chronicles VII =
- **after:** = Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Unrecorded Chronicles is a Japanese manga series written and illustrated by Takeshi Obata. It was serialized in the magazine Shogak
- **after:** Senjō no Valkyria 3 : Unrecorded Chronicators , and the " " " " " " " " " " " " " " " " " " " " " " " " " " " "

### pythia-410m -- pythia-410m_tiling_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** = Valkyria Chronicles III = Valkyria Chronicles IV = Valkyria Chronicles V = Valkyria Chronicles VI = Valkyria Chronicles VII =
- **after:** = Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** Senjō no Valkyria 3 : Unrecorded Chronicles

The Unrecorded Chronicles is a Japanese manga series written and illustrated by Takeshi Obata. It was serialized in the magazine Shogak
- **after:** Senjō no Valkyria 3 : Unrecorded Chronic and the first . The first ( the first . The first ( the first . The first ( the first . The first ( the first . The first ( the

### tinyllama-1.1b -- tinyllama-1.1b_none_control_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler 

References

External links 
 Official website 

2010 anime films
2010 Japanese films


### tinyllama-1.1b -- tinyllama-1.1b_random_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronic ( 2022 ) . 2022 . 2022 . 2022 . 2022 .

### tinyllama-1.1b -- tinyllama-1.1b_relevance_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronic = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

### tinyllama-1.1b -- tinyllama-1.1b_tiling_width2_mean_ft500_ev256

**prompt:** `= Valkyria Chronicles III =`
- **before:** <s> = Valkyria Chronicles III = Valkyria Chronicles 4 = Valkyria Chronicles 4: The Last Hope = Valkyria Chronicles 4: The
- **after:** <s> = Valkyria Chronicles III = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =

**prompt:** `Senjō no Valkyria 3 : Unrecorded Chronic`
- **before:** <s> Senjō no Valkyria 3 : Unrecorded Chronicler

2019

 Senjō no Valkyria 4 : The Last Stand 
 Senjō no Valky
- **after:** <s> Senjō no Valkyria 3 : Unrecorded Chronic                                

_3 run(s) excluded: 3 x no layers were actually collapsed._

