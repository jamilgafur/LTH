# Compression and resource savings

Perplexity is measured on the **held-out** evaluation corpus after recovery training (each run's `eval_source` names it); runs that evaluated on the recovery corpus are excluded. Multi-seed cells are mean±std. `Δ HS acc` is the HellaSwag zero-shot accuracy change. `fwd ms saved` is measured on the same hardware per model.

| model | arm | seeds | ppl before | ppl after | Δ ppl | Δ HS acc | params saved | size saved | fwd ms saved |
|---|---|---|---|---|---|---|---|---|---|
| opt-350m | mean (variance, ft500) | 2 | 30.76 | 24474.75±1831.71 | 24443.99±1831.71 | -10.6% | 87.5% | 87.5% | 88.0%±1.5% |
| opt-350m | replacement:replacements.CheapLayer (variance, ft500) | 1 | 30.76 | 18898.94 | 18868.19 | - | 91.0% | 91.0% | 94.2% |
| pythia-410m | mean (variance, ft500) | 1 | 21.48 | 36333.73 | 36312.25 | - | 52.8% | 52.8% | 63.4% |
| pythia-410m | replacement:replacements.CheapLayer (variance, ft500) | 1 | 21.48 | 347590.88 | 347569.41 | - | 58.5% | 58.5% | 72.1% |
| tinyllama-1.1b | mean (variance, ft500) | 1 | 10.80 | 142050.71 | 142039.91 | - | 72.1% | 72.1% | 75.7% |
| tinyllama-1.1b | replacement:replacements.CheapLayer (variance, ft500) | 1 | 10.80 | 54931.88 | 54921.07 | - | 75.7% | 75.7% | 78.1% |

## Example outputs

Same prompt through the model before and after compression + recovery training.

### opt-350m -- opt-350m_variance_tol0.25_mean_CheapLayer_ft500_ev256

**prompt:** `The quick brown fox jumps over the lazy `
- **before:** </s>The quick brown fox jumps over the lazy ~~dog~~ cat.
I think it's the cat that's lazy.</s>
- **after:** </s>The quick brown fox jumps over the lazy . the world. the world. the world. the world. the world. the world. the world. the world. the world. the world. the

**prompt:** `Water boils at one hundred degrees Celsi`
- **before:** </s>Water boils at one hundred degrees Celsi.

The water boils at one hundred degrees Celsi.

The water boils at one hundred degrees Celsi.

The water boils
- **after:** </s>Water boils at one hundred degrees Celsi. the world. the world. the world. the world. the world. the world. the world. the world. the world. the world. the

### opt-350m -- opt-350m_variance_tol0.25_mean_ft500_ev256

**prompt:** `The quick brown fox jumps over the lazy `
- **before:** </s>The quick brown fox jumps over the lazy ~~dog~~ cat.
I think it's the cat that's lazy.</s>
- **after:** </s>The quick brown fox jumps over the lazy . cell. time and reflected in a conductor. about three hundred million meters per second. about three hundred degrees Celsius at higher altitudes. time and space complexity

**prompt:** `Water boils at one hundred degrees Celsi`
- **before:** </s>Water boils at one hundred degrees Celsi.

The water boils at one hundred degrees Celsi.

The water boils at one hundred degrees Celsi.

The water boils
- **after:** </s>Water boils at one hundred degrees Celsi. Earth. time and reflected in contact. time and reflected in contact. time and reflected in contact. about three hundred degrees Celsius at higher altitudes. time

### pythia-410m -- pythia-410m_variance_tol0.25_mean_CheapLayer_ft500_ev256

**prompt:** `The quick brown fox jumps over the lazy `
- **before:** The quick brown fox jumps over the lazy udders of the dog.

The dog is a good dog.

The dog is a good dog.

The dog is a good dog
- **after:** The quick brown fox jumps over the lazy  reflected in water droplets. reflected in water droplets. reflected in water droplets. reflected in water droplets. reflected in water droplets. reflected in water droplets. refle…

**prompt:** `Water boils at one hundred degrees Celsi`
- **before:** Water boils at one hundred degrees Celsi.

The temperature of the water boils at one hundred degrees Celsi.

The temperature of the water boils at one hundred degrees C
- **after:** Water boils at one hundred degrees Celsielsius at sea level. reflected in water droplets per second. reflected in water droplets per second. reflected in water droplets per second. reflected in water droplets per

### pythia-410m -- pythia-410m_variance_tol0.25_mean_ft500_ev256

**prompt:** `The quick brown fox jumps over the lazy `
- **before:** The quick brown fox jumps over the lazy udders of the dog.

The dog is a good dog.

The dog is a good dog.

The dog is a good dog
- **after:** The quick brown fox jumps over the lazy  the world largest coral reef system. the world largest coral reef system. the world largest coral reef system. the world largest coral reef system. the world largest coral

**prompt:** `Water boils at one hundred degrees Celsi`
- **before:** Water boils at one hundred degrees Celsi.

The temperature of the water boils at one hundred degrees Celsi.

The temperature of the water boils at one hundred degrees C
- **after:** Water boils at one hundred degrees Celsielsius at sea level. world largest coral reef system. the world largest coral reef system. the world largest coral reef system. the world largest coral reef system

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.25_mean_CheapLayer_ft500_ev256

**prompt:** `The quick brown fox jumps over the lazy `
- **before:** <s> The quick brown fox jumps over the lazy  dog.

4. The quick brown fox jumps over the lazy  dog.

5. The quick brown fox jumps over the
- **after:** <s> The quick brown fox jumps over the lazy  sea level. sea level. sea level. sea level. sea level. sea level. reflected in water decreases at higher altitudes. reflected in water dro

**prompt:** `Water boils at one hundred degrees Celsi`
- **before:** <s> Water boils at one hundred degrees Celsius.

2. The boiling point of water is 100 degrees Celsius.

3. The boiling point of water
- **after:** <s> Water boils at one hundred degrees Celsius at sea level. sea level. sea level. sea level. sea level. sea level. sea level. sea level. sea level. sea level.

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.25_mean_ft500_ev256

**prompt:** `The quick brown fox jumps over the lazy `
- **before:** <s> The quick brown fox jumps over the lazy  dog.

4. The quick brown fox jumps over the lazy  dog.

5. The quick brown fox jumps over the
- **after:** <s> The quick brown fox jumps over the lazy  dog. the relative motion of two surfaces in contact.. the relative motion of two surfaces in contact.. the relative motion of two surfaces in contact..

**prompt:** `Water boils at one hundred degrees Celsi`
- **before:** <s> Water boils at one hundred degrees Celsius.

2. The boiling point of water is 100 degrees Celsius.

3. The boiling point of water
- **after:** <s> Water boils at one hundred degrees Celsius at sea level... Earth.. the Sahara is the largest hot desert in the world.. the largest hot desert in the world..
