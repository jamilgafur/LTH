# Compression and resource savings

Perplexity is measured on the held-out evaluation corpus after recovery training (each run's `eval_source` names it); multi-seed cells are mean±std. `Δ HS acc` is the HellaSwag zero-shot accuracy change. `fwd ms saved` is measured on the same hardware per model.

| model | arm | seeds | ppl before | ppl after | Δ ppl | Δ HS acc | params saved | size saved | fwd ms saved |
|---|---|---|---|---|---|---|---|---|---|
| opt-350m | mean | 1 | 46.36 | 1.95 | -44.41 | - | 87.5% | 87.5% | 89.2% |
| opt-350m | replacement:replacements.CheapLayer | 1 | 46.37 | 2.87 | -43.50 | - | 91.0% | 91.0% | 95.5% |
| pythia-410m | mean | 1 | 23.55 | 1.47 | -22.08 | - | 52.8% | 52.8% | 69.6% |
| pythia-410m | replacement:replacements.CheapLayer | 1 | 23.57 | 1.49 | -22.08 | - | 58.5% | 58.5% | 75.3% |
| tinyllama-1.1b | mean | 1 | 18.56 | 1.68 | -16.88 | - | 72.1% | 72.1% | 70.1% |
| tinyllama-1.1b | replacement:replacements.CheapLayer | 1 | 18.56 | 3.12 | -15.45 | - | 75.7% | 75.7% | 74.4% |

## Example outputs

Same prompt through the model before and after compression + recovery training.

### opt-350m -- opt-350m_variance_tol0.25_mean

**prompt:** `The quick brown fox jumps over the lazy `
- **before:** </s>The quick brown fox jumps over the lazy ~~dog~~ cat.
I think it's the cat that's lazy.</s>
- **after:** </s>The quick brown fox jumps over the lazy . cell. time and reflected in a conductor. about three hundred degrees Celsius at higher altitudes. about three hundred degrees Celsius at higher altitudes. about three

**prompt:** `Water boils at one hundred degrees Celsi`
- **before:** </s>Water boils at one hundred degrees Celsi.

The water boils at one hundred degrees Celsi.

The water boils at one hundred degrees Celsi.

The water boils
- **after:** </s>Water boils at one hundred degrees Celsi. cell. time and reflected in a conductor. time and reflected in a conductor. about three hundred degrees Celsius at higher altitudes. time and space complexity.

### opt-350m -- opt-350m_variance_tol0.25_mean_CheapLayer

**prompt:** `The quick brown fox jumps over the lazy `
- **before:** </s>The quick brown fox jumps over the lazy ~~dog~~ cat.
I think it's the cat that's lazy.</s>
- **after:** </s>The quick brown fox jumps over the lazy . cell. angle of reflection. the world. the world. the world. the world. the world. the world. angle of reflection. angle of reflection

**prompt:** `Water boils at one hundred degrees Celsi`
- **before:** </s>Water boils at one hundred degrees Celsi.

The water boils at one hundred degrees Celsi.

The water boils at one hundred degrees Celsi.

The water boils
- **after:** </s>Water boils at one hundred degrees Celsi. cell. angle of reflection. the world. the world. the world. the world. the world. the world. angle of reflection. angle of reflection

### pythia-410m -- pythia-410m_variance_tol0.25_mean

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

### pythia-410m -- pythia-410m_variance_tol0.25_mean_CheapLayer

**prompt:** `The quick brown fox jumps over the lazy `
- **before:** The quick brown fox jumps over the lazy udders of the dog.

The dog is a good dog.

The dog is a good dog.

The dog is a good dog
- **after:** The quick brown fox jumps over the lazy . lazy dog. lazy dog. lazy dog. lazy dog. lazy dog. lazy dog. lazy dog. lazy dog. finds the lazy dog. lazy dog

**prompt:** `Water boils at one hundred degrees Celsi`
- **before:** Water boils at one hundred degrees Celsi.

The temperature of the water is about one hundred degrees Celsius.

The temperature of the water is about one hundred degrees Celsius
- **after:** Water boils at one hundred degrees Celsi is the largest and deepest ocean on Earth. their input. their input. their time and deepest ocean on Earth. their time on Earth. their time and deepest

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.25_mean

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

### tinyllama-1.1b -- tinyllama-1.1b_variance_tol0.25_mean_CheapLayer

**prompt:** `The quick brown fox jumps over the lazy `
- **before:** <s> The quick brown fox jumps over the lazy  dog.

4. The quick brown fox jumps over the lazy  dog.

5. The quick brown fox jumps over the
- **after:** <s> The quick brown fox jumps over the lazy  lazy dog. lazy dog. one orbit around the lazy dog. one orbit around the lazy dog. one orbit around the lazy dog. one orbit around the lazy

**prompt:** `Water boils at one hundred degrees Celsi`
- **before:** <s> Water boils at one hundred degrees Celsius.

2. The boiling point of water is 100 degrees Celsius.

3. The boiling point of water
- **after:** <s> Water boils at one hundred degrees Celsius at sea level. reflected in water droplets. cooler ones. cooler ones. cooler ones. one another. cooler ones. cool
