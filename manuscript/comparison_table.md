# Compression and resource savings

Perplexity is measured on the calibration corpus after recovery training; deltas mix recovery with corpus training (see study notes). `fwd ms saved` is measured once per model on the same hardware.

| study | model | arm | ppl before | ppl after | Δ ppl | params before | params after | params saved | size saved | fwd ms saved |
|---|---|---|---|---|---|---|---|---|---|---|
| llm_ablation | olmoe-1b-7b | experts:keep0.5 | 20.40 | 1.53 | -18.87 | 6,919,161,856 | 3,696,887,808 | 46.6% | 46.6% | - |
| llm_ablation | olmoe-1b-7b | layers:collapse2 | 20.42 | 31.98 | 11.56 | 6,919,161,856 | 6,080,022,528 | 12.1% | 12.1% | - |
| llm_ablation | qwen1.5-moe | experts:keep0.5 | 13.79 | 2.89 | -10.90 | 14,315,784,192 | 8,085,768,192 | 43.5% | 43.5% | - |
| llm_ablation | qwen1.5-moe | layers:collapse2 | 13.79 | 2.45 | -11.35 | 14,315,784,192 | 13,174,663,168 | 8.0% | 8.0% | - |
| llm_collapse | opt-350m | mean | 46.36 | 1.95 | -44.41 | 331,196,416 | 41,483,264 | 87.5% | 87.5% | 89.2% |
| llm_collapse | opt-350m | replacement:replacements.CheapLayer | 46.37 | 2.87 | -43.50 | 331,196,416 | 29,938,688 | 91.0% | 91.0% | 95.5% |
| llm_collapse | pythia-410m | mean | 23.55 | 1.47 | -22.08 | 405,334,016 | 191,198,208 | 52.8% | 52.8% | 69.6% |
| llm_collapse | pythia-410m | replacement:replacements.CheapLayer | 23.57 | 1.49 | -22.08 | 405,334,016 | 168,109,056 | 58.5% | 58.5% | 75.3% |
| llm_collapse | tinyllama-1.1b | mean | 18.56 | 1.68 | -16.88 | 1,100,048,384 | 307,251,200 | 72.1% | 72.1% | 70.1% |
| llm_collapse | tinyllama-1.1b | replacement:replacements.CheapLayer | 18.56 | 3.12 | -15.45 | 1,100,048,384 | 267,407,360 | 75.7% | 75.7% | 74.4% |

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

### olmoe-1b-7b -- olmoe-1b-7b_domains_experts_keep0.5

**prompt:** `Solve for x: 3x + 7 = 22. Show the steps.`
- **before:** Solve for x: 3x + 7 = 22. Show the steps.

To solve this equation, we need to isolate the variable x.

First, we can subtract 7 from both sides of the equation to get rid
- **after:** Solve for x: 3x + 7 = 22. Show the steps. 22. 22. 22. 22. 22. 22. 22. 22. 22. 22. 22. 22. 22. 22. 22. 22.

**prompt:** `What is the derivative of x^3 * sin(x)?`
- **before:** What is the derivative of x^3 * sin(x)?

To find the derivative of a product of functions, we use the product rule for differentiation.

The derivative of x^3 is 3x^
- **after:** What is the derivative of x^3 * sin(x)?^((^^^3 * sin(x)?x)?^^^3 * sin(x)?x)?^x +xx + /

**prompt:** `A triangle has sides 5, 12 and 13. What is its area?`
- **before:** A triangle has sides 5, 12 and 13. What is its area?

[asy]
pair A,B,C;
A = (0,0);
B = (5,0);
C =
- **after:** A triangle has sides 5, 12 and 13. What is its area? What is its area? What is its area? What is its area? What is its area? What is its area? What is its area? What is

### olmoe-1b-7b -- olmoe-1b-7b_domains_layers_collapse2

**prompt:** `Solve for x: 3x + 7 = 22. Show the steps.`
- **before:** Solve for x: 3x + 7 = 22. Show the steps.

To solve this equation, we need to isolate the variable x.

First, we can subtract 7 from both sides of the equation to get rid
- **after:** Solve for x: 3x + 7 = 22. Show the steps.

































**prompt:** `What is the derivative of x^3 * sin(x)?`
- **before:** What is the derivative of x^3 * sin(x)?

To find the derivative of a product of functions, we use the product rule for differentiation.

The derivative of x^3 is 3x^
- **after:** What is the derivative of x^3 * sin(x)?

































**prompt:** `A triangle has sides 5, 12 and 13. What is its area?`
- **before:** A triangle has sides 5, 12 and 13. What is its area?

[asy]
pair A,B,C;
A = (0,0);
B = (5,0);
C =
- **after:** A triangle has sides 5, 12 and 13. What is its area?



  1. The area of the triangle is the base. The base. The triangle has sides. The base is the area. The triangle

### qwen1.5-moe -- qwen1.5-moe_domains_experts_keep0.5

**prompt:** `Solve for x: 3x + 7 = 22. Show the steps.`
- **before:** Solve for x: 3x + 7 = 22. Show the steps. To solve for x, we need to isolate x on one side of the equation. Here's how you can do it step by step:

Given the equation:

- **after:** Solve for x: 3x + 7 = 22. Show the steps. To solve the equation, follow these steps:

1. Write the equation. This is already given as part of the problem.
2. Identify the variables. In

**prompt:** `What is the derivative of x^3 * sin(x)?`
- **before:** What is the derivative of x^3 * sin(x)? Let's denote f(x) = x^3 * sin(x). To find the derivative of f(x), we can use the product rule, which states that
- **after:** What is the derivative of x^3 * sin(x)? A. 0 B. x/xd * sin(x) + x^2 * cos(x) C. x^3 * sin(x) D.

**prompt:** `A triangle has sides 5, 12 and 13. What is its area?`
- **before:** A triangle has sides 5, 12 and 13. What is its area? Let's write a Python program to solve it.
import math
# calculate the area of the triangle using Heron's formula
a, b, c =
- **after:** A triangle has sides 5, 12 and 13. What is its area? (The field of the triangle is measured by the length of the corresponding triangle.) Let "t" be a triangle with a given base. Let "p"

### qwen1.5-moe -- qwen1.5-moe_domains_layers_collapse2

**prompt:** `Solve for x: 3x + 7 = 22. Show the steps.`
- **before:** Solve for x: 3x + 7 = 22. Show the steps. To solve for x, we need to isolate x on one side of the equation. Here's how you can do it step by step:

Given the equation:

- **after:** Solve for x: 3x + 7 = 22. Show the steps. To solve the equation 3x + 7 = 22, follow these steps:

1. Subtract 7 from both sides:
   3x

**prompt:** `What is the derivative of x^3 * sin(x)?`
- **before:** What is the derivative of x^3 * sin(x)? Let's denote f(x) = x^3 * sin(x). To find the derivative of f(x), we can use the product rule, which states that
- **after:** What is the derivative of x^3 * sin(x)? x^3 * (x^2/2) or (x^3 * sin(x))'? The derivative of x^3 * sin(x) is

**prompt:** `A triangle has sides 5, 12 and 13. What is its area?`
- **before:** A triangle has sides 5, 12 and 13. What is its area? Let's write a Python program to solve it.
import math
# calculate the area of the triangle using Heron's formula
a, b, c =
- **after:** A triangle has sides 5, 12 and 13. What is its area? (Assume the area formula for a triangle is 0.5 * base * height)<|endoftext|>
