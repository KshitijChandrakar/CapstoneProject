# Project brief for the mentor meeting — in plain words

Everything we have built, what the numbers mean, and what to decide next.

---

## 1. What problem are we solving?

A telescope photographs the same galaxy through different coloured filters.
Each filter lets through one range of light. The Subaru telescope uses five:

| Filter | Colour of light | Wavelength |
|---|---|---|
| g | blue | 4754 Å |
| r | green-red | 6175 Å |
| i | deep red | 7711 Å |
| z | very deep red | 8898 Å |
| **y** | **near-infrared** | **9762 Å** |

Sometimes a field is photographed in some filters but not others. **Our job: if
we have the g, r, i and z pictures of a galaxy, can we predict what the y
picture looks like?**

Each galaxy is a small 64×64 pixel image in each filter. So the input is four
images and the output is one image we have to invent.

**One thing matters a lot:** y is the *reddest* filter. It sits beyond all four
inputs. So we are not filling a gap in the middle — we are guessing what
happens *past the edge* of what we can see. In maths terms that is
**extrapolation** (guessing outside your data), which is always harder than
**interpolation** (guessing between two things you know).

## 2. What data do we have?

The GalaxiesML dataset — real Subaru telescope images with confirmed distances.
We only use nearby galaxies (redshift below 0.4; see terminology below).

| Split | Galaxies | What it is for |
|---|---|---|
| Train | 84,911 | the model learns from these |
| Validation | 17,146 | we check progress on these while training |
| Test | 17,072 | **final score, only used at the end** |

The three groups never overlap. This matters: if a model saw the test galaxies
during training, its score would be a memory test, not a prediction test.

---

## 3. The words you will need in the meeting

### Redshift (written z)
The universe is expanding, so distant galaxies move away from us, and their
light gets stretched to redder wavelengths. **Redshift measures that stretch.**
Bigger redshift = further away = more stretched. Our galaxies have redshift
between 0 and 0.4, which is "nearby" in astronomy terms.

Why we care: because the light is stretched, each filter is looking at a
*different part* of the galaxy's true spectrum depending on how far away it is.

### The five accuracy numbers

| Term | What it means in plain words | Good direction |
|---|---|---|
| **MAE** | Mean Absolute Error. Average mistake per pixel. Take the predicted brightness of a pixel, subtract the true brightness, ignore the minus sign, average over all pixels. | **lower** |
| **PSNR** | Peak Signal-to-Noise Ratio, in decibels (dB) like sound. Measures how clean the picture is versus how much error noise is in it. | **higher** |
| **SSIM** | Structural Similarity. Does the predicted picture *look* like the real one — same shapes, same patterns? 1.0 means identical. | **higher** |
| **σ(mag)** | Error in brightness, measured in *magnitudes* — the unit astronomers actually use. This is the number an astronomer cares about most. | **lower** |
| **Outlier %** | Percentage of galaxies we got *badly* wrong (off by more than 0.5 magnitudes). Catches disasters that averages hide. | **lower** |

**Why we report all five:** a model can win one and lose another. B1 beats B0
on average but gets *more* disasters. Reporting only the average would hide
that.

### Magnitude
Astronomers measure brightness in "magnitudes". Two odd things about it:
backwards (smaller number = brighter), and each step of 1 magnitude means about
2.5× the brightness. An error of 0.01 magnitudes is very good; 0.05 is okay;
0.5 is a disaster.

### Parameters
The numbers inside a model that it adjusts while learning. A model with 5
parameters has 5 knobs to turn. One with 2 million has 2 million knobs. **More
knobs = more flexible, but also more likely to just memorise.**

### Seeds and the ± sign
Training uses random starting values. A "seed" fixes that randomness so a run
can be repeated. We train **every model three times** with three different
seeds (42, 123, 2026) and report the average plus a ± spread.

**Why this matters:** if model A scores 0.274 and model B scores 0.280, is A
really better? Only if the gap is bigger than the random wobble. Our ± values
are around 0.0005, and the gaps are much bigger — so the differences are real,
not luck.

### PSF (point spread function)
A telescope cannot make a perfectly sharp picture. A single star comes out as a
small fuzzy blob, not a dot. The size of that blob is the PSF. **Different
filters have differently sized blobs.** This turns out to be central to our
whole result.

---

## 4. The models, in order of size

We built a *ladder* — from the simplest possible model to a large one — so we
can see exactly what each extra bit of complexity buys.

### B0 — "Copy-z" · 0 parameters
Take the z picture. Multiply every pixel by one fixed number (1.179). Call that
the y picture.

Why it works at all: z and y are neighbours in wavelength (only 9% apart), so
they look very similar.

**Why we built it:** to have a floor. Any real model must beat this.

> We also found a mistake in the project spec here. It said to multiply by
> `10^(−0.4 × colour)`. The correct sign is **plus**. We checked against the
> actual images: plus gives 1.179 (error 0.013), minus gives 0.848 (error
> 0.317). The spec was wrong and we fixed it.

### B1 — "Linear" · 5 parameters
Instead of only z, use all four input pictures. For every pixel, take a
weighted mix: `y = a×g + b×r + c×i + d×z + e`. Five numbers, the same mix
everywhere in the image.

**What it tests:** is the answer just a colour mix?

**What we learned from its weights:** z matters most (weight +0.55), then i
(+0.37), then r (+0.24), and g is *negative* (−0.15). Negative means blue light
gets *subtracted* — it acts as a colour correction.

> Careful claim: we only say **"z dominates"**. The spec also predicted the
> exact order z > i > r > g. We found r and i are too close to call — they swap
> places depending on how you measure. So we do not claim the full order.

### B2 — "U-Net" · 1,928,705 parameters
A proper deep learning model. A U-Net looks at a pixel *and its neighbours*, at
several zoom levels, so it can learn shapes and textures rather than just
colour.

**What it tests:** how much does looking at the surroundings help?

### B3 — "U-Net + extras" · 1,975,778 parameters
B2 plus two additions:
1. **It is told each galaxy's redshift** (via a technique called FiLM).
2. **It outputs an error bar** — for every pixel it says "here is my guess, and
   here is how confident I am."

**Why it exists:** this is the **capacity-matched control**. Our physics models
need something fair to beat. If a small clever model beats a *weak* model that
proves nothing; beating a model of the *same size* with redshift and error bars
proves something. B3 is within 2.4% of B2's size on purpose.

### P1 — "PSF model" · 7 parameters ⭐
This is our best idea, so follow this one carefully.

We measured something first: **the y filter's fuzzy blob is bigger than z's.**
Measured in every redshift bin, always bigger, by 0.05 to 0.40 pixels.

Here is the key insight: **you cannot make a picture blurrier by multiplying
pixels.** Brighten a star, dim it, scale it — it stays exactly as sharp. The
only way to make something blurrier is to *blur* it (mathematically, a
convolution). So B0 and B1 could never produce y correctly, no matter how good
their numbers were. They were limited by **physics, not by parameter count**.

So P1 does two things:
1. Mix the four colours (5 numbers — same as B1)
2. **Blur the result by the amount we measured** (2 numbers)

Seven parameters total.

### P2 — "SED model" · 4 parameters
A galaxy's light across wavelength forms a smooth curve, called its spectrum or
SED. Our four filters are four points on that curve. So: fit a smooth curve
through the four points, then read off its value at 9762 Å.

**What makes this different from B1:** B1 does not know the filters have an
order. You could shuffle g, r, i, z and B1 would score exactly the same. P2
*breaks* if you shuffle them, because the wavelengths are in its maths. It
genuinely knows which filter is which colour.

### M1 — "Catalogue model" · 16,001 parameters · no images at all
Besides pictures, the dataset has a *catalogue*: 59 measured numbers per galaxy
(brightness in each filter, size, shape, how round it is, redshift…).

M1 is a small neural network that reads **only those 59 numbers and never sees
a single pixel**, then predicts the y brightness.

**Why we built it:** to find out how much the *pictures* are really worth. If
numbers alone do as well as images, the pictures were not adding much.

> We had to be very careful here. The catalogue also contains things like "the
> y filter's measured size" — but those were measured *from the y image*, the
> very thing we are predicting. Using them would be copying the answer. We
> removed every y-related column, plus sky position (a model could otherwise
> memorise patches of sky). Five automated tests check this can never slip in.

---

## 5. The results table

Test set, 17,072 galaxies, average of three seeds.

| Model | Params | MAE ↓ | PSNR ↑ | SSIM ↑ | σ(mag) ↓ | Outlier % ↓ |
|---|---|---|---|---|---|---|
| B0 Copy-z | 0 | 0.3505 | 37.431 | 0.8694 | 0.0431 | 0.504 |
| P2 SED | 4 | 0.3279 | 37.973 | 0.8792 | 0.0428 | 1.125 |
| B1 Linear | 5 | 0.3276 | 37.991 | 0.8785 | 0.0423 | 1.217 |
| **P1 PSF** | **7** | **0.3113** | **38.488** | **0.8851** | **0.0362** | 1.077 |
| B2 U-Net | 1,928,705 | **0.2744** | **40.411** | **0.8917** | 0.0164 | **0.264** |
| B3 U-Net+extras | 1,975,778 | 0.2803 | 39.867 | 0.8913 | **0.0143** | 0.287 |
| M1 catalogue only | 16,001 | — | — | — | 0.0391 | 0.377 |

(M1 predicts only a brightness number, not a picture, so the picture-based
columns do not apply to it.)

### How to read it, row by row

**B0 → B1:** 0.3505 → 0.3276. Five parameters buy **6.5%**. Mixing four colours
beats copying one. But notice the outlier column *got worse* (0.504% → 1.217%).
B1 is better on average and worse on disasters. We say both.

**P2 (4 parameters) ≈ B1 (5 parameters).** Essentially a tie. Explained below —
and it is one of our most interesting findings.

**B1 → P1:** 0.3276 → 0.3113. **5% better**, with only two extra numbers, both
blur widths. Best score of any small model, and it also fixes part of B1's
outlier problem.

**P1 → B2:** 0.3113 → 0.2744. A further **11.9%** — but it costs **1.9 million
parameters**. Big gain, enormous price.

**B2 vs B3:** B2 wins on picture quality (MAE, PSNR); B3 wins on brightness
accuracy (σ(mag) 0.0143 vs 0.0164). **Not a tie and not noise** — the three
seeds' ranges do not overlap at all. It is a genuine trade-off: B3 gives up a
little picture sharpness to get better photometry *plus* error bars.

**M1:** 0.0391 brightness error **without ever seeing an image** — better than
B0 (0.0431) and B1 (0.0423), which do see images. But B2 is 2.4× better still.
So the pictures *do* carry real extra information, and now we know roughly how
much.

### The efficiency column — the heart of the argument

| Step | Improvement | Parameters added |
|---|---|---|
| B0 → B1 | 6.5% | 5 |
| B1 → B2 | 16.2% | 1,928,700 |

Per parameter, **the U-Net is about 166,000× less efficient**. When efficiency
collapses like that, it usually means the model is no longer discovering a new
mechanism — it is just grinding down leftover error. **That is our main
argument for physics-based models over simply building something bigger.**

---

## 6. The three findings to tell your mentor

### Finding 1 — A measured number beats a learned one ⭐

P1's blur width starts at the value we measured, but training is free to change
it. So we ran it both ways:

| | Trainable params | MAE |
|---|---|---|
| B1 (learned linear) | 5 | 0.3276 |
| P1, blur **learned** | 7 | 0.3113 |
| P1, blur **frozen at the measured value** | **5** | 0.3118 |

Freezing it — removing *all* freedom — costs **0.15%**. Almost nothing.

**So at exactly the same number of parameters as B1, P1 is 5% better, purely
because one number came from a measurement instead of being learned.**

Even better: where the model *was* free to adjust, it landed on nearly the same
answer we measured independently.

| | Value |
|---|---|
| Measured by cross-correlating images | 0.8675 pixels |
| Found by the model via training | 0.8178, 0.8206, 0.8222 pixels |

Two completely different methods, agreeing within 6%, with a wobble of only
0.004 across seeds. **This is the strongest result in the project.**

### Finding 2 — P2 ties B1, and tells us why

P2 did not beat B1. But because its parts have physical meaning, we can ask it
*what it decided*. It reported:

- keep the flat part of the spectrum (×1.01)
- **halve the slope** (×0.54)
- **throw away the curve** (×0.05)

Meaning: continuing the spectrum's curve past the last filter *overshoots*. And
once you flatten it like that, P2 becomes a straight-line mix of the four
bands — **which is exactly what B1 is.** So P2 landed on B1's score because it
discovered that the colour information is already fully used up by a simple
linear mix.

**A negative result that explains itself.** A U-Net cannot be asked this
question at all.

### Finding 3 — The leftover error is spatial, not colour

Three separate pieces of evidence all point the same way:

1. Our colour analysis said a linear mix exhausts the colour information → P2
   proved it by converging to exactly that.
2. Our blur measurement said y is fuzzier than z → P1 proved it by recovering
   5% from one measured width.
3. Adding a small blur-and-shape correction to P2 (737 parameters) gained 8.7%
   — more than P1's whole improvement.

**Conclusion: what is left to fix is about shape and sharpness, not colour.**

### One honest negative

Telling B3 the redshift (the FiLM part) **did almost nothing** — it changed
predictions by about 1%, consistently across all three seeds. This is awkward,
because our own analysis showed redshift *does* matter (emission lines moving
between filters, measured with confidence intervals). So the information is
real, but this way of feeding it to the network did not use it. We report this
openly.

---

## 7. How we keep ourselves honest

Worth mentioning — mentors ask:

- **Every model uses identical data, identical splits, identical scoring code.**
  Only the model changes, so comparisons are fair.
- **Three seeds for every trained model**, with the spread reported.
- **227 automated tests.** They check things you cannot eyeball — for example,
  that the y band never leaks into the inputs, that masked pixels contribute
  nothing, and that error bars are honest.
- **We reproduced our own earlier results bitwise** on a different computer
  after re-preparing the data from scratch. Same numbers to the last digit.
- **We report things that make us look worse**: B1's outlier problem, the band
  ordering we cannot claim, FiLM not working, P2 not winning.

---

## 8. What to discuss with the mentor

**Done:** data pipeline · B0 · B1 · B2 · B3 · P1 · P2 · M1 · three measurement
studies · metadata quality check · extended abstract. All on GitHub.

**The one item left from the coursework:** a pretrained ImageNet Vision
Transformer (ViT).

Three ways to do it, and this is the main decision for the meeting:

| Option | Time | What it tells us |
|---|---|---|
| A. Frozen — use the pretrained model as a fixed feature extractor | ~2–3 hours | Do features learned on ordinary photos transfer to space images? |
| B. Fine-tune a small ViT at our image size | ~1 day | Can a ViT beat the U-Net here? |
| C. Fine-tune at the full 224×224 size it was designed for | ~5 days | Same, done properly |

**Our suggestion: start with A.** Cheap, and it asks the sharper scientific
question. ImageNet is photos of cats, cars and furniture; galaxy cutouts look
nothing like them, so whether those features transfer is genuinely interesting
either way.

**Other questions worth raising:**

1. **Should we widen the redshift range?** Right now we use z < 0.4, where the
   blur difference is small (0.05–0.10 px). At higher redshift we measured it
   reaching 0.40 px — **four times larger**. P1 should do much better there.
   This may be the highest-value next experiment, bigger than the ViT.
2. **Should we combine P1 and B2?** Give the U-Net the measured blur instead of
   making it learn one. Nobody has tried that yet.
3. **Is the trade-off between B2 and B3 the right one for astronomers?** B3 is
   better at brightness and gives error bars; B2 is better at picture quality.
   Which matters more for real survey work?
