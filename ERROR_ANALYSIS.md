# Error analysis (custom CNN, test set)

**75.3% accuracy — 64 of 85 correct, 21 wrong.** Picture of every mistake:
`outputs/custom_cnn/misclassified_test_images.png`

## Where the errors are

| True ↓ / Predicted → | Fighter | Rotary Wings | Transport |
|---|---|---|---|
| **Fighter** (17) | **10** | 2 | 5 |
| **Rotary Wings** (30) | 4 | **22** | 4 |
| **Transport** (38) | 6 | 0 | **32** |

- **Fighter is the weak class.** Recall 59% (7 of 17 missed) and precision 50% (only 10 of 20 "fighter" predictions were right).
- **Fighter ↔ Transport is the main confusion**: 11 of the 21 errors.
- Rotary Wings has the best precision (0.92). When the model says "helicopter" it's usually right.

## Patterns I saw in the wrong images

1. **Transports shot from below against the sky** (img 135, 329, 363, 266) → called Fighter. From underneath, a swept-wing jet's outline looks like a fighter.
2. **Fighters seen head-on or nose-down** (img 178, 50, 67, 69) → called Transport. The model can't see the delta wing from the front.
3. **Small or distant helicopters** (img 123, 5.png) → called Transport. The rotor is a thin line at this size.
4. **Unusual paint or busy scenes**: tiger-striped fighter (img 158, 100% sure it was a helicopter), people and a second aircraft in the frame (img 111, 178).
5. **Over-confident mistakes**: 6 errors were 80%+ confident, so confidence alone can't flag them.

## What would fix most of it

- Pretrained features (ConvNeXt got 98.8% on the same test split).
- More fighter photos, especially head-on and from below.
- Bigger input size to help with small, distant aircraft.
