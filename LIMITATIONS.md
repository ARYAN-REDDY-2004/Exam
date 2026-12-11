# Limitations

- **Small dataset.** 562 unique images, only 393 for training (78 fighters). A CNN from scratch can't learn much from that.
- **Small test set.** 85 images: one mistake moves accuracy by 1.2 points. Treat 75% as roughly 66–84%.
- **Noisy validation curve.** With 84 validation images, val accuracy jumps by 10+ points between epochs, so the "best epoch" is partly luck.
- **Some overfitting at the end.** By epoch 63 training accuracy was 91% vs 74% on validation.
- **Low-quality images.** 182 images are smaller than 224 px on the short side and get upscaled. A few are tiny (63×24 px).
- **One source.** All images seem to come from web searches. Accuracy will likely drop on CCTV, radar, satellite or night images.
- **Only three classes.** Anything else (drone, glider, bird) is still forced into one of the three classes, often with high confidence.
- **Confidence isn't calibrated.** Some errors are 90–100% confident.
- **Stopped by hand.** The final run went 63 epochs before I stopped it, so its folder has no `last_model.pt`. The code now caps at 50 and saves both. The reproducibility rerun (`outputs\experiments\reproducibility_check\`) has both, and its best model is identical.
- **The ConvNeXt result is from an earlier version of the script** (same split, but centre crop and slightly different training settings). Its checkpoint wasn't kept.
- **One seed.** I didn't repeat runs with other seeds, so I can't give error bars.
