# Design decisions

Short notes on the choices I made and why.

| # | Decision | Why |
|---|---|---|
| 1 | **Removed 394 exact duplicate files** (956 → 562 images) | 41% of the files were byte-identical copies. Left in, a copy could land in train and its twin in test, inflating the score. |
| 2 | **70 / 15 / 15 stratified split, seed 42** (393 / 84 / 85) | Stratified keeps the 20/35/45% class mix in every split. A fixed seed makes it repeatable. |
| 3 | **Resized to 224×224** instead of centre crop | Most photos are wide (median 1.78:1). Centre crop cut off wings and rotors. I trained both; letterbox won on validation (macro-F1 0.767 vs 0.620). |
| 4 | **ImageNet mean/std normalisation** | Standard values; puts every channel on a similar scale so training is stable. |
| 5 | **Augmentation: flip, rotation ±15°, affine (shift/scale/shear), colour jitter** | The basic set I was asked to use. Training only, applied on the fly. |
| 6 | **Custom CNN: 5 conv blocks (32→256 filters) + global average pool + 2 FC layers** | Meets Q4. Global pooling keeps the model at 2.4M parameters instead of ~4M with a plain flatten, which matters with only 393 training images. |
| 7 | **BatchNorm + Dropout (0.5 / 0.3) + weight decay** | Small dataset, so I needed several brakes on overfitting. |
| 8 | **Class-weighted cross-entropy** (Fighter 1.68, Rotary 0.94, Transport 0.74) | Fighter has less than half the images of Transport. Weights stop the model ignoring it. |
| 9 | **AdamW, lr 1e-3, batch 32, ReduceLROnPlateau (halve after 5 flat epochs)** | Adam converges fast from scratch; halving the rate helped the loss settle (drops at epochs 26, 45, 57). |
| 10 | **Best model = highest validation macro-F1** (tie → lower val loss) | Macro-F1 treats all three classes equally, so a model can't look good by just getting Transport right. |
| 11 | **Early stopping (patience 20) + 50-epoch cap** | The best epoch was 46 and nothing improved in the next 17 epochs, so 50 is enough. |
| 12 | **Save `best_model.pt` and `last_model.pt`** | Best for inference; last (with optimiser state) for resuming. The current run was stopped by hand before `last_model.pt` was added, so only `best_model.pt` exists for it. |
| 13 | **Kept the test set untouched until the end** | Centre crop actually scored higher on test (77.6% vs 75.3%), but I chose on validation. Picking on test would make the test score meaningless. |
