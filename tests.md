## Run 001: Baseline (02/12/26)

**Setup**
| Setting | Value |
| :-- | :-- |
| Model | 4 × (Conv3×3 → ReLU → MaxPool2×2), channels 16→32→64→128, then FC 32,768→128→64→4 |
| Parameters | 4,300,388 |
| Input | 3 × 256 × 256 (RGB), normalised to [-1, 1] |
| Data split | 4,480 train / 1,120 validation (stratified 80/20, seed 1). Test set not yet used |
| Loss / optimiser | CrossEntropyLoss / Adam, lr = 1e-3 |
| Batch size / epochs | 32 / 5 |
| Augmentation | None |
| Hardware | NVIDIA GTX 1660 (CUDA) |

**Sanity checks (passed):** initial loss 1.373 (expected ln 4 ≈ 1.386). Overfit a single batch of 32 to 32/32 by step 40.

**Validation results**
| Epoch | Val accuracy | Val loss |
| :-: | :-: | :-: |
| 1 | 73.8% | 0.664 |
| 2 | 78.1% | 0.551 |
| 3 | 86.8% | 0.384 |
| 4 | 89.9% | **0.312** |
| 5 | **90.2%** | 0.354 |