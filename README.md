# AriseNet

Official PyTorch model implementation of **AriseNet: Adaptive Reliability and Inter-Scale Exchange Network for Small-Target Visible-to-Infrared Image Translation**.

## Architecture & Paper Alignment

All modules and loss functions correspond directly to Section III of the paper:

| Paper Component | File | Class / Function |
| :--- | :--- | :--- |
| **AriseNet** (Full Generator, 10.84 M params) | `arisenet/models/arisenet.py` | `AriseNet` |
| **DFE** (Dual-Branch Feature Extraction, Eq. 1) | `arisenet/models/dfe.py` | `DualBranchFeatureExtraction`, `StructureEncoder` |
| **CSDR** (Cross-Scale Detail Routing) | `arisenet/models/csdr.py` | `CrossScaleDetailRouting` |
| **SARU** (Scale-Anchored Residual Update, Eq. 2–4) | `arisenet/models/csdr.py` | `ScaleAnchoredResidualUpdate` |
| **PDER** (Pixel-wise Dual-Estimate Reconstruction, Eq. 5–7) | `arisenet/models/pder.py` | `PixelwiseDualEstimateReconstruction`, `pder_fuse` |
| **Reliability Ranking Constraint** ($\mathcal{L}_{\text{rank}}$, Eq. 8) | `arisenet/losses/pder_rank.py` | `ReliabilityRankingLoss` |
| **VCRS Loss** ($\mathcal{L}_{\text{VCRS}}$, Eq. 9–12) | `arisenet/losses/vcrs.py` | `VCRSLoss` |
| **Multi-Scale Conditional Discriminator** | `arisenet/models/discriminator.py` | `MultiScalePatchDiscriminator` |

## Repository Structure

```text
AriseNet/
├── arisenet/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── arisenet.py       # AriseNet generator (DFE -> CSDR -> Decoder -> PDER)
│   │   ├── dfe.py            # Dual-Branch Feature Extraction (DFE) & StructureEncoder
│   │   ├── csdr.py           # Cross-Scale Detail Routing (CSDR) & SARU
│   │   ├── pder.py           # Pixel-wise Dual-Estimate Reconstruction (PDER)
│   │   ├── blocks.py         # Shared blocks (ConvNormAct, ResidualBlock, WindowAttentionBlock)
│   │   └── discriminator.py  # Multi-scale PatchGAN conditional discriminator
│   └── losses/
│       ├── __init__.py
│       ├── vcrs.py           # Visibility-Conditioned Relative Structure (VCRS) loss
│       └── pder_rank.py      # PDER reliability ranking constraint (L_rank)
├── requirements.txt
├── LICENSE
└── README.md
```

## Quick Usage

```python
import torch
from arisenet import AriseNet, ReliabilityRankingLoss, VCRSLoss

model = AriseNet(base_channels=64, window_size=8, saru_rounds=3)

# Forward pass (visible RGB tensor in [-1, 1], shape [B, 3, H, W])
visible = torch.randn(1, 3, 480, 480)
fake_ir, aux = model(visible, return_aux=True)

# Default loss weights in Eq. (13): lambda_rank = 0.5, lambda_vcrs = 0.1
rank_loss_fn = ReliabilityRankingLoss(margin=0.1)
vcrs_loss_fn = VCRSLoss()
```

## Citation

```bibtex
@article{arisenet2026,
  title   = {AriseNet: Adaptive Reliability and Inter-Scale Exchange Network for Small-Target Visible-to-Infrared Image Translation},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
