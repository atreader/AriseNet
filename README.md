# AriseNet

Official PyTorch implementation of **AriseNet: Adaptive Reliability and Inter-Scale Exchange Network for Small-Target Visible-to-Infrared Image Translation**.

## Usage

```python
import torch
from arisenet import AriseNet

model = AriseNet()
ckpt = torch.load("aviid_best_val.pt", map_location="cpu")
model.load_state_dict(ckpt["generator"])
model.eval()

visible = torch.randn(1, 3, 480, 480)  # RGB in [-1, 1]
fake_ir = model(visible)
```

Pretrained weights: [Releases](https://github.com/atreader/AriseNet/releases).
