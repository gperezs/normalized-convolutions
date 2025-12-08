## Normalized Convolutions

PyTorch implementation of [Normalize Filters! Classical Wisdom for Deep Vision](https://arxiv.org/abs/2506.04401). This method enfornces weight normalization by separating the positive and negative weights, improving robustness to atmospheric transformations.

The core logic is implemented as `SuperConv2d` in `nconv.py`, and a utility function `replace_comv` is provided to automatically convert all convolutions in a PyTorch model.

## Basic Usage

Below is and example using a standard PyTorch ResNet-24 model and converting all `Conv2d` layers to normalized convolutions:
```
import torch
from torchvision import models
from nconv import replace_conv

# Load any torchvision model
model = models.resnet34(pretrained=False)

# Replace all Conv2d layers with Normalized Convolutions
model = replace_conv(model)

# Forward pass as usual
x = torch.randn(1, 3, 224, 224)
out = model(x)
```
You can apply `replace_conv(model)` to any module containing `nn.Conv2d`.

## Cite

If you find this code useful in your research, please consider citing:
```
@inproceedings{perez2025normalize,
    title={Normalize Filters! Classical Wisdom for Deep Vision},
    author={Gustavo Perez and Stella X. Yu},
    booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
    year={2025},
    url={https://openreview.net/forum?id=w15atmg0uX}
}
```

## Acknowledgements

This project was supported, in part, by NSF 2215542, NSF 2313151, and Bosch gift funds to S. Yu at UC Berkeley and the University of Michigan.
