import torch
import torch.nn as nn
import torch.nn.functional as F

def replace_conv(module):
    '''
    Function to replace vanilla conv layers on PyTorch ResNets with normalized convolutions
    '''
    if isinstance(module, nn.Conv2d):
        return SuperConv2d(module.in_channels, module.out_channels, module.kernel_size,
                              stride=module.stride, padding=module.padding, bias=module.bias)
    elif isinstance(module, nn.Sequential):
        new_module = nn.Sequential()
        for child in module.children():
            new_module.add_module(str(len(new_module)), replace_conv2d(child))
        return new_module
    elif isinstance(module, nn.Module):
        for name, child in module.named_children():
            setattr(module, name, replace_conv2d(child))
        return module


class SuperConv2d(nn.Module):
    '''
    Normalized convolutions
    '''
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False, eps=1e-6):
        super(SuperConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.conv = nn.Conv2d(self.in_channels, self.out_channels, kernel_size, self.stride, padding, bias=bias)
        self.w = nn.Parameter(torch.ones(self.out_channels))  # learnable scale parameter
        self.b = nn.Parameter(torch.zeros(self.out_channels))  # learnable bias parameter
        self.eps = eps

    def forward(self, x):
        # Get weights
        weights = self.conv.weight

        # Separate positive and negative weights
        pos_weights = torch.relu(weights)  # positive weights
        neg_weights = torch.relu(-weights)  # negative weights

        # Normalize positive weights to sum 1
        pos_weights = pos_weights / (pos_weights.sum((1, 2, 3), keepdim=True) + self.eps) 

        # Normalize negative weights to sum -1
        neg_weights = -neg_weights / (neg_weights.sum((1, 2, 3), keepdim=True) + self.eps) 

        # Combine positive and negative weights
        combined_weights = pos_weights + neg_weights

        # To deal with the case of all negative weights (In practice this case never happens with resnets used)
        # First term: >0 if sum != 0, 0 otherwise, Second term: same if sum == 0, 0 otherwise
        combined_weights = torch.sign(torch.round(combined_weights.sum((1, 2, 3), keepdim=True)))*combined_weights + \
                           (1 - torch.round(torch.abs(combined_weights.sum((1, 2, 3), keepdim=True))))*combined_weights

        # Apply transformed weights to convolution
        output = nn.functional.conv2d(x, combined_weights, self.conv.bias, self.conv.stride, self.conv.padding)
        output = output * self.w.unsqueeze(-1).unsqueeze(-1) + self.b.unsqueeze(-1).unsqueeze(-1) # scaling and shifting

        return output

