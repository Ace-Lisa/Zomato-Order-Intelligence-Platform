"""PyTorch CPU challenger. Logit output, Kaiming initialization, learnable BN affine parameters."""
import torch
from torch import nn

class CancelMLP(nn.Module):
    def __init__(self,input_dim):
        super().__init__()
        self.net=nn.Sequential(
            nn.Linear(input_dim,64),nn.BatchNorm1d(64),nn.ReLU(),
            nn.Linear(64,32),nn.BatchNorm1d(32),nn.ReLU(),
            nn.Linear(32,1)
        )
        for layer in self.modules():
            if isinstance(layer,nn.Linear):
                nn.init.kaiming_normal_(layer.weight,mode='fan_in',nonlinearity='relu')
                nn.init.zeros_(layer.bias)
    def forward(self,x):
        return self.net(x)


def parameter_count(input_dim,model):
    formula=(input_dim*64+64)+(64*32+32)+(32*1+1)+(2*64)+(2*32)
    actual=sum(p.numel() for p in model.parameters())
    print(f'Parameter count formula: {formula}; sum(param.numel()): {actual}')
    assert formula==actual
    return formula
