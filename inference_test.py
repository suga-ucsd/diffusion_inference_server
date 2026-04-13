import torch
import torch.nn as nn

"""
Tensor = {
        storage (1D memory Blokc),
        shape,
        stride,
        dtype,
        device
    }
"""

def main():
    B, T, D = 10, 9, 4
    H, HD = 2, 2
    x = torch.randn(B, T, D)
    print(x.shape)
    print(x.stride())
    qkv_linear = nn.Linear(D, 3 * D)
    qkv = qkv_linear(x) # B, T, 3D

    qkv = qkv.view(B, T, 3, H, HD)
    qkv = qkv.permute(0, 2, 3, 1, 4) # B, 3, H, T, Hd
    q, k, v = qkv.unbind(dim=1)
    print(q.shape) # B, H, T, Hd

if __name__ == "__main__":
    main()
