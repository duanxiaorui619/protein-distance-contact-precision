"""Algebraically identical three-tap convolution using explicit dilated patches."""
import torch
from torch.nn import functional as F
from engine import SequenceCNN
def matrix_conv(layer, x, valid):
    z = layer.norm(x)*valid
    d = layer.conv.dilation[0]
    length = z.size(1)
    p = F.pad(z,(0,0,d,d))
    cols = torch.cat((p[:,:length],p[:,d:d+length],p[:,2*d:]),dim=2)
    w = layer.conv.weight.permute(0,2,1).reshape(64,192)
    y = F.linear(cols, w, layer.conv.bias)
    return (x+F.gelu(y))*valid
def install(net):
    if isinstance(net,SequenceCNN):
        from types import MethodType
        for layer in net.layers:
            layer.forward=MethodType(matrix_conv,layer)
    return net