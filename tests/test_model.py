import torch

from ctnet.model import CentreNet


def test_forward_shape():
    out = CentreNet()(torch.zeros(4, 1, 128, 128))
    assert out.shape == (4,)
