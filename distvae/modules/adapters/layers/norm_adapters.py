import torch.nn as nn

from distvae.models.layers.normalization import PatchGroupNorm
from distvae.modules.adapters.adapter_utils import share_parameter_table
from distvae.utils import ParallelContext


class GroupNormAdapter(nn.Module):
    """A GroupNorm whose statistics use this adapter's immutable group and split axis."""

    def __init__(
        self,
        group_norm: nn.GroupNorm,
        parallel_context: ParallelContext = None,
    ):
        super().__init__()
        self.group_norm = PatchGroupNorm(
            num_groups=group_norm.num_groups, 
            num_channels=group_norm.num_channels, 
            eps=group_norm.eps, 
            affine=group_norm.affine,
            parallel_context=parallel_context,
        )
        if group_norm.affine:
            self.group_norm.weight = group_norm.weight
            self.group_norm.bias = group_norm.bias
            share_parameter_table(self.group_norm, group_norm)

    def forward(self, x):
        return self.group_norm(x)
