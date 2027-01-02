"""Mid blocks sharded rather than run whole: HunyuanVideo's and the 2D decoders', over gloo on CPU.

Each decode is compared against the unsharded decoder. A mid block with another attention
processor than diffusers' own, a forward hook or a replaced forward keeps the earlier path
(gathered around for HunyuanVideo, run whole before the bands are cut for the 2D decoder), as
does a 2D latent under DecoderAdapter's threshold, and both still decode the same.

Run from repo root:
  pytest test/test_sharded_mid_blocks.py -v
"""

import pytest
import torch
import torch.distributed as dist

from distvae.modules.adapters.layers.attn_adapters import DiffusersAttentionBandAdapter
from distvae.modules.adapters.midblock_adapters import HunyuanVideoMidBlockAdapter
from distvae.modules.adapters.unets.unet_2d_blocks_adapters import UNetMidBlock2DAdapter
from distvae.modules.adapters.vae.decoder_adapters import (
    DecoderAdapter,
    HunyuanVideoDecoderAdapter,
)

from distributed_harness import (
    assert_matches_reference,
    init_gloo,
    make_parallel_context,
    run_distributed,
)

diffusers = pytest.importorskip("diffusers")
from diffusers.models.attention_processor import (  # noqa: E402
    Attention,
    AttnProcessor,
    AttnProcessor2_0,
)

LATENT_CHANNELS = 4


class OtherProcessor(AttnProcessor2_0):
    """Halves what diffusers' processor computes, so a decode that bypasses it does not match"""

    def __call__(self, *args, **kwargs):
        return super().__call__(*args, **kwargs) * 0.5


# The band adapter must not go by the name.
OtherProcessor.__name__ = "AttnProcessor2_0"


def customize(module, custom):
    """Change what the mid block in `module` computes in a way its band version would not see"""
    attentions = [m for m in module.modules() if isinstance(m, Attention)]
    if custom == "processor":
        for attn in attentions:
            attn.set_processor(OtherProcessor())
    elif custom == "attention hook":
        for attn in attentions:
            attn.register_forward_hook(lambda module, args, output: output * 0.5)
    elif custom == "replaced forward":
        mid_block = module.mid_block
        original = mid_block.forward
        mid_block.forward = lambda *args, **kwargs: original(*args, **kwargs) * 0.5


def build_kl_decoder():
    return diffusers.AutoencoderKL(
        block_out_channels=[8, 8, 16, 16],
        layers_per_block=1,
        latent_channels=LATENT_CHANNELS,
        norm_num_groups=8,
        down_block_types=["DownEncoderBlock2D"] * 4,
        up_block_types=["UpDecoderBlock2D"] * 4,
    ).eval().decoder


def build_hunyuan_video_decoder():
    return diffusers.AutoencoderKLHunyuanVideo(
        block_out_channels=(8, 8, 16, 16),
        layers_per_block=1,
        latent_channels=LATENT_CHANNELS,
        norm_num_groups=8,
    ).eval().decoder


def count_band_calls(adapter):
    calls = []
    if adapter.mid_block_band is not None:
        adapter.mid_block_band.register_forward_hook(lambda *_: calls.append(1))
    return calls


def worker(rank, world_size, family, shape, patch_dim, custom, threshold, seed, master_port):
    init_gloo(rank, world_size, master_port)
    try:
        build = build_kl_decoder if family == "kl" else build_hunyuan_video_decoder
        torch.manual_seed(seed)
        decoder = build()
        weights = decoder.state_dict()
        customize(decoder, custom)
        latents = torch.randn(1, LATENT_CHANNELS, *shape)

        with torch.no_grad():
            expected = None
            if rank == 0:
                reference = build()
                reference.load_state_dict(weights)
                customize(reference, custom)
                expected = reference(latents)
            if family == "kl":
                adapter = DecoderAdapter(
                    decoder, vae_group=None, patch_dim=patch_dim, shard_mid_block_from=threshold
                ).eval()
                banded = custom is None and world_size > 1
                assert (adapter.mid_block_band is not None) is banded
                calls = count_band_calls(adapter)
                actual = adapter(latents)
                assert len(calls) == int(banded and shape[0] * shape[1] >= threshold)
            else:
                adapter = HunyuanVideoDecoderAdapter(
                    decoder, vae_group=None, patch_dim=patch_dim
                ).eval()
                mid = next(m for m in adapter.modules() if isinstance(m, HunyuanVideoMidBlockAdapter))
                assert mid.sharded is (custom is None)
                actual = adapter(latents)

        state = adapter.state_dict(keep_vars=True)
        assert len({id(tensor) for tensor in state.values()}) == len(state)
        assert_matches_reference(rank, actual, expected, type(adapter).__name__)
    finally:
        dist.destroy_process_group()


@pytest.mark.gloo
@pytest.mark.parametrize("patch_dim", [-2, -1])
def test_a_2d_mid_block_sharded_over_uneven_bands(master_port, patch_dim, seed=42):
    run_distributed(worker, 3, ("kl", (16, 16), patch_dim, None, 0, seed), master_port)


@pytest.mark.gloo
def test_a_2d_latent_under_the_threshold_runs_its_mid_block_whole(master_port, seed=42):
    run_distributed(worker, 2, ("kl", (16, 16), -2, None, 16 * 16 + 1, seed), master_port)


@pytest.mark.gloo
def test_one_rank_runs_its_2d_mid_block_whole(master_port, seed=42):
    run_distributed(worker, 1, ("kl", (16, 16), -2, None, 0, seed), master_port)


def changed_later_worker(rank, world_size, change, seed, master_port):
    """Change the mid block after the decoder was adapted, and the reference's the same way"""
    init_gloo(rank, world_size, master_port)
    try:
        torch.manual_seed(seed)
        decoder, reference = build_kl_decoder(), build_kl_decoder()
        reference.load_state_dict(decoder.state_dict())
        other = build_kl_decoder().mid_block.state_dict()
        latents = torch.randn(1, LATENT_CHANNELS, 16, 16)
        keys = {f"decoder.mid_block.{key}" for key in other}

        with torch.no_grad():
            adapter = DecoderAdapter(decoder, shard_mid_block_from=0).eval()
            assert {key for key in adapter.state_dict() if "mid_block" in key} == keys
            for one in (adapter.decoder, reference):
                if change == "assigned weights":
                    one.mid_block.load_state_dict(other, assign=True)
                else:
                    customize(one, change)
            calls = count_band_calls(adapter)
            actual = adapter(latents)
            assert len(calls) == int(change == "assigned weights")
            expected = reference(latents)
        assert_matches_reference(rank, actual, expected, f"DecoderAdapter after {change}")
    finally:
        dist.destroy_process_group()


@pytest.mark.gloo
@pytest.mark.parametrize(
    "change", ["assigned weights", "processor", "attention hook", "replaced forward"]
)
def test_a_2d_mid_block_changed_after_adaptation(master_port, change, seed=42):
    run_distributed(changed_later_worker, 2, (change, seed), master_port)


def test_the_sharded_2d_mid_block_shares_the_original_parameters():
    decoder = build_kl_decoder()
    mid_block = decoder.mid_block
    resnets = list(mid_block.resnets)
    band = UNetMidBlock2DAdapter(mid_block, parallel_context=make_parallel_context())
    assert {id(p) for p in band.parameters()} == {id(p) for p in mid_block.parameters()}
    assert list(mid_block.resnets) == resnets


def test_an_attention_processor_set_after_sharding_is_refused():
    attn = Attention(
        16, dim_head=16, heads=1, norm_num_groups=8, residual_connection=True, processor=AttnProcessor()
    )
    band = DiffusersAttentionBandAdapter(attn, parallel_context=make_parallel_context())
    attn.set_processor(OtherProcessor())
    with pytest.raises(RuntimeError, match="set it before sharding"):
        band(torch.randn(1, 16, 4, 4))


def test_an_attention_that_scales_by_another_head_size_is_not_supported():
    options = dict(heads=1, norm_num_groups=8, residual_connection=True, processor=AttnProcessor())
    assert DiffusersAttentionBandAdapter.supports(Attention(16, dim_head=16, **options))
    assert not DiffusersAttentionBandAdapter.supports(
        Attention(16, dim_head=12, out_dim=16, **options)
    )


@pytest.mark.gloo
@pytest.mark.parametrize("custom", ["processor", "attention hook", "replaced forward"])
def test_a_customized_2d_mid_block_runs_whole(master_port, custom, seed=42):
    run_distributed(worker, 2, ("kl", (16, 16), -2, custom, 0, seed), master_port)


@pytest.mark.gloo
@pytest.mark.parametrize("patch_dim", [-2, -1])
def test_hunyuan_video_mid_block_sharded_over_uneven_bands(master_port, patch_dim, seed=42):
    if not hasattr(diffusers, "AutoencoderKLHunyuanVideo"):
        pytest.skip("installed diffusers has no AutoencoderKLHunyuanVideo")
    # Five latent frames, so each frame attends to itself and the ones before it.
    run_distributed(worker, 3, ("hunyuan_video", (5, 16, 16), patch_dim, None, 0, seed), master_port)


@pytest.mark.gloo
@pytest.mark.parametrize("custom", ["processor", "attention hook", "replaced forward"])
def test_a_customized_hunyuan_video_mid_block_is_gathered(master_port, custom, seed=42):
    if not hasattr(diffusers, "AutoencoderKLHunyuanVideo"):
        pytest.skip("installed diffusers has no AutoencoderKLHunyuanVideo")
    run_distributed(worker, 2, ("hunyuan_video", (5, 16, 16), -2, custom, 0, seed), master_port)
