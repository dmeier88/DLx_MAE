"""
models.py - shared ViT config, MAE + UNETR builders, encoder weight transfer, MAE loss.

Single source of truth: VIT_CFG. Both models are built from it, so the MAE encoder
weights always load into UNETR.vit. Requires MONAI >= 1.3 (MaskedAutoEncoderViT).
Not run here - check against your installed MONAI version (see the self-test at the bottom).
"""
import torch
import torch.nn as nn
from monai.networks.nets import UNETR, MaskedAutoEncoderViT

# ---- single source of truth for the shared encoder --------------------------------
VIT_CFG = dict(
    in_channels=2,            # e.g. FLAIR + T1; use 1 for FLAIR only
    img_size=(96, 96, 96),
    hidden_size=768,
    mlp_dim=3072,             # MAE default is 512 -> must be set explicitly to match UNETR
    num_heads=12,
    proj_type="conv",
    qkv_bias=False,
    dropout_rate=0.0,
    spatial_dims=3,
)
PATCH_SIZE = 16               # UNETR fixes 16; num_layers fixed at 12


def build_mae(masking_ratio: float = 0.75) -> MaskedAutoEncoderViT:
    return MaskedAutoEncoderViT(
        patch_size=PATCH_SIZE,
        num_layers=12,
        masking_ratio=masking_ratio,
        decoder_hidden_size=384,
        decoder_mlp_dim=1536,
        decoder_num_layers=4,
        decoder_num_heads=12,
        pos_embed_type="sincos",          # fixed sin-cos during pretraining (as in MAE)
        decoder_pos_embed_type="sincos",
        **VIT_CFG,
    )


def build_unetr(out_channels: int = 2, feature_size: int = 16) -> UNETR:
    return UNETR(
        out_channels=out_channels,        # background + lesion
        feature_size=feature_size,
        norm_name="instance",
        res_block=True,
        **VIT_CFG,
    )


# ---- encoder transfer: MAE (patch_embedding/blocks/norm) -> UNETR.vit -------------
ENCODER_PREFIXES = ("patch_embedding.", "blocks.", "norm.")


def transfer_encoder(mae_state: dict, unetr: UNETR, verbose: bool = True) -> None:
    # MONAI's MAE appends the final encoder LayerNorm as the last element of its
    # nn.Sequential `blocks` (-> "blocks.12.*"), whereas ViT keeps it as `norm`.
    # we remap/rename blocks.<n_layers>.* -> norm.*
    n_layers = len(unetr.vit.blocks)
    final_norm = f"blocks.{n_layers}."
    enc = {}
    # --- populate enc dict with mae parameters, but rename last layer block to norm
    for k, v in mae_state.items():
        if k.startswith(final_norm):
            k = "norm." + k[len(final_norm):]
        if k.startswith(ENCODER_PREFIXES):
            enc[k] = v
    missing, unexpected = unetr.vit.load_state_dict(enc, strict=False)
    # Expected: nothing unexpected; at most cls-token / classification-head keys missing.
    assert not unexpected, f"unexpected keys: {unexpected}"
    real_missing = [k for k in missing if not k.startswith(("cls_token", "classification_head"))]
    assert not real_missing, f"encoder keys not loaded: {real_missing}"
    if verbose:
        print(f"transferred {len(enc)} tensors into UNETR.vit")
    # sincos pos-embedding arrives frozen in MAE; make it trainable for fine-tuning
    unetr.vit.patch_embedding.position_embeddings.requires_grad_(True)


# ---- MAE loss -----------------------------------------------------------------------
def patchify(x: torch.Tensor, p: int = PATCH_SIZE) -> torch.Tensor:
    """(B, C, D, H, W) -> (B, N, p^3 * C). Grid order (d, h, w) row-major, matching
    Conv3d patch embedding + flatten. Within-patch order only needs to be consistent."""
    b, c, d, h, w = x.shape
    x = x.reshape(b, c, d // p, p, h // p, p, w // p, p)
    x = x.permute(0, 2, 4, 6, 3, 5, 7, 1)          # B, gd, gh, gw, pd, ph, pw, C
    return x.reshape(b, (d // p) * (h // p) * (w // p), p ** 3 * c)


def mae_loss(pred: torch.Tensor, imgs: torch.Tensor, mask: torch.Tensor,
             norm_pix: bool = True) -> torch.Tensor:
    """MSE on masked patches only. mask: (B, N), 1 = masked (verify in self-test)."""
    target = patchify(imgs)
    if norm_pix:                                   # per-patch normalisation (MAE paper)
        mean = target.mean(-1, keepdim=True)
        var = target.var(-1, keepdim=True)
        target = (target - mean) / (var + 1e-6).sqrt()
    loss = ((pred - target) ** 2).mean(-1)         # (B, N)
    return (loss * mask).sum() / mask.sum().clamp(min=1)


# ---- self-test: run once after installing MONAI ---------------------------------------
if __name__ == "__main__":
    x = torch.randn(2, VIT_CFG["in_channels"], *VIT_CFG["img_size"])
    mae = build_mae()
    pred, mask = mae(x)
    n = (96 // PATCH_SIZE) ** 3
    print("pred", tuple(pred.shape), "mask", tuple(mask.shape), "masked frac", mask.float().mean().item())
    assert pred.shape[1] == n, "pred should have one row per patch (cls token removed)"
    assert abs(mask.float().mean().item() - 0.75) < 0.05, "mask convention: expect 1 = masked"
    print("loss", mae_loss(pred, x, mask).item())

    unetr = build_unetr()
    transfer_encoder(mae.state_dict(), unetr)
    print("unetr out", tuple(unetr(x).shape))     # (2, 2, 96, 96, 96)
