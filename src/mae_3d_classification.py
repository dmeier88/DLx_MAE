import torch
import torch.nn as nn
from monai.networks.nets import ViT

class MaskedAutoencoder3D(nn.Module):
    """
    3D Masked Autoencoder (MAE) Core Architecture for Medical Image Classification.
    """
    def __init__(
        self,
        img_size=(96, 96, 96),
        patch_size=(16, 16, 16),
        in_channels=1,
        embed_dim=768, # 3*16*16 for RGB, 16*16*16 for 1-channel 3D, downsample to 8*8*8
        depth=12,
        num_heads=12, # hidden size = embed dim must be divisible by num_heads, default 12
        mask_ratio=0.75
    ):
        super().__init__()
        self.mask_ratio = mask_ratio
        
        # Use MONAI's Vision Transformer as the backbone encoder
        self.encoder = ViT(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=patch_size,
            hidden_size=embed_dim,
            mlp_dim=embed_dim * 4,
            num_layers=depth,
            num_heads=num_heads,
            classification=False
        )
        
        # Total number of 3D tokens
        self.num_patches = self.encoder.patch_embedding.n_patches

    def random_masking(self, x, mask_ratio):
        """
        Perform random masking on 3D patch tokens.
        x: [B, L, D] tensor where L is the number of tokens/patches.
        """
        B, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio))
        
        # Generate random noise and sort to get random indices
        noise = torch.rand(B, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        # Keep the top unmasked indices
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
        
        # Generate binary mask: 0 for keep, 1 for remove
        mask = torch.ones([B, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        
        return x_masked, mask, ids_restore

    def forward(self, x):
        # 1. Patchify and add position embedding via MONAI ViT embedder
        x = self.encoder.patch_embedding(x)
        if hasattr(self.encoder, "pos_embedding"):
            x = x + self.encoder.pos_embedding
            
        # 2. Masking
        x_masked, mask, ids_restore = self.random_masking(x, self.mask_ratio)
        
        # 3. Process remaining tokens via Transformer blocks
        for block in self.encoder.blocks:
            x_masked = block(x_masked)
            
        x_out = self.encoder.norm(x_masked)
        return x_out, mask


class MAE3DClassifier(nn.Module):
    """
    Downstream Classifier utilizing the pre-trained 3D MAE Encoder.
    """
    def __init__(self, mae_encoder, embed_dim=768, num_classes=2):
        super().__init__()
        self.encoder = mae_encoder.encoder
        self.head = nn.Linear(embed_dim, num_classes)
        
    def forward(self, x):
        # Extract features without masking
        x, aTensorList = self.encoder(x) # Returns [B, L, D] or [B, D] based on classification flag
        if len(x.shape) == 3:
            x = x.mean(dim=1) # Global Average Pooling over 3D space tokens
        return self.head(x)

if __name__ == "__main__":
    # Quick sanity check with dummy 3D batch: [Batch, Channels, Depth, Height, Width]
    dummy_mri = torch.randn(2, 1, 96, 96, 96)
    
   # Initialize components
   # change default embed_dim to 512=8*8*8, and num_heads to 8
    mae_model = MaskedAutoencoder3D(embed_dim=768,num_heads=12)
    classifier = MAE3DClassifier(mae_encoder=mae_model, num_classes=3)

    # example embedding pass:
    mae_model.forward(dummy_mri)
    # Forward pass
    output = classifier(dummy_mri)
    print("Output logits shape (Classification):", output.shape)