from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
from omegaconf import DictConfig

from cryptovit.models.key_conditioning import KeyConditioning, validate_conditioning
from cryptovit.models.patch_embedding import CryptoPatchEmbedding
from cryptovit.models.positional_encoding import KeyAwarePositionalEncoding
from cryptovit.models.vit import TransformerBlock

logger = logging.getLogger(__name__)

# "optional" is the explicitly legacy ananjan interface: a raw tensor is accepted
# and the positional encoding falls back to its learned table when the key is
# absent. "required" is the P6-B research interface: a bound KeyConditioning is
# mandatory and raw tensors are rejected. Both are explicit and tested.
KEY_CONTRACTS = ("optional", "required")


class CryptoViT(nn.Module):
    """Key-conditioned Vision Transformer.

    The key enters the forward pass as an additive offset on every positional
    token: ``KeyAwarePositionalEncoding`` maps a key embedding of width
    ``key_embed_dim`` to ``num_tokens * embed_dim`` values and adds them, scaled
    by 0.1, to ``pos_embed``. Nothing else in the model reads the key.
    """

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        drop_path_rate: float = 0.1,
        pool: str = "cls",
        hidden_dim: int = 64,
        key_embed_dim: int = 256,
        patch_embedding_cls=None,
        key_contract: str = "optional",
    ):
        super().__init__()
        assert pool in ("cls", "mean")
        if key_contract not in KEY_CONTRACTS:
            raise ValueError(
                f"CryptoViT key_contract must be one of {list(KEY_CONTRACTS)}, "
                f"got {key_contract!r}."
            )
        self.pool = pool
        self.embed_dim = embed_dim
        self.key_contract = key_contract
        self.key_embed_dim = key_embed_dim
        self.image_size = image_size
        self.patch_size = patch_size

        if patch_embedding_cls is None or patch_embedding_cls is CryptoPatchEmbedding:
            self.patch_embed = CryptoPatchEmbedding(
                image_size=image_size,
                patch_size=patch_size,
                in_channels=in_channels,
                embed_dim=embed_dim,
                hidden_dim=hidden_dim,
            )
        else:
            self.patch_embed = patch_embedding_cls(
                image_size=image_size,
                patch_size=patch_size,
                in_channels=in_channels,
                embed_dim=embed_dim,
            )
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.pos_encoding = KeyAwarePositionalEncoding(
            num_patches=num_patches,
            embed_dim=embed_dim,
            dropout=dropout,
            key_embed_dim=key_embed_dim,
        )
        self.pos_drop = nn.Dropout(p=dropout)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    drop_path_rate=dpr[i],
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        logger.info(
            "CryptoViT | image=%d patch=%d embed=%d depth=%d heads=%d params=%.2fM contract=%s",
            image_size,
            patch_size,
            embed_dim,
            depth,
            num_heads,
            self.num_parameters() / 1e6,
            key_contract,
        )

    def _validate_key_embedding(
        self,
        key_embedding,
        batch_size: int,
        images: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Reject a missing, malformed or incompatible key explicitly.

        The research ``required`` contract needs a ``KeyConditioning`` from
        `cryptovit.models.key_conditioning.derive_key_conditioning`. The
        legacy ``optional`` contract keeps accepting a raw tensor and ``None``
        so historical checkpoints remain loadable. Nothing is silently dropped.
        """
        if key_embedding is None:
            if self.key_contract == "required":
                raise ValueError(
                    "CryptoViT with key_contract='required' requires a key_embedding "
                    f"as a KeyConditioning of width {self.key_embed_dim}; got None."
                )
            return None

        if isinstance(key_embedding, KeyConditioning):
            if key_embedding.embed_dim != self.key_embed_dim:
                raise ValueError(
                    f"CryptoViT key_embedding width {key_embedding.embed_dim} does not "
                    f"match expected key_embed_dim {self.key_embed_dim}."
                )
            validate_conditioning(key_embedding, embed_dim=self.key_embed_dim)
            tensor = key_embedding.embedding
        elif isinstance(key_embedding, torch.Tensor):
            if self.key_contract == "required":
                raise ValueError(
                    "CryptoViT with key_contract='required' requires a key_embedding "
                    "as a KeyConditioning from derive_key_conditioning; raw tensors "
                    "are only accepted by the legacy key_contract='optional' interface."
                )
            tensor = key_embedding
        else:
            raise TypeError(
                "key_embedding must be a KeyConditioning, a legacy torch.Tensor or "
                f"None; got {type(key_embedding).__name__}."
            )

        if tensor.dim() == 1:
            tensor = tensor.unsqueeze(0)
        if tensor.dim() != 2:
            raise ValueError(
                "key_embedding must be 1-D or 2-D (one embedding or one per image); "
                f"got shape {tuple(tensor.shape)}."
            )
        if tensor.shape[1] != self.key_embed_dim:
            raise ValueError(
                f"CryptoViT key_embedding width {tensor.shape[1]} does not match "
                f"expected key_embed_dim {self.key_embed_dim}."
            )
        if tensor.shape[0] not in (1, batch_size):
            raise ValueError(
                f"CryptoViT key_embedding batch size {tensor.shape[0]} does not match "
                f"image batch size {batch_size}; use one row or one row per image."
            )
        if not torch.isfinite(tensor).all():
            raise ValueError("CryptoViT key_embedding contains non-finite values.")

        model_dtype = self.pos_encoding.key_mlp[0].weight.dtype
        if tensor.dtype != model_dtype:
            raise ValueError(
                f"CryptoViT key_embedding dtype {tensor.dtype} does not match "
                f"model dtype {model_dtype}."
            )
        if tensor.device != images.device:
            raise ValueError(
                f"CryptoViT key_embedding is on device {tensor.device} but images "
                f"are on device {images.device}."
            )
        return tensor

    def _validate_images(self, x: torch.Tensor) -> None:
        if x.dim() != 4:
            raise ValueError(f"CryptoViT expects a 4-D (B, C, H, W) image batch; got {x.dim()}-D.")
        expected = (self.image_size, self.image_size)
        if tuple(x.shape[-2:]) != expected:
            raise ValueError(
                f"CryptoViT was built for {expected[0]}x{expected[1]} input; got "
                f"{x.shape[-2]}x{x.shape[-1]}. Do not resize silently."
            )

    def forward(
        self,
        x: torch.Tensor,
        key_embedding=None,
    ) -> torch.Tensor:
        B = x.shape[0]
        self._validate_images(x)
        key_embedding = self._validate_key_embedding(key_embedding, B, x)

        x = self.patch_embed(x)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        x = self.pos_encoding(x, key_embedding=key_embedding)

        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        x = x[:, 0] if self.pool == "cls" else x[:, 1:].mean(dim=1)

        return self.head(x)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_features(
        self,
        x: torch.Tensor,
        key_embedding=None,
    ) -> torch.Tensor:
        B = x.shape[0]
        self._validate_images(x)
        key_embedding = self._validate_key_embedding(key_embedding, B, x)
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pos_encoding(x, key_embedding=key_embedding)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x[:, 0] if self.pool == "cls" else x[:, 1:].mean(dim=1)


_PATCH_EMBEDDING_ALIASES = {
    "crypto": CryptoPatchEmbedding,
    "cryptopatchembedding": CryptoPatchEmbedding,
    "standard": None,
    "standardpatchembedding": None,
}


def resolve_patch_embedding_cls(value=None):
    """Resolve a patch-embedding selector to a class or None.

    ``None`` and ``"crypto"`` select `CryptoPatchEmbedding`; ``"standard"``
    selects `StandardPatchEmbedding`; a class is returned unchanged.
    """
    if value is None or (isinstance(value, type) and issubclass(value, nn.Module)):
        return value
    if not isinstance(value, str):
        raise TypeError(
            "model.patch_embedding_cls must be None, a module class or a name "
            f"(crypto, standard); got {type(value).__name__}."
        )
    key = value.lower()
    if key not in _PATCH_EMBEDDING_ALIASES:
        raise ValueError(
            f"unknown patch embedding {value!r}; choose from crypto or standard."
        )
    if _PATCH_EMBEDDING_ALIASES[key] is None:
        from cryptovit.models.patch_embedding import StandardPatchEmbedding

        return StandardPatchEmbedding
    return _PATCH_EMBEDDING_ALIASES[key]


def build_cryptovit(cfg: DictConfig) -> CryptoViT:
    m = cfg.model
    name = str(m.get("name", "cryptovit")).lower()
    if name == "cryptovit_research":
        contract = m.get("key_contract", "required")
        if contract != "required":
            raise ValueError(
                "model.name 'cryptovit_research' is the strict research family; "
                "key_contract must be 'required'."
            )
    else:
        contract = m.get("key_contract", "optional")
    model = CryptoViT(
        image_size=m.image_size,
        patch_size=m.patch_size,
        in_channels=m.in_channels,
        num_classes=m.num_classes,
        embed_dim=m.get("embed_dim", 192),
        depth=m.get("depth", 6),
        num_heads=m.get("num_heads", 3),
        mlp_ratio=m.get("mlp_ratio", 4.0),
        dropout=m.get("dropout", 0.1),
        attn_dropout=m.get("attn_dropout", 0.0),
        drop_path_rate=m.get("drop_path_rate", 0.1),
        pool=m.get("pool", "cls"),
        hidden_dim=m.get("hidden_dim", 64),
        key_embed_dim=m.get("key_embed_dim", 256),
        patch_embedding_cls=resolve_patch_embedding_cls(m.get("patch_embedding_cls")),
        key_contract=contract,
    )
    logger.info("Built CryptoViT with %.2fM parameters.", model.num_parameters() / 1e6)
    return model
