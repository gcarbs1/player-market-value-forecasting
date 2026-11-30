"""Redes de séries do notebook 03: InceptionTime e Transformer por trechos.

As duas recebem a mesma entrada: a janela de 20 jogos (lote, 20, 3 canais) e o vetor das variáveis da venda (lote,
variáveis). As duas terminam na mesma cabeça: a codificação da janela concatenada às variáveis da venda e camadas de
128 → 64 → 1 unidades. A saída é o log da razão entre o valor pago e o valor de mercado em d − 30.

- **InceptionTime** (Ismail Fawaz et al., 2020): 2 blocos residuais de 3 módulos Inception (filtros de 10, 20 e 40
  jogos, limitados ao comprimento da janela, e um ramo de *max pooling*), seguidos da média no tempo.
- **Transformer por trechos** (trechos como no PatchTST, Nie et al., 2023; atenção de Vaswani et al., 2017): a janela
  é dividida em 2 trechos de 10 jogos, e cada trecho, com os 3 canais, vira um *token*; as variáveis da venda viram
  mais um *token*. São 2 camadas de atenção com 4 cabeças.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def head(width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))


class InceptionModule(nn.Module):
    def __init__(self, c_in: int, length: int, filters: int = 16, bottleneck: int = 16) -> None:
        super().__init__()
        sizes = [min(k, length - 1) for k in (40, 20, 10)]
        sizes = [k if k % 2 == 1 else k - 1 for k in sizes]
        self.bottleneck = nn.Conv1d(c_in, bottleneck, 1, bias=False)
        self.convs = nn.ModuleList([nn.Conv1d(bottleneck, filters, k, padding=k // 2, bias=False) for k in sizes])
        self.pool = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(c_in, filters, 1, bias=False))
        self.norm = nn.BatchNorm1d(4 * filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bottleneck(x)
        return F.relu(self.norm(torch.cat([conv(z) for conv in self.convs] + [self.pool(x)], 1)))


class InceptionTime(nn.Module):
    def __init__(self, n_channels: int, n_static: int, length: int, filters: int = 16) -> None:
        super().__init__()
        width = 4 * filters
        self.blocks = nn.ModuleList()
        self.shortcuts = nn.ModuleList()
        c_in = n_channels
        for _ in range(2):
            self.blocks.append(nn.Sequential(InceptionModule(c_in, length, filters), InceptionModule(width, length, filters),
                                             InceptionModule(width, length, filters)))
            self.shortcuts.append(nn.Sequential(nn.Conv1d(c_in, width, 1, bias=False), nn.BatchNorm1d(width)))
            c_in = width
        self.head = head(width + n_static)

    def forward(self, sequence: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        x = sequence.transpose(1, 2)
        for block, shortcut in zip(self.blocks, self.shortcuts):
            x = F.relu(block(x) + shortcut(x))
        return self.head(torch.cat([x.mean(2), static], 1)).squeeze(1)


class PatchTransformer(nn.Module):
    """Trechos de `patch` jogos como tokens, mais um token com as variáveis da venda."""

    def __init__(self, n_channels: int, n_static: int, length: int, d: int = 64, patch: int = 10) -> None:
        super().__init__()
        assert length % patch == 0
        self.patches = length // patch
        self.embed = nn.Linear(patch * n_channels, d)
        self.position = nn.Embedding(self.patches, d)
        self.static = nn.Linear(n_static, d)
        layer = nn.TransformerEncoderLayer(d, 4, 128, 0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = head(2 * d + n_static)

    def forward(self, sequence: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(sequence.reshape(len(sequence), self.patches, -1)) + self.position.weight
        z = self.norm(self.encoder(torch.cat([tokens, self.static(static).unsqueeze(1)], 1)))
        return self.head(torch.cat([z[:, :-1].mean(1), z[:, -1], static], 1)).squeeze(1)


ARCHITECTURES = {"inceptiontime": InceptionTime, "patch_transformer": PatchTransformer}
