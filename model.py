"""
model.py — GAN conforme Goodfellow et al. (2014), "Generative Adversarial Nets".

O artigo usa duas redes MLP (perceptrons multicamadas):
  G(z; θg): recebe ruído z ~ p_z e produz uma amostra "falsa"
  D(x; θd): devolve a probabilidade de x ter vindo dos dados reais

Jogo minimax (Eq. 1 do artigo):
  min_G max_D  E_x[log D(x)] + E_z[log(1 - D(G(z)))]

Adaptação ao problema: x é um dia de geração FV (24 valores entre 0 e 1).
"""
import numpy as np
import torch
import torch.nn as nn

Z_DIM = 32          # dimensão do ruído latente z
X_DIM = 24          # 24 horas do dia


class Generator(nn.Module):
    """z (32) -> 128 -> 256 -> 24 horas.  Sigmoid garante saída entre 0 e 1."""
    def __init__(self, z_dim=Z_DIM, x_dim=X_DIM, hidden=(128, 256)):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(z_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, x_dim), nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    """24 horas -> 256 -> 128 -> 1 (logit).  Dropout como no artigo."""
    def __init__(self, x_dim=X_DIM, hidden=(256, 128), p_drop=0.3):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(x_dim, h1), nn.LeakyReLU(0.2), nn.Dropout(p_drop),
            nn.Linear(h1, h2), nn.LeakyReLU(0.2), nn.Dropout(p_drop),
            nn.Linear(h2, 1),          # logit; a sigmoid fica dentro da BCEWithLogits
        )

    def forward(self, x):
        return self.net(x)


def sample_z(n, z_dim=Z_DIM, device="cpu", generator=None):
    """Prior do ruído p_z(z): normal padrão."""
    return torch.randn(n, z_dim, device=device, generator=generator)


# ======================= EXTENSÃO: GAN CONDICIONAL =======================
# Mirza & Osindero (2014), "Conditional Generative Adversarial Nets".
# G e D recebem também a condição c = data do dia. O jogo vira
#   min_G max_D  E[log D(x|c)] + E[log(1 - D(G(z|c)|c))]
# e o gerador é obrigado a produzir um dia plausível PARA AQUELA DATA.
C_DIM = 2


def encode_doy(doy):
    """Dia do ano -> (sen, cos): 31/dez fica ao lado de 1/jan (o ano é um círculo)."""
    a = 2 * np.pi * (np.asarray(doy, dtype=np.float32) - 1) / 365.0
    return np.stack([np.sin(a), np.cos(a)], -1).astype(np.float32)


class CondGenerator(Generator):
    """Mesmo MLP do gerador original, com 2 entradas a mais (a data)."""
    def __init__(self, z_dim=Z_DIM, x_dim=X_DIM, hidden=(128, 256)):
        super().__init__(z_dim + C_DIM, x_dim, hidden)

    def forward(self, z, c):
        return self.net(torch.cat([z, c], 1))


class CondDiscriminator(Discriminator):
    """Mesmo MLP do discriminador original; julga 'é real PARA ESTA DATA?'."""
    def __init__(self, x_dim=X_DIM, hidden=(256, 128), p_drop=0.3):
        super().__init__(x_dim + C_DIM, hidden, p_drop)

    def forward(self, x, c):
        return self.net(torch.cat([x, c], 1))
