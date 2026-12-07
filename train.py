"""
train.py — Treinamento do GAN (Algoritmo 1 de Goodfellow et al., 2014).

Para cada iteração:
  1) k passos do Discriminador: maximizar log D(x) + log(1 - D(G(z)))
  2) 1 passo do Gerador: o artigo sugere, na prática, MAXIMIZAR log D(G(z))
     em vez de minimizar log(1 - D(G(z))) — o "non-saturating loss",
     que dá gradientes fortes no início, quando D rejeita tudo com facilidade.

Uso:
  python train.py --source pvgis --epochs 300
  python train.py --source test  --epochs 50     # teste rápido sem internet
  python train.py --seed 1 --out outputs_s1      # outra semente (repetibilidade)
  python train.py --cond --out outputs_c0        # extensão: GAN condicional ao dia do ano
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn

from data import load_dataset, split_by_year, split_random
from model import Generator, Discriminator, CondGenerator, CondDiscriminator, encode_doy, sample_z, Z_DIM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="pvgis", choices=["pvgis", "test"])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--k", type=int, default=1, help="passos de D por passo de G")
    ap.add_argument("--dropout", type=float, default=0.3, help="dropout do discriminador")
    ap.add_argument("--cond", action="store_true",
                    help="EXTENSÃO: GAN condicional ao dia do ano (Mirza & Osindero, 2014)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="year", choices=["year", "random"],
                    help="year = anos 2018-2020 como teste (sem vazamento); random = antigo")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    # ---------------- dados ----------------
    X, _, years, doys = load_dataset(a.source, with_doy=True)
    if a.split == "year":
        X_train, X_test, d_train, d_test = split_by_year(X, years, extra=doys)
    else:
        X_train, X_test = split_random(X); d_train = d_test = None
    np.save(f"{a.out}/X_train.npy", X_train); np.save(f"{a.out}/X_test.npy", X_test)
    if d_train is not None:
        np.save(f"{a.out}/doy_train.npy", d_train); np.save(f"{a.out}/doy_test.npy", d_test)
    C_train = encode_doy(d_train) if d_train is not None else np.zeros((len(X_train), 2), np.float32)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.tensor(X_train), torch.tensor(C_train)),
                                         batch_size=a.batch, shuffle=True, drop_last=True)
    print(f"Dados: {len(X_train)} dias de treino, {len(X_test)} de teste | device={dev}")

    # ---------------- modelos ----------------
    if a.cond:   # extensão: G(z|c) e D(x|c), c = (sen, cos) do dia do ano
        G, D = CondGenerator().to(dev), CondDiscriminator(p_drop=a.dropout).to(dev)
        g = lambda z, c: G(z, c); d = lambda x, c: D(x, c)
    else:        # GAN original do artigo: a condição é ignorada
        G, D = Generator().to(dev), Discriminator(p_drop=a.dropout).to(dev)
        g = lambda z, c: G(z); d = lambda x, c: D(x)
    optG = torch.optim.Adam(G.parameters(), lr=a.lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=a.lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()

    fixed_z = sample_z(8, device=dev, generator=torch.Generator(dev).manual_seed(123))
    fixed_c = torch.tensor(encode_doy(np.linspace(1, 365, 8).round()), device=dev)   # 8 datas ao longo do ano
    hist = dict(lossD=[], lossG=[], D_real=[], D_fake=[])
    snapshots = {}

    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        sums = np.zeros(4); n = 0
        for x_real, c in loader:
            x_real, c = x_real.to(dev), c.to(dev); b = x_real.size(0)
            ones, zeros = torch.ones(b, 1, device=dev), torch.zeros(b, 1, device=dev)

            # ---- (1) Discriminador: k passos ----
            for _ in range(a.k):
                x_fake = g(sample_z(b, device=dev), c).detach()     # falsos com as MESMAS datas do lote real
                logit_r, logit_f = d(x_real, c), d(x_fake, c)
                lossD = bce(logit_r, ones) + bce(logit_f, zeros)
                optD.zero_grad(); lossD.backward(); optD.step()

            # ---- (2) Gerador: non-saturating, max log D(G(z)) ----
            logit_g = d(g(sample_z(b, device=dev), c), c)
            lossG = bce(logit_g, ones)
            optG.zero_grad(); lossG.backward(); optG.step()

            sums += [lossD.item(), lossG.item(),
                     torch.sigmoid(logit_r).mean().item(),
                     torch.sigmoid(logit_f).mean().item()]
            n += 1

        for key, v in zip(hist, sums / n):
            hist[key].append(float(v))

        # guarda "fotos" da evolução do gerador (mesmo z fixo) para o vídeo
        if ep in (1, 5, 20, 50, 100, 200) or ep == a.epochs:
            with torch.no_grad():
                snapshots[ep] = g(fixed_z, fixed_c).cpu().numpy().tolist()
        if ep % 10 == 0 or ep == 1:
            print(f" época {ep:4d} | lossD {hist['lossD'][-1]:.3f} | lossG {hist['lossG'][-1]:.3f}"
                  f" | D(real) {hist['D_real'][-1]:.2f} | D(falso) {hist['D_fake'][-1]:.2f}"
                  f" | {time.time()-t0:.0f}s")

    torch.save({"G": G.state_dict(), "D": D.state_dict(), "z_dim": Z_DIM,
                "source": a.source, "cond": a.cond}, f"{a.out}/gan_solar.pt")
    json.dump(dict(history=hist, snapshots=snapshots, args=vars(a)),
              open(f"{a.out}/train_log.json", "w"))
    print(f"Fim. Modelo salvo em {a.out}/gan_solar.pt")


if __name__ == "__main__":
    main()
