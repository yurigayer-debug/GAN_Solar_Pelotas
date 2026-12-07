"""
evaluate.py — Avaliação do GAN treinado. Gera figuras (para slides) e metrics.json.

Perguntas que respondemos:
  1. O treino convergiu?            -> curvas de perda e D(x) tendendo a 0,5
  2. As curvas parecem reais?       -> grade real vs. falso
  3. A estatística bate?            -> perfil médio por hora e energia diária
  4. O GAN decorou o treino?        -> distância ao vizinho mais próximo
Uso:  python evaluate.py --out outputs
"""
import argparse, json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import Generator, CondGenerator, encode_doy, sample_z

C_REAL, C_FAKE = "#1f4e79", "#e07b00"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def load_G(path):
    ck = torch.load(path, map_location="cpu")
    G = CondGenerator() if ck.get("cond") else Generator()
    G.load_state_dict(ck["G"]); G.eval(); G.cond = bool(ck.get("cond"))
    return G


def generate(G, n, seed=0, doy=None):
    """Gera n dias. No GAN condicional, doy = dia do ano de cada dia (sorteado se None)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        z = sample_z(n, generator=g)
        if getattr(G, "cond", False):
            if doy is None:
                doy = np.random.default_rng(seed).integers(1, 366, n)
            return G(z, torch.tensor(encode_doy(doy))).numpy()
        return G(z).numpy()


def ks_stat(a, b):
    """Estatística de Kolmogorov-Smirnov (0 = distribuições idênticas)."""
    grid = np.sort(np.concatenate([a, b]))
    Fa = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    Fb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.max(np.abs(Fa - Fb)))


def nn_dist(A, B, chunk=512):
    """Para cada linha de A, a distância euclidiana ao vizinho mais próximo em B."""
    out = []
    for i in range(0, len(A), chunk):
        d = ((A[i:i+chunk, None, :] - B[None, :, :]) ** 2).sum(-1)
        out.append(np.sqrt(d.min(1)))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="outputs_s0")
    a = ap.parse_args(); o = a.out
    G = load_G(f"{o}/gan_solar.pt")
    Xtr, Xte = np.load(f"{o}/X_train.npy"), np.load(f"{o}/X_test.npy")
    import os
    d_te = np.load(f"{o}/doy_test.npy") if os.path.exists(f"{o}/doy_test.npy") else None
    Xf = generate(G, len(Xte), doy=d_te)      # no cGAN: mesmas datas dos dias reais de teste
    log = json.load(open(f"{o}/train_log.json"))
    h, hrs = log["history"], np.arange(24)

    # 1) Convergência
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(h["lossD"], label="Perda D", c=C_REAL); ax[0].plot(h["lossG"], label="Perda G", c=C_FAKE)
    ax[0].axhline(2*np.log(2), ls="--", c="gray", lw=1); ax[0].text(1, 2*np.log(2)+.03, "2·ln2 (equilíbrio)", color="gray")
    ax[0].set(xlabel="época", title="Perdas do jogo minimax"); ax[0].legend()
    ax[1].plot(h["D_real"], label="D(x real)", c=C_REAL); ax[1].plot(h["D_fake"], label="D(G(z))", c=C_FAKE)
    ax[1].axhline(0.5, ls="--", c="gray", lw=1)
    ax[1].set(xlabel="época", ylim=(0, 1), title="Discriminador tende a 0,5 (Teorema 1)"); ax[1].legend()
    fig.tight_layout(); fig.savefig(f"{o}/fig_convergencia.png", dpi=150); plt.close(fig)

    # 2) Evolução do gerador (mesmo ruído z em cada época)
    snaps = log["snapshots"]; eps = sorted(snaps, key=int)
    fig, ax = plt.subplots(1, len(eps), figsize=(3*len(eps), 3), sharey=True)
    for i, ep in enumerate(eps):
        for c in np.array(snaps[ep]): ax[i].plot(hrs, c, c=C_FAKE, alpha=.7)
        ax[i].set_title(f"época {ep}"); ax[i].set_xticks([0, 6, 12, 18, 23])
    ax[0].set_ylabel("kW/kWp"); fig.suptitle("O gerador aprendendo: mesmo z, épocas diferentes")
    fig.tight_layout(); fig.savefig(f"{o}/fig_evolucao.png", dpi=150); plt.close(fig)

    # 3) Real vs. falso
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(2, 6, figsize=(15, 5), sharey=True)
    for j in range(6):
        ax[0, j].plot(hrs, Xte[rng.integers(len(Xte))], c=C_REAL); ax[1, j].plot(hrs, Xf[j], c=C_FAKE)
        for r in (0, 1): ax[r, j].set_xticks([0, 6, 12, 18, 23])
    ax[0, 0].set_ylabel("REAIS\nkW/kWp"); ax[1, 0].set_ylabel("GERADAS (GAN)\nkW/kWp")
    fig.suptitle("Dias reais (PVGIS) vs. dias inventados pelo GAN")
    fig.tight_layout(); fig.savefig(f"{o}/fig_real_vs_falso.png", dpi=150); plt.close(fig)

    # 4) Estatística: perfil médio e energia diária
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for X, c, lb in ((Xte, C_REAL, "Real"), (Xf, C_FAKE, "GAN")):
        ax[0].plot(hrs, X.mean(0), c=c, lw=2, label=f"{lb} (média)")
        ax[0].fill_between(hrs, np.percentile(X, 10, 0), np.percentile(X, 90, 0), color=c, alpha=.15)
    ax[0].set(xlabel="hora local", ylabel="kW/kWp", title="Perfil horário (faixa = P10–P90)"); ax[0].legend()
    Er, Ef = Xte.sum(1), Xf.sum(1)
    bins = np.linspace(0, max(Er.max(), Ef.max()), 30)
    ax[1].hist(Er, bins, color=C_REAL, alpha=.6, density=True, label="Real")
    ax[1].hist(Ef, bins, color=C_FAKE, alpha=.6, density=True, label="GAN")
    ax[1].set(xlabel="energia diária (kWh/kWp)", title="Distribuição da energia diária"); ax[1].legend()
    fig.tight_layout(); fig.savefig(f"{o}/fig_estatisticas.png", dpi=150); plt.close(fig)

    # 5) Memorização: distância ao vizinho mais próximo no TREINO
    d_fake, d_test = nn_dist(Xf, Xtr), nn_dist(Xte, Xtr)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, max(d_fake.max(), d_test.max()), 30)
    ax.hist(d_test, bins, color=C_REAL, alpha=.6, density=True, label="dias reais de teste")
    ax.hist(d_fake, bins, color=C_FAKE, alpha=.6, density=True, label="dias do GAN")
    ax.set(xlabel="distância ao dia de treino mais parecido",
           title="O GAN não decorou: está tão longe do treino quanto um dia novo real"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{o}/fig_memorizacao.png", dpi=150); plt.close(fig)

    m = dict(
        rmse_perfil_medio=float(np.sqrt(((Xte.mean(0) - Xf.mean(0)) ** 2).mean())),
        energia_media_real_kWh_kWp=float(Er.mean()), energia_media_gan_kWh_kWp=float(Ef.mean()),
        ks_energia_diaria=ks_stat(Er, Ef),
        dist_nn_teste_media=float(d_test.mean()), dist_nn_gan_media=float(d_fake.mean()),
        gan_copias_quase_exatas_pct=float((d_fake < 0.05).mean() * 100),
        D_real_final=h["D_real"][-1], D_fake_final=h["D_fake"][-1],
    )
    json.dump(m, open(f"{o}/metrics.json", "w"), indent=2)
    for k, v in m.items(): print(f"{k:32s} {v:.4f}")


if __name__ == "__main__":
    main()
