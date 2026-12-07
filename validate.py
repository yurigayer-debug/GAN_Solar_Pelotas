"""
validate.py — Validação rigorosa do GAN (complementa o evaluate.py).

Cinco perguntas, cada uma fechando uma brecha da avaliação simples:
  1. VAZAMENTO     A divisão aleatória por dia deixava o teste "colado" ao treino?
  2. JUIZ NEUTRO   Um classificador NOVO (que não participou do jogo) separa real de GAN?
                   Medido em dois níveis: a curva hora a hora e o resumo do dia (energia + pico).
  3. VALIDADE      Cada dia gerado é fisicamente possível (céu claro, noite, rampas)?
  4. REFERÊNCIA    O GAN faz algo que sortear dias históricos não faz?
  5. REPETIÇÃO     O resultado se mantém em várias sementes (média ± desvio)?
  +  EXTENSÃO      O GAN condicional ao dia do ano (cGAN) respeita a estação?

Cada dia gerado recebe a data de um dia real de teste, para comparar estação com estação.

Uso:  python validate.py --source pvgis --runs outputs_s0 outputs_s1 outputs_s2 \
                           --runs_cond outputs_c0 outputs_c1 outputs_c2
"""
import argparse, json
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import load_dataset, split_by_year, split_random, doy_to_month
from model import encode_doy
from evaluate import load_G, generate, ks_stat, nn_dist

COPY_TOL = 0.02          # distância euclidiana abaixo da qual um dia é "cópia" de um dia de treino


# ---------- 2. Juiz neutro: teste de dois conjuntos com classificador (C2ST) ----------
def c2st_accuracy(A, B, seed=0, epochs=300):
    """
    Treina um classificador do zero para separar A (real) de B (GAN) e mede a
    acurácia em metade dos dados que ele não viu. 50% = indistinguíveis.
    (Lopez-Paz & Oquab, 2017, "Revisiting Classifier Two-Sample Tests", ICLR)
    """
    g = torch.Generator().manual_seed(seed)
    n = min(len(A), len(B))
    X = torch.tensor(np.concatenate([A[:n], B[:n]]), dtype=torch.float32)
    y = torch.cat([torch.ones(n), torch.zeros(n)]).unsqueeze(1)
    idx = torch.randperm(2 * n, generator=g)
    tr, te = idx[: n], idx[n:]
    torch.manual_seed(seed)
    clf = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    loss = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        opt.zero_grad(); loss(clf(X[tr]), y[tr]).backward(); opt.step()
    with torch.no_grad():
        return float(((clf(X[te]) > 0).float() == y[te]).float().mean())


# ---------- 3. Validade física (limites POR MÊS) ----------
def physical_limits(X_train, d_train):
    """
    Limites aprendidos SÓ do treino, mês a mês: envelope de céu claro por hora,
    horas de noite e rampa máxima. Um dia de julho é julgado pelos limites de julho.
    """
    m = doy_to_month(d_train)
    env = np.stack([X_train[m == k].max(0) for k in range(1, 13)])            # 12 x 24
    night = env < 0.005
    ramp = np.abs(np.diff(X_train, axis=1)).max(0)
    return dict(env=env, night=night, ramp=ramp)


def valid_mask(X, doy, lim, tol=0.05):
    m = doy_to_month(doy) - 1
    env, night = lim["env"][m], lim["night"][m]
    ok_env = (X <= env * (1 + tol) + 0.01).all(1)
    ok_night = np.where(night, X < 0.02, True).all(1)
    ok_ramp = (np.abs(np.diff(X, axis=1)) <= lim["ramp"] * (1 + tol) + 0.01).all(1)
    return ok_env & ok_night & ok_ramp


def generate_valid(G, doy, lim, seed=0):
    """
    Gerar e VERIFICAR: para cada data pedida, gera até achar um dia fisicamente possível.
    (Gerar muitos candidatos não basta; é preciso selecionar os válidos.)
    """
    out = generate(G, len(doy), seed=seed * 1000, doy=doy)
    bad = ~valid_mask(out, doy, lim)
    for k in range(1, 30):
        if not bad.any():
            break
        idx = np.where(bad)[0]
        cand = generate(G, len(idx), seed=seed * 1000 + k, doy=doy[idx])
        ok = valid_mask(cand, doy[idx], lim)
        out[idx[ok]] = cand[ok]; bad[idx[ok]] = False
    return out


def monthly_energy_error(X, doy, X_ref, doy_ref):
    """Erro médio (kWh/kWp/dia) entre a energia média de cada mês gerada e a real."""
    m, mr = doy_to_month(doy), doy_to_month(doy_ref)
    e = [X[m == k].sum(1).mean() - X_ref[mr == k].sum(1).mean() for k in range(1, 13) if (m == k).any()]
    return float(np.sqrt(np.mean(np.square(e))))


def ramps(X):
    """Variações hora a hora só nas horas de sol (onde estão os 'artefatos' de um gerador)."""
    d = np.diff(X, axis=1)
    sun = (X[:, :-1] > 0.02) | (X[:, 1:] > 0.02)
    return d[sun]


def daily_features(X):
    """Resumo do dia: energia (kWh/kWp) e pico (kW/kWp) — o que importa para dimensionar bateria."""
    return np.stack([X.sum(1) / 10, X.max(1)], 1)


def roughness(X):
    """Aspereza: variação média da inclinação hora a hora (curvas lisas → valor baixo)."""
    return float(np.abs(np.diff(X, 2, axis=1)).mean())


def evaluate_set(name, Xs, ds, X_train, X_test, dt, lim, seed):
    """
    Compara o conjunto Xs (datas ds) com os dias reais de teste X_test (datas dt).
    Cada dia gerado tem a data do dia real correspondente, para comparar estação com estação.
    """
    Er, Es = X_test.sum(1), Xs.sum(1)
    d = nn_dist(Xs, X_train)
    with_date = lambda X, dd: np.concatenate([X, encode_doy(dd)], 1)
    return dict(
        conjunto=name,
        c2st_curva_pct=c2st_accuracy(X_test, Xs, seed=seed) * 100,
        c2st_dia_pct=c2st_accuracy(daily_features(X_test), daily_features(Xs), seed=seed) * 100,
        c2st_com_data_pct=c2st_accuracy(with_date(X_test, dt), with_date(Xs, ds), seed=seed) * 100,
        erro_energia_mensal=monthly_energy_error(Xs, ds, X_test, dt),
        aspereza=roughness(Xs),
        validos_fisicos_pct=float(valid_mask(Xs, ds, lim).mean() * 100),
        copias_pct=float((d < COPY_TOL).mean() * 100),
        ks_energia=ks_stat(Er, Es),
        ks_rampas=ks_stat(ramps(X_test), ramps(Xs)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="pvgis", choices=["pvgis", "test"])
    ap.add_argument("--runs", nargs="+", default=["outputs_s0"], help="treinos do GAN do artigo")
    ap.add_argument("--runs_cond", nargs="*", default=[], help="treinos do GAN condicional (extensão)")
    ap.add_argument("--out", default="validacao")
    a = ap.parse_args()
    import os; os.makedirs(a.out, exist_ok=True)

    # ---- 1. Vazamento: quão perto do treino fica o teste em cada divisão? ----
    X, _, years, doys = load_dataset(a.source, with_doy=True)
    tr_r, te_r = split_random(X)
    tr_y, te_y, d_train, d_test = split_by_year(X, years, extra=doys)
    leak = dict(
        dist_teste_treino_aleatoria=float(nn_dist(te_r, tr_r).mean()),
        dist_teste_treino_por_ano=float(nn_dist(te_y, tr_y).mean()),
        quase_copias_aleatoria_pct=float((nn_dist(te_r, tr_r) < COPY_TOL).mean() * 100),
        quase_copias_por_ano_pct=float((nn_dist(te_y, tr_y) < COPY_TOL).mean() * 100),
    )
    lim = physical_limits(tr_y, d_train)
    n = len(te_y)
    m_train, m_test = doy_to_month(d_train), doy_to_month(d_test)

    # ---- 2 a 5, para cada semente (GAN do artigo e, se houver, extensão condicional) ----
    rows, names = [], []
    def add(name, Xs, ds, Xt, dt, k):
        rows.append(evaluate_set(name, Xs, ds, tr_y, Xt, dt, lim, k))
        if name not in names: names.append(name)

    for k in range(len(a.runs)):
        rng = np.random.default_rng(k)
        perm = rng.permutation(n); h1, h2 = perm[: n // 2], perm[n // 2:]
        add("real × real", te_y[h2], d_test[h2], te_y[h1], d_test[h1], k)        # referência
        G = load_G(f"{a.runs[k]}/gan_solar.pt")
        X_gan = generate(G, n, seed=100 + k)          # GAN do artigo: não sabe a data
        add("GAN (artigo)", X_gan, d_test, te_y, d_test, k)
        add("GAN + filtro", generate_valid(G, d_test, lim, seed=k), d_test, te_y, d_test, k)
        if k < len(a.runs_cond):
            Gc = load_G(f"{a.runs_cond[k]}/gan_solar.pt")
            X_c = generate(Gc, n, seed=100 + k, doy=d_test)
            add("cGAN (extensão)", X_c, d_test, te_y, d_test, k)
            add("cGAN + filtro", generate_valid(Gc, d_test, lim, seed=k), d_test, te_y, d_test, k)
        # referência: sortear, para cada data, um dia de treino do MESMO mês
        boot = np.array([rng.choice(np.where(m_train == mm)[0]) for mm in m_test])
        add("sorteio (mesmo mês)", tr_y[boot], d_test, te_y, d_test, k)
        if k == 0:
            fig_ramps(te_y, X_gan, f"{a.out}/fig_rampas.png")
            if a.runs_cond:
                fig_monthly(te_y, d_test, {"GAN (artigo)": X_gan, "cGAN (extensão)": X_c}, f"{a.out}/fig_energia_mensal.png")

    # ---- agrega: média ± desvio entre sementes ----
    keys = ["c2st_curva_pct", "c2st_dia_pct", "c2st_com_data_pct", "erro_energia_mensal",
            "validos_fisicos_pct", "copias_pct", "aspereza", "ks_rampas"]
    summary = {}
    for name in names:
        sel = [r for r in rows if r["conjunto"] == name]
        summary[name] = {kk: [float(np.mean([r[kk] for r in sel])), float(np.std([r[kk] for r in sel]))] for kk in keys}
    res = dict(vazamento=leak, por_conjunto=summary, n_sementes=len(a.runs), detalhes=rows)
    json.dump(res, open(f"{a.out}/validacao.json", "w"), indent=2, ensure_ascii=False)

    print("\n1) VAZAMENTO (distância média teste → dia de treino mais parecido)")
    print(f"   divisão aleatória: {leak['dist_teste_treino_aleatoria']:.3f}   "
          f"por ano: {leak['dist_teste_treino_por_ano']:.3f}")
    print(f"\n2-5) MÉDIA ± DESVIO EM {len(a.runs)} SEMENTE(S)")
    for kk in keys:
        print(f"\n  {kk}")
        for name, sm in summary.items():
            m_, d_ = sm[kk]; print(f"    {name:22s} {m_:8.3f} ± {d_:.3f}")


def fig_monthly(X_test, d_test, gens, path):
    """Energia média por mês: real × geradores (todos com as datas dos dias reais)."""
    m = doy_to_month(d_test); ms = np.arange(1, 13)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ms, [X_test[m == k].sum(1).mean() for k in ms], "o-", c="#1f4e79", lw=2.5, label="real (2018–2020)")
    for (name, X), c in zip(gens.items(), ["#b0b0b0", "#e07b00"]):
        ax.plot(ms, [X[m == k].sum(1).mean() for k in ms], "o-", c=c, lw=2, label=name)
    ax.set_xticks(ms, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set(xlabel="mês", ylabel="energia média (kWh/kWp/dia)", title="Sazonalidade: só o cGAN sabe a data")
    ax.spines[["top", "right"]].set_visible(False); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_ramps(X_test, X_gan, path):
    """Distribuição das variações hora a hora: onde um gerador costuma deixar 'artefatos'."""
    r1, r2 = ramps(X_test), ramps(X_gan)
    bins = np.linspace(-0.6, 0.6, 60)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(r1, bins, density=True, alpha=.6, color="#1f4e79", label="real (anos de teste)")
    ax.hist(r2, bins, density=True, alpha=.6, color="#e07b00", label="GAN")
    ax.set(xlabel="variação de potência entre horas vizinhas (kW/kWp)", ylabel="densidade",
           title="Rampas hora a hora: o GAN deixa 'artefatos'?")
    ax.spines[["top", "right"]].set_visible(False); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
