"""
app.py — Demonstração interativa do GAN Solar (Gradio).

Abas:
  1. Gerador de dias       -> gera N dias novos para um sistema de X kWp
  2. Espaço latente        -> interpola entre dois ruídos z (sol -> nuvem)
  3. Jogo: qual é a falsa? -> 3 dias reais + 1 do GAN; você tenta descobrir
Uso:  python app.py --out outputs_s0 [--share]      (GAN do artigo)
      python app.py --out outputs_c0 [--share]      (extensão: cGAN com seletor de data)
"""
import argparse, random
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

from model import sample_z, encode_doy
from evaluate import load_G

C_REAL, C_FAKE = "#1f4e79", "#e07b00"
HRS = np.arange(24)

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="outputs_s0"); ap.add_argument("--share", action="store_true")
args, _ = ap.parse_known_args()
G = load_G(f"{args.out}/gan_solar.pt")
X_TEST = np.load(f"{args.out}/X_test.npy")


COND = getattr(G, "cond", False)   # True quando o modelo é o GAN condicional (extensão)
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]


def gen(z, doy=196):
    """Inferência. No cGAN, doy = dia do ano pedido (padrão: 15/jul)."""
    with torch.no_grad():
        if COND:
            c = torch.tensor(encode_doy(np.full(len(z), int(doy))))
            return G(z, c).numpy()
        return G(z).numpy()


def doy_label(doy):
    import datetime as dt
    d = dt.date(2015, 1, 1) + dt.timedelta(days=int(doy) - 1)
    return f"{d.day}/{MESES[d.month - 1]}"


def z_from_seed(seed, n=1):
    return sample_z(n, generator=torch.Generator().manual_seed(int(seed)))


# ---------------- 1. Gerador ----------------
def gerar(n, seed, kwp, doy=196):
    X = gen(z_from_seed(seed, int(n)), doy) * kwp
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, c in enumerate(X):
        ax.plot(HRS, c, lw=2, alpha=.85, label=f"Dia {i+1}")
    ax.set(xlabel="hora", ylabel="potência (kW)", title=f"{int(n)} dias inventados pelo GAN — sistema de {kwp} kWp"
           + (f" — data: {doy_label(doy)}" if COND else ""))
    ax.grid(alpha=.3); ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    E = X.sum(1)
    tabela = [[f"Dia {i+1}", f"{e:.1f}", f"{c.max():.2f}"] for i, (e, c) in enumerate(zip(E, X))]
    resumo = f"**Energia total:** {E.sum():.1f} kWh · **média:** {E.mean():.1f} kWh/dia"
    return fig, tabela, resumo


# ---------------- 2. Espaço latente ----------------
def interpolar(seed_a, seed_b, t, doy=196):
    za, zb = z_from_seed(seed_a), z_from_seed(seed_b)
    ts = np.linspace(0, 1, 7)
    fig, ax = plt.subplots(figsize=(9, 4))
    for tt in ts:
        ax.plot(HRS, gen((1-tt)*za + tt*zb, doy)[0], c="gray", alpha=.25)
    ax.plot(HRS, gen(za, doy)[0], c=C_REAL, lw=1.5, ls="--", label=f"z_A (semente {int(seed_a)})")
    ax.plot(HRS, gen(zb, doy)[0], c="#2a9d8f", lw=1.5, ls="--", label=f"z_B (semente {int(seed_b)})")
    ax.plot(HRS, gen((1-t)*za + t*zb, doy)[0], c=C_FAKE, lw=3, label=f"(1−t)·z_A + t·z_B, t={t:.2f}")
    ax.set(xlabel="hora", ylabel="kW/kWp", ylim=(0, 1), title="Caminhando no espaço latente")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
    return fig


# ---------------- 3. Jogo ----------------
def nova_rodada(placar):
    reais = X_TEST[np.random.choice(len(X_TEST), 3, replace=False)]
    falsa = gen(sample_z(1), np.random.randint(1, 366))[0]
    pos = random.randrange(4)
    curvas = list(reais); curvas.insert(pos, falsa)
    fig, ax = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
    for i, c in enumerate(curvas):
        ax[i].plot(HRS, c, c="#444", lw=2); ax[i].set_title("ABCD"[i], fontsize=16, weight="bold")
        ax[i].set_xticks([0, 6, 12, 18, 23]); ax[i].grid(alpha=.3)
    fig.tight_layout()
    estado = dict(pos=pos, curvas=curvas, respondida=False)
    return fig, estado, "Qual das 4 curvas foi **inventada pelo GAN**?", placar


def responder(escolha, estado, placar):
    if not estado or estado["respondida"]:
        return gr.update(), estado, "Clique em **Nova rodada** primeiro.", placar
    acertou = "ABCD".index(escolha) == estado["pos"]
    placar = dict(acertos=placar["acertos"] + acertou, rodadas=placar["rodadas"] + 1)
    estado["respondida"] = True
    fig, ax = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
    for i, c in enumerate(estado["curvas"]):
        fake = i == estado["pos"]
        ax[i].plot(HRS, c, c=C_FAKE if fake else C_REAL, lw=2)
        ax[i].set_title(f"{'ABCD'[i]} — {'GAN' if fake else 'real'}", fontsize=14, weight="bold")
        ax[i].set_xticks([0, 6, 12, 18, 23]); ax[i].grid(alpha=.3)
    fig.tight_layout()
    msg = ("✅ Acertou!" if acertou else f"❌ Errou! A falsa era a **{'ABCD'[estado['pos']]}**.") + \
          f"  Placar: {placar['acertos']}/{placar['rodadas']} (chute puro = 25%)"
    return fig, estado, msg, placar


with gr.Blocks(title="GAN Solar Pelotas") as demo:
    gr.Markdown("# ☀️ GAN Solar Pelotas\nRede Adversária Generativa (Goodfellow et al., 2014) "
                "treinada com 16 anos de geração FV horária de Pelotas/RS (PVGIS).")
    with gr.Tab("1 · Gerador de dias"):
        with gr.Row():
            n = gr.Slider(1, 12, 5, step=1, label="Quantos dias gerar")
            seed = gr.Number(42, label="Semente do ruído z", precision=0)
            kwp = gr.Slider(1, 100, 5, step=0.5, label="Potência do sistema (kWp)")
        doy = gr.Slider(1, 365, 196, step=1, label="Dia do ano (cGAN: 1 = 1/jan, 196 = 15/jul)", visible=COND)
        b1 = gr.Button("Gerar ☀️", variant="primary")
        p1 = gr.Plot(); md1 = gr.Markdown()
        tb = gr.Dataframe(headers=["Dia", "Energia (kWh)", "Pico (kW)"])
        b1.click(gerar, [n, seed, kwp, doy], [p1, tb, md1])
    with gr.Tab("2 · Espaço latente"):
        with gr.Row():
            sa = gr.Number(1, label="Semente A", precision=0)
            sb = gr.Number(7, label="Semente B", precision=0)
        t = gr.Slider(0, 1, 0, step=0.05, label="t (arraste!)")
        doy2 = gr.Slider(1, 365, 196, step=1, label="Dia do ano (cGAN)", visible=COND)
        p2 = gr.Plot()
        for comp in (sa, sb, t, doy2):
            comp.change(interpolar, [sa, sb, t, doy2], p2)
    with gr.Tab("3 · Jogo: qual é a falsa?"):
        placar = gr.State(dict(acertos=0, rodadas=0)); estado = gr.State(None)
        b3 = gr.Button("Nova rodada 🎲", variant="primary")
        p3 = gr.Plot(); md3 = gr.Markdown()
        esc = gr.Radio(list("ABCD"), label="Minha aposta")
        b4 = gr.Button("Responder")
        b3.click(nova_rodada, placar, [p3, estado, md3, placar])
        b4.click(responder, [esc, estado, placar], [p3, estado, md3, placar])

if __name__ == "__main__":
    demo.launch(share=args.share)
