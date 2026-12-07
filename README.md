# ☀️ GAN Solar Pelotas

**Generative Adversarial Nets aplicadas à geração de cenários de curva de geracao diaria sintéticas de energia solar fotovoltaica na cidade de Pelotas**

> Trabalho prático da disciplina de Redes Neurais, PPGC/UFPel, 2026
> Professor: **Anderson Ferrugem**
> Aluno: **Yuri Escobar Gayer**
> Artigo de referência: https://arxiv.org/abs/1406.2661 Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., & Bengio, Y. (2014). *Generative adversarial nets*. NeurIPS, 2672–2680.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yurigayer-debug/GAN_Solar_Pelotas/blob/main/GAN_Solar_Pelotas.ipynb)

## O problema

Para simular operaçoes de fluxo de energia em baterias e diferentes cenários de despacho de energia em nano e microrredes de energia conectado à rede da distribuidora, pode ser necessário analisar em  casos de projetos de cargas críticas testar diferentes curvas diarias de geração solar. Este prototipo treina um **GAN** com aproximadamente 15 anos de dados horários de Pelotas/RS para conseguir gerar dias sintéestatisticamente realistas e a brincadeira é tentar o discriminador tanto manual quando autmatizado conseguir identificar a diferença entre curva solar diaria gerada sintética ou curva obtida do site europeu PVGIS https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en

## Como funciona

```
ruído z ~ N(0, I) (32 dim) ──► GERADOR (MLP) ──► dia sintético (24 h, kW/kWp)
                                                        │
dia real (PVGIS) ──────────────────────────────► DISCRIMINADOR (MLP) ──► P(real)
```

| Item | Escolha | Por quê |
|---|---|---|
| Dados | PVGIS v5.2 (SARAH2), 1 kWp, 30°, norte, 14% perdas, 2005–2020 | Base pública com irradiância de satélite, cerca de 5.800 dias |
| Amostra | 1 dia = vetor de 24 valores em [0, 1] | Hora local (UTC−3) |
| Gerador | z(32) → 128 → 256 → 24, ReLU + Sigmoid | MLP, como no artigo |
| Discriminador | 24 → 256 → 128 → 1, LeakyReLU + Dropout 0,3 | Dropout, como no artigo |
| Perda | Minimax (Eq. 1) com G *non-saturating*: max log D(G(z)) | Sugerida na Seção 3 do artigo |
| Divisão | Treino 2005–2017, teste 2018–2020 (anos inteiros) | Dias vizinhos são parecidos; dividir por dia vaza informação |
| Treino | Algoritmo 1, k = 1, Adam (lr 2e-4, β1 = 0,5), batch 128, 300 épocas | O artigo usa SGD com momentum; Adam converge mais estável |

**Código próprio** (PyTorch), escrito a partir do artigo. Dados: © European Union, PVGIS ([re.jrc.ec.europa.eu/pvg_tools](https://re.jrc.ec.europa.eu/pvg_tools/)).

## Como executar

**Colab (recomendado):** abra `GAN_Solar_Pelotas.ipynb` e execute as células em ordem.

**Local:**
```bash
pip install -r requirements.txt
for s in 0 1 2; do python train.py --source pvgis --epochs 300 --seed $s --out outputs_s$s; done
for s in 0 1 2; do python train.py --source pvgis --epochs 300 --seed $s --cond --out outputs_c$s; done   # extensão cGAN
python evaluate.py --out outputs_s0                                   # figuras + metrics.json
python validate.py --runs outputs_s0 outputs_s1 outputs_s2 --runs_cond outputs_c0 outputs_c1 outputs_c2
python app.py --out outputs_s0                                        # app em http://127.0.0.1:7860 (outputs_c0 = cGAN com seletor de data)
```
Sem internet: use `--source test` (dados simulados, servem apenas para testar o código).

## Estrutura

| Arquivo | Conteúdo |
|---|---|
| `data.py` | Download do PVGIS e conversão em matriz dias × 24 h |
| `model.py` | Gerador e Discriminador do artigo + versões condicionais (extensão) |
| `train.py` | Algoritmo 1 do artigo |
| `evaluate.py` | Convergência, real vs. falso, estatísticas e teste de memorização |
| `validate.py` | Vazamento, classificador independente, validade física, sorteio histórico, 3 sementes |
| `app.py` | App Gradio: gerador, espaço latente e jogo "Qual é a falsa?" |
| `GAN_Solar_Pelotas.ipynb` | Notebook de execução ponta a ponta |

## Validação rigorosa (`validate.py`)

A avaliação inicial (D = 0,5, perfil médio, energia diária) deixava cinco brechas. Cada uma ganhou um teste:

| # | Brecha | Teste | Por que melhora |
|---|---|---|---|
| 1 | **Vazamento**: divisão aleatória por dia | Treino 2005–2017, teste 2018–2020 | Frentes frias e estações fazem dias vizinhos parecidos; anos inteiros de teste medem a generalização de verdade |
| 2 | **D = 0,5 não é juiz neutro**: D treina junto com G e tem Dropout | Classificador independente (C2ST, Lopez-Paz & Oquab, 2017) na curva e no resumo do dia | Um juiz que não participou do jogo; 50% = indistinguível |
| 3 | **Gerar ≠ gerar válido** | % de dias dentro do céu claro, com noite = 0 e rampas possíveis, + filtro que descarta os inválidos | Cenário fisicamente impossível estraga o dimensionamento de bateria |
| 4 | **Sem referência** | Sorteio de dias históricos | O sorteio é realista, mas é 100% cópia; mostra o que o GAN acrescenta |
| 5 | **Treino único** | 3 sementes, média ± desvio | GANs são instáveis (colapso de modo); o resultado precisa se repetir |

<!-- Substitua pelos números de validacao/validacao.json (dados PVGIS) -->
| Conjunto | C2ST curva (%) | C2ST dia (%) | Dias válidos (%) | Cópias (%) |
|---|---|---|---|---|
| Real × real (referência) | … | … | … | … |
| GAN | … | … | … | … |
| GAN + filtro físico | … | … | 100 | … |
| Sorteio histórico | … | … | 100 | 100 |

Com os dados de teste do repositório, o C2ST mostrou que o GAN acerta o **nível do dia** (energia e pico, ~65%) mas gera curvas **mais suaves** que as reais (~96% na curva hora a hora): faltam as rampas bruscas de nuvens passageiras (`validacao/fig_rampas.png`). O D = 0,5 do treino não revelava isso.

![Real vs. falso](outputs_s0/fig_real_vs_falso.png)
![Rampas](validacao/fig_rampas.png)

## Extensão: GAN condicional ao dia do ano (`--cond`)

O GAN do artigo recebe só o ruído z, então nao era conhecida a data, foi imple,mentado maneira de escolher.
A extensão (Mirza & Osindero, 2014) dá a G e a D a data como (sen, cos) do dia do ano, assim a curva de geracao diaria fica dentro da sazonalidade que ocorre devido a posicao da terra em relacão ao sol em diferentes épocas do ano.
| Mudança | Por que melhora |
|---|---|
| G(z, c) e D(x, c), c = (sen 2πd/365, cos 2πd/365) | O ano é um círculo: 31/dez fica ao lado de 1/jan |
| Falsos gerados com as **mesmas datas** do lote real | D só aprova se a curva combinar com a estação |
| Limites físicos **por mês** na validação | Um dia de julho com pico de verão deixa de passar |
| Métrica nova: erro da energia média mensal | Mede se a sazonalidade foi aprendida |

Com os dados de teste: o erro mensal caiu de **1,16 para 0,38 kWh/kWp/dia** (referência real × real: 0,34) e os dias válidos pelos limites do mês subiram de **64% para 90%**. A suavidade hora a hora (C2ST da curva ~96%) não muda: é um problema de arquitetura, não de condição.

![Energia mensal](validacao/fig_energia_mensal.png)

## Limitações e Trabalhos Futuros
- Cada dia é independente; sequências de dias (frentes frias ou frentes quentes por exemplo) exigiriam modelos temporais (TimeGAN).
- O MLP suaviza a curva hora a hora: rampas bruscas de nuvem ficam sub-representadas. Um discriminador convolucional (DCGAN 1D) ou perda espectral são caminhos.
- PVGIS é **modelado a partir de satélite**, não medido; validar com dados de inversores reais pode ser interessante.
- Treinado neste primeiro protótipo apenas para a cidade  Pelotas/RS: outros climas de diferentes cidades não foi implementado mas pode ficar legal.
