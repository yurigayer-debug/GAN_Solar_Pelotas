# GAN Solar Pelotas

**Redes Adversariais Generativas aplicadas à geração de curvas diárias sintéticas de energia solar fotovoltaica em Pelotas/RS**

Trabalho prático da disciplina de Redes Neurais, PPGC/UFPel, 2026

Professor: **Anderson Ferrugem** 

Aluno: **Yuri Escobar Gayer**

Artigo de referência: Goodfellow, I. et al. (2014). *Generative Adversarial Nets*. NeurIPS, 2672–2680. [arXiv:1406.2661](https://arxiv.org/abs/1406.2661)

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yurigayer-debug/GAN_Solar_Pelotas/blob/main/GAN_Solar_Pelotas.ipynb)

**Vídeo da apresentação:** [inserir link] · **Bancada interativa:** [inserir link público]

---

## Resultado em 30 segundos

Treinei o GAN do artigo com 16 anos de dados horários de geração solar de Pelotas. No fim do treino, o discriminador dá 0,5 para tudo, que é o equilíbrio do Teorema 1. Mesmo assim, um classificador independente, treinado depois e fora do jogo, ainda reconhece **96% das curvas sintéticas**.

> **Conclusão:** o critério do artigo (D = 0,5) é **necessário, mas não suficiente** para dizer que os dados gerados são indistinguíveis dos reais.

![Curvas reais e sintéticas lado a lado](resultados/gan_real_vs_falso.png)
*Linha de cima: dias reais do PVGIS. Linha de baixo: dias gerados pelo GAN. Energia e pico batem; o gerador denuncia-se pelo serrilhado hora a hora.*

---

## 1. O problema

Para dimensionar baterias e testar o despacho de energia em nano e microrredes com cargas críticas, é preciso simular muitos dias de geração solar, inclusive dias raros. A série histórica tem só cerca de 5.800 dias.

Este projeto treina um GAN para **gerar dias novos e estatisticamente realistas** a partir dos dados horários do [PVGIS](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en) para Pelotas. Um teste cego mede se um discriminador, uma pessoa e um juiz independente conseguem identificar qual curva é sintética.

---

## 2. Como funciona um GAN

### A intuição

Dois modelos jogam um contra o outro:

- o **gerador (G)** é um falsificador: recebe ruído aleatório e tenta produzir um dia de geração solar que pareça real;
- o **discriminador (D)** é um perito: recebe um dia e diz a probabilidade de ele ser real.

D aprende a separar real de falso. G aprende, pelos gradientes de D, a enganá-lo. O jogo termina quando D não consegue mais separar e passa a responder 0,5 para tudo.

```
                ┌──────────────────────── gradiente: "como enganar D" ────────────┐
                ▼                                                                 │
 ruído z (32) ─► GERADOR G ─► dia sintético (24 h) ─┐                              │
                                                    ├─► DISCRIMINADOR D ─► P(real) ┘
 dia real do PVGIS (24 h) ──────────────────────────┘

 Extensão cGAN: a data c = (sen, cos do dia do ano) entra em G e em D.
```

### A matemática (Eq. 1 do artigo)

$$\min_G \max_D \; \mathbb{E}_{x\sim p_{dados}}[\log D(x)] + \mathbb{E}_{z\sim p_z}[\log(1 - D(G(z)))]$$

Na prática, G maximiza log D(G(z)) (versão *non-saturating*, sugerida na Seção 3 do artigo), que dá gradientes mais fortes no início do treino.

**Como reconhecer o equilíbrio no log.** O Teorema 1 diz que, no ótimo, D(x) = 1/2 para todo x. Então a perda de D vale −2·ln(1/2) = **2·ln 2 ≈ 1,386**, e a perda de G vale ln 2 ≈ 0,693. Ver esses dois números no treino é ver o teorema acontecer.

![Perdas e saída do discriminador ao longo de 300 épocas](resultados/cgan_convergencia.png)
*Treino real (cGAN, semente 0). Depois de oscilar nas primeiras 50 épocas, a perda de D estaciona em 1,386, a de G em 0,693, e D(x real) e D(G(z)) se encontram em 0,5.*

### A implementação

Implementação própria em PyTorch, seguindo o Algoritmo 1 do artigo.

| Item | Escolha | Por quê |
|---|---|---|
| Dados | PVGIS v5.2 (SARAH-2, ~5 km), 1 kWp, 30°, voltado ao norte, 14% de perdas, 2005–2020 | Base pública de irradiância estimada por satélite |
| Amostra | 1 dia = vetor de 24 valores em [0, 1] (kW/kWp), hora local UTC−3 | A forma do dia é o que importa para a bateria |
| Gerador | z(32) → 128 → 256 → 24, ReLU + Sigmoid | MLP, como no artigo; a Sigmoid limita a saída a [0, 1] |
| Discriminador | 24 → 256 → 128 → 1, LeakyReLU + Dropout 0,3 | Dropout, como no artigo |
| Divisão | Treino 2005–2017, teste 2018–2020 (anos inteiros) | Dias vizinhos são parecidos; dividir por dia vaza informação |
| Treino | Algoritmo 1, k = 1, Adam (lr 2·10⁻⁴, β₁ = 0,5), lote 128, 300 épocas, 3 sementes | O artigo usa SGD com momentum; Adam é mais estável |

### Extensão: GAN condicional à data (cGAN)

O GAN do artigo recebe só o ruído z, então não sabe em que época do ano está. A extensão de Mirza & Osindero (2014) entrega a data a G e a D:

| Mudança | Por que melhora |
|---|---|
| G(z, c) e D(x, c), com c = (sen 2πd/365, cos 2πd/365) | O ano é um círculo: 31/dez fica ao lado de 1/jan |
| Falsos gerados com as **mesmas datas** do lote real | D só aprova uma curva se ela combinar com a estação |
| Limites físicos **por mês** na validação | Um dia de julho com pico de verão deixa de passar |
| Métrica de erro da energia média mensal | Mede se a sazonalidade foi aprendida |

---

## 3. Como executar

**Colab (recomendado):** clique no selo acima, ative a GPU (Ambiente de execução → Alterar o tipo → T4) e execute as seções em ordem. Leva cerca de 15 minutos.

**Conferência rápida:** na seção 3 do notebook, a energia média dos dados deve dar **cerca de 3,8 kWh/kWp/dia**. Um valor perto de 2,5 indica painéis voltados para o sul (configuração errada).

**Local:**
```bash
pip install -r requirements.txt
for s in 0 1 2; do python train.py --source pvgis --epochs 300 --seed $s --out outputs_s$s; done
for s in 0 1 2; do python train.py --source pvgis --epochs 300 --seed $s --cond --out outputs_c$s; done   # extensão cGAN
python evaluate.py --out outputs_s0                                   # figuras + metrics.json
python validate.py --runs outputs_s0 outputs_s1 outputs_s2 --runs_cond outputs_c0 outputs_c1 outputs_c2
python app.py --out outputs_c0                                        # app em http://127.0.0.1:7860
```
Sem internet, use `--source test` (dados simulados, só para testar o código). Os números variam um pouco entre sementes; por isso a tabela traz média ± desvio.

### Estrutura

| Arquivo | Conteúdo |
|---|---|
| `data.py` | Download do PVGIS e conversão em matriz dias × 24 h |
| `model.py` | Gerador e discriminador do artigo + versões condicionais |
| `train.py` | Algoritmo 1 do artigo |
| `evaluate.py` | Convergência, real × falso, estatísticas e teste de memorização |
| `validate.py` | Vazamento, juiz independente, validade física, sorteio histórico, 3 sementes |
| `app.py` | App Gradio: gerador, espaço latente e jogo "Qual é a falsa?" |
| `GAN_Solar_Pelotas.ipynb` | Execução ponta a ponta no Colab |
| `resultados/` | Figuras e métricas do treino com os dados reais |

---

## 4. A bancada interativa

Os pesos treinados em PyTorch foram exportados (quantizados em int8) para uma página que roda o gerador, o discriminador e o juiz direto no navegador. Para o mesmo dia, D(x) dá 0,511 na bancada e 0,511 no PyTorch. São cinco abas:

| Aba | O que mostra |
|---|---|
| Gerar dias | Escolha data, potência e semente; o cGAN gera dias novos, com D(x) e juiz para cada um |
| Treino | O jogo minimax época a época e a saída do gerador para 8 ruídos fixos |
| Espaço latente | Caminhar entre dois ruídos z, de um dia de sol a um dia encoberto |
| Teste cego | Você, o discriminador e o juiz tentam achar a curva sintética entre quatro |
| Validação | Comparação com os anos de teste 2018–2020 |

![Visão geral da bancada](imagens/bancada/geral.png)

**O cGAN sabe a estação.** Mesma semente e mesmo sistema de 5 kWp, só mudando a data: 28,0 kWh/dia em 15 de janeiro e 16,2 em 15 de julho. A faixa bege é o limite de céu claro do mês, tirado só dos anos de treino.

| 15 de janeiro | 15 de julho |
|---|---|
| ![Dias gerados para 15 de janeiro](imagens/bancada/gerar_jan.png) | ![Dias gerados para 15 de julho](imagens/bancada/gerar_jul.png) |

**Colapso de modo, que o artigo cita como limitação.** Os mesmos 8 ruídos z geram praticamente a mesma curva na época 5 (diferença média de 0,010 kW/kWp) e tipos de dia diferentes na época 300 (0,057).

| Época 5 | Época 300 |
|---|---|
| ![Oito curvas iguais na época 5](imagens/bancada/gerador_ep5.png) | ![Oito curvas diferentes na época 300](imagens/bancada/gerador_ep300.png) |

**Espaço latente contínuo.** Interpolando z(t) = (1 − t)·z_A + t·z_B, a curva passa de um dia de sol (semente 382) a um dia encoberto (semente 301) sem saltos: o gerador aprendeu tipos de dia, não decorou dias do treino.

![Interpolação no espaço latente](imagens/bancada/latente.png)

**Teste cego.** Três curvas reais de 2018–2020 e uma sintética. Em 200 rodadas, o discriminador acerta 41% (o chute dá 25%) e o juiz independente acerta 97%. Na rodada abaixo, a sintética (D) se destaca pelo serrilhado.

![Teste cego com placar do discriminador e do juiz](imagens/bancada/cego.png)

---

## 5. Validação

### Por que D = 0,5 não basta

A avaliação inicial (D = 0,5, perfil médio, energia diária) deixava cinco brechas. Cada uma ganhou um teste:

| # | Brecha | Teste | Por que melhora |
|---|---|---|---|
| 1 | **Vazamento**: divisão aleatória por dia | Treino 2005–2017, teste 2018–2020 | Frentes frias e estações tornam dias vizinhos parecidos; anos inteiros de teste medem a generalização de verdade |
| 2 | **D não é juiz neutro**: treina junto com G e tem Dropout | Classificador independente (C2ST, Lopez-Paz & Oquab, 2017) | Um juiz que não participou do jogo; 50% = indistinguível |
| 3 | **Gerar ≠ gerar válido** | Teste de céu claro, noite = 0 e rampas possíveis + filtro | Um cenário impossível estraga o dimensionamento de bateria |
| 4 | **Sem referência** | Sorteio de dias históricos do mesmo mês | O sorteio é realista, mas é 100% cópia; mostra o que o GAN acrescenta |
| 5 | **Treino único** | 3 sementes, média ± desvio | GANs são instáveis (colapso de modo); o resultado precisa se repetir |

### Resultados

Treino no Colab com os dados PVGIS de Pelotas, 300 épocas, média de 3 sementes, teste em 2018–2020.

| Conjunto | Juiz na curva (%) ↓ | Juiz em energia e pico (%) ↓ | Dias válidos (%) ↑ | Erro mensal (kWh/kWp/dia) ↓ | Cópias do treino (%) ↓ |
|---|---|---|---|---|---|
| Real × real (referência) | 51,2 ± 2,2 | 51,4 ± 3,5 | 99,9 | 0,36 | 1,5 |
| GAN (artigo) | 96,2 ± 0,5 | **60,2 ± 1,7** | 57,1 ± 10,6 | 0,82 | **0,0** |
| GAN + filtro físico | 96,4 ± 0,9 | 65,1 ± 1,3 | 99,9 | 1,13 | 0,1 |
| cGAN (extensão) | **95,3 ± 0,6** | 61,8 ± 9,5 | 83,2 ± 13,8 | **0,32 ± 0,15** | **0,0** |
| cGAN + filtro físico | 95,3 ± 0,9 | 61,7 ± 8,2 | **100** | 0,40 | **0,0** |
| Sorteio histórico (mesmo mês) | 52,1 ± 1,0 | 50,4 ± 1,2 | 100 | 0,26 | 100 |

*Juiz = acurácia de um classificador independente (C2ST). 50% significa indistinguível; 100% significa que separa tudo. Em negrito, o melhor valor entre os modelos gerativos.*

### Como ler a tabela

- **No fim do treino**, D(real) = D(falso) = 0,50 e a perda de D = 1,386: o equilíbrio do Teorema 1 foi atingido nos 6 treinos.
- **Energia e pico do dia estão certos:** com só esses dois números, o juiz acerta cerca de 60%, perto do chute.
- **A sazonalidade vem com o cGAN:** o erro mensal cai de 0,82 para 0,32 kWh/kWp/dia, o mesmo nível da diferença entre dois grupos de anos reais (0,36).
- **A forma hora a hora ainda denuncia o gerador** (juiz em cerca de 96%). As curvas geradas saem serrilhadas: rampas bruscas (|Δ| > 0,25 kW/kWp) em 11 a 17% das horas, contra 8% nos dias reais. Os dias reais concentram as rampas perto de ±0,2, a subida e a descida regulares de um dia de céu claro.
- **Por que o filtro piora o erro mensal do GAN (0,82 → 1,13)?** Sem saber a data, o GAN só passa no limite de cada mês com dias nublados, que cabem em qualquer envelope. O filtro conserta a física, mas puxa a energia para baixo em todos os meses (no inverno, de cerca de 3,6 para 1,4 kWh/kWp/dia). É mais um motivo para condicionar na data: com o cGAN, o filtro quase não altera a energia (0,32 → 0,40).
- **Nenhum modelo copia o treino** (0% de quase cópias), ao contrário do sorteio histórico.

![Distribuição das rampas entre horas vizinhas](resultados/fig_rampas.png)
*Rampas entre horas vizinhas. Os dias reais (azul) têm picos em ±0,2; o gerador (laranja) concentra mais rampas perto de zero e nas pontas, com mais valores extremos.*

![Energia média por mês](resultados/fig_energia_mensal.png)
*Energia média por mês. O GAN do artigo (cinza) fica achatado porque não sabe a data; o cGAN (laranja) acompanha a estação.*

---

## 6. Limitações e trabalhos futuros

- **Forma hora a hora:** o MLP trata as 24 horas como números soltos e não aprende a regularidade da curva de céu claro. Um discriminador convolucional 1D (DCGAN) ou uma perda espectral são caminhos.
- **Dias independentes:** sequências de dias (frentes frias, períodos nublados) exigiriam modelos temporais, como o TimeGAN.
- **Dados modelados:** o PVGIS é estimado a partir de satélite, não medido. Validar com dados de inversores reais é o próximo passo.
- **Um único local:** o protótipo foi treinado só para Pelotas/RS. Outros climas exigem novo treino ou condicionar também na localização.

---

## Glossário

| Termo | Significado |
|---|---|
| **kWp** | Quilowatt-pico: potência nominal do sistema fotovoltaico. Os dados estão normalizados para 1 kWp. |
| **C2ST** | *Classifier Two-Sample Test*: treina um classificador novo para separar real de gerado; 50% de acerto = indistinguível. |
| **Colapso de modo** | O gerador acha uma saída que engana D e passa a repeti-la para qualquer ruído z. |
| **cGAN** | GAN condicional: G e D recebem uma informação extra (aqui, a data). |
| **Filtro físico** | Descarta dias acima do céu claro do mês, com geração à noite ou com rampas impossíveis. |
| **Espaço latente** | O espaço do ruído z; caminhar entre dois z mostra se o gerador aprendeu transições suaves entre tipos de dia. |

## Referências

- Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., & Bengio, Y. (2014). Generative adversarial nets. *NeurIPS*, 2672–2680.
- Mirza, M., & Osindero, S. (2014). Conditional generative adversarial nets. *arXiv:1411.1784*.
- Lopez-Paz, D., & Oquab, M. (2017). Revisiting classifier two-sample tests. *ICLR*.
- Comissão Europeia, Joint Research Centre. PVGIS v5.2, base de radiação SARAH-2.
