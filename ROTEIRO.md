# Roteiro de gravação: GAN Solar Pelotas

Duração prevista: **cerca de 13 min** (limite: 15 min). 17 slides, sendo 8 com prints da bancada.

## Como a apresentação está organizada

1. **Slides 1–5 (3 min 50 s):** problema, ideia do artigo, minimax e implementação.
2. **Slides 6–14 (6 min):** a bancada, tela a tela, com prints. Os prints explicam o que cada tela mostra.
3. **Slide 15 (2 min 10 s):** demonstração ao vivo, para provar que roda: Colab e bancada.
4. **Slides 16–17 (1 min 05 s):** conclusão e referências.

## Antes de gravar (checklist)

**Modelo real**
- [ ] Rodar o notebook no Colab com o PVGIS: 3 treinos do GAN, 3 do cGAN e `validate.py`
- [ ] Me enviar `outputs_s0/gan_solar.pt`, `outputs_c0/gan_solar.pt` e os `train_log.json` para eu atualizar a bancada e **refazer os 8 prints** com o modelo real
- [ ] Se não der tempo: manter os prints atuais e dizer que a bancada usa o modelo de validação do código (a frase já está no slide 6)
- [ ] Conferir se os números citados nas falas dos slides 7 a 14 batem com os prints novos
- [ ] Capa e referências: trocar `[SEU_USUARIO]` e `[nome da disciplina]`

**Telas abertas**
- [ ] Slides em modo apresentação (▶)
- [ ] Colab com o treino já executado, rolado até a célula 2
- [ ] Bancada na aba **Gerar dias**, modelo **cGAN**, 15 jan, 5 dias, 5 kWp, semente 42
- [ ] Zoom do navegador em 125%; notificações desligadas; microfone testado

**Gravação em 3 blocos**
1. Slides 1 a 14: cerca de 9 min 50 s (pode ser dividido em 1–5 e 6–14)
2. Demonstração ao vivo: cerca de 2 min 10 s
3. Slides 16 e 17: cerca de 1 min

**Frase-resumo:** “o critério do artigo, D = 0,5, é necessário, mas não suficiente.”

---


## Slide 1 · 0:00–0:20: GAN Solar Pelotas

Olá, eu sou o Yuri Escobar Gayer. Neste trabalho eu implementei o GAN, do artigo de Goodfellow e colegas, de 2014, e usei para gerar dias sintéticos de geração solar em Pelotas. O código é todo meu, em PyTorch, e o link do repositório está aqui na capa.


## Slide 2 · 0:20–1:00: Simular uma microrrede exige milhares de dias de sol, e a história só nos dá alguns

O problema: para dimensionar uma bateria ou testar o controle de uma microrrede, eu preciso simular muitos dias de sol. Mas o histórico é limitado: são 16 anos, uns 5.800 dias, e toda simulação repete os mesmos dias. A proposta é um modelo que aprende como é um dia em Pelotas e inventa dias novos. Escolhi o GAN porque ele aprende a distribuição inteira, sem eu supor nenhuma forma estatística.


## Slide 3 · 1:00–1:55: Dois modelos jogando um contra o outro

A ideia do artigo é um jogo entre duas redes. O gerador é o falsificador: recebe 32 números aleatórios e transforma numa curva de 24 horas. O discriminador é o perito: recebe dias reais e dias falsos e tenta dizer qual é qual. Um detalhe importante: o gerador nunca vê um dado real. Ele aprende só pelo gradiente que vem do discriminador. Os dois melhoram juntos, até o discriminador não conseguir fazer melhor que um chute.


## Slide 4 · 1:55–2:55: Uma função valor, dois objetivos opostos

Formalmente é este minimax: o discriminador maximiza a função valor, o gerador minimiza. Usei duas coisas do próprio artigo. Primeira, o truque da seção 3: no começo o discriminador rejeita tudo e o gradiente do gerador some; então o gerador maximiza log D de G de z. Segunda, o Teorema 1: o ótimo acontece quando a distribuição gerada é igual à real, e aí D vale meio e a perda do discriminador vale 2 ln 2, cerca de 1,386. Guardem esse número.


## Slide 5 · 2:55–3:50: Fiel ao artigo, adaptado ao problema

Na implementação segui o artigo de perto. Os dados vêm do PVGIS e são estimados por satélite, não medidos no local. Cada amostra é um dia de 24 valores. Gerador e discriminador são perceptrons multicamadas, como no artigo, e o discriminador tem dropout, também como no artigo. Separei os anos de 2018 a 2020 inteiros para teste, para não haver vazamento entre dias vizinhos, e repito o treino com três sementes. Como extensão, o GAN condicional de Mirza e Osindero, também de 2014: gerador e discriminador recebem a data. A única troca em relação ao artigo é o otimizador, Adam no lugar de SGD, por estabilidade.


## Slide 6 · 3:50–4:20: Uma bancada para ver o GAN por dentro

Para mostrar o modelo funcionando, construí uma bancada. Ela carrega os pesos treinados em PyTorch e roda o gerador e o discriminador direto no navegador; conferi que dão os mesmos valores do Python. São cinco abas, e vou passar por cada uma.


## Slide 7 · 4:20–5:05: O cGAN sabe a estação

Primeira aba. Mesma semente, mesmo sistema de 5 kWp, só mudo a data. Em 15 de janeiro, 31,6 kWh por dia; em 15 de julho, 13,7: menos da metade. Isso é a extensão condicional: o gerador recebe a data junto com o ruído. A faixa clara atrás das curvas é o limite físico de céu claro daquele mês, tirado só dos anos de treino; dias que passam dele são descartados pelo filtro.


## Slide 8 · 5:05–5:40: O Teorema 1 na tela: o jogo chega ao equilíbrio

Aba Treino, com o histórico real das 150 épocas. À esquerda, a saída do discriminador para dados reais e para dados gerados: as duas linhas se encontram em 0,5. À direita, a perda do discriminador estabiliza exatamente na linha de 2 ln 2, o valor do ótimo global no Teorema 1. Guardem a ressalva da direita: isso mostra que este discriminador parou de separar, mas não prova sozinho que as curvas são boas.


## Slide 9 · 5:40–6:10: Os mesmos 8 ruídos z em duas épocas

Ainda na aba Treino, a saída do gerador para os mesmos 8 ruídos. Na época 5, as 8 entradas diferentes geram praticamente a mesma curva: é o colapso de modo, que o artigo cita como limitação. A bancada detecta isso sozinha pela diferença entre as curvas. Na época 150, a diversidade aparece: dias de sol, parciais e nublados.


## Slide 10 · 6:10–6:35: Do dia de sol ao dia encoberto, sem saltos

Aba Espaço latente. A semente 130 gera um dia de sol, a 30 um dia encoberto. Misturando os dois ruídos, a curva passa de um para o outro de forma contínua. Isso indica que o gerador aprendeu um espaço suave de tipos de dia, e não decorou dias do treino.


## Slide 11 · 6:35–7:10: D(x) diz “não sei”; o juiz diz “falso”

Voltando à tabela da aba Gerar dias, há duas colunas que contam a história principal. D de x é o que o discriminador do próprio GAN acha de cada dia: 0,5, ele não sabe dizer. A coluna Juiz é um classificador que eu treinei depois, fora do jogo: ele dá quase zero, ou seja, reconhece os dias como sintéticos. Por que esse juiz existe? É o próximo slide.


## Slide 12 · 7:10–8:10: A avaliação simples tinha cinco brechas

Até aqui, a avaliação clássica. Mas ela tinha cinco brechas, e eu fechei cada uma. Vazamento: os dias de teste eram sorteados, e uma frente fria dura vários dias; agora anos inteiros ficam de fora. Juiz: D igual a 0,5 não é neutro, porque o discriminador treina junto e tem dropout; então treinei um classificador novo, depois, só para separar real de falso. Física: cada dia passa por um teste de céu claro, noite e rampas. Referência: comparei com sortear dias do passado. E repeti tudo com três sementes. O juiz independente é a peça mais importante, e o teste cego mostra por quê.


## Slide 13 · 8:10–8:55: O discriminador chuta, o juiz acerta

Aba Teste cego. Três curvas são dias reais de anos que o modelo não viu, uma é sintética. Você, o discriminador e o juiz jogam a mesma rodada. Chutando, acerta-se 25%. Em 200 rodadas simuladas, o discriminador do GAN acerta 23%, com p-valor de 0,73: para ele, as curvas são indistinguíveis. O juiz acerta 99%: ele percebe que as curvas sintéticas são suaves demais.


## Slide 14 · 8:55–9:50: Onde o modelo acerta e onde ainda falha

Aba Validação: um dia gerado para cada data dos anos de teste. O que o modelo acerta: com a extensão condicional, a sazonalidade e os limites físicos; o erro mensal cai de 1,17 para 0,49 kWh por kWp por dia, e no gráfico a linha laranja segue a azul, enquanto o GAN do artigo, em cinza, fica achatado. O que ainda falha: as rampas bruscas de nuvem, 4% nos dias reais contra 0,2% nos gerados. É exatamente o que o juiz detecta.


## Slide 15 · 9:50–12:00: Agora, ao vivo

TROCAR PARA A GRAVAÇÃO DE TELA. Total: 2 min 10 s. Os slides já explicaram cada tela; aqui o objetivo é provar que roda.

**(1)** COLAB, 60 s. Célula 2: “dias reais de Pelotas, n dias por 24 horas”. Célula 3, log do treino: “D real e D falso indo para 0,50, perda de D em 1,386”. Célula 5: “entrada, este vetor z; saída, estas 24 horas; este dia rendeu X kWh por kWp”.

**(2)** BANCADA, 70 s. Aba Gerar dias: arrastar a data de janeiro para julho e mostrar a energia caindo; clicar em Nova semente duas vezes. Aba Teste cego: jogar uma rodada ao vivo e depois clicar em Simular 200 rodadas, lendo o placar do discriminador e do juiz.
VOLTAR AOS SLIDES.


## Slide 16 · 12:00–12:55: O critério do artigo é necessário, mas não suficiente

Para fechar. A principal conclusão: o critério do artigo, o discriminador em 0,5, é necessário, mas não suficiente. Ele foi atingido, mas um juiz independente ainda reconhece as curvas sintéticas, porque elas são suaves demais. Isso é coerente com o que o próprio artigo admite: o GAN não tem uma representação explícita da distribuição, e avaliar é difícil. No impacto prático, o cGAN já gera cenários por data para dimensionar baterias pelo pior mês. Os próximos passos: um discriminador convolucional para as rampas de nuvem, sequências de vários dias, e validação com dados medidos de inversores.


## Slide 17 · 12:55–13:05: Obrigado!

As referências estão aqui e o código está no repositório, com o notebook para reproduzir tudo. Obrigado.
