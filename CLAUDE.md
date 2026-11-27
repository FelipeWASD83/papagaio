# CLAUDE.md, papagaio

Modelo de linguagem de brinquedo, feito do zero a pedido dele em 27/11/2026
("crie seu próprio modelo de ia, ele pode ser bem simplão, só precisa saber
falar"). Python + PyTorch, programa de terminal (sem atalho no Menu Iniciar e
sem atualizador, pela regra da raiz).

## Estrutura

- `papagaio/model.py`: GPT de caractere (tokenizador, blocos, geração, salvar e carregar).
- `papagaio/corpus.py`: lê `data/topics.txt` e `data/dialogues.txt` e sorteia o texto de treino.
- `papagaio/train.py`: treino (`python -m papagaio.train`), salva o melhor pela perda de validação.
- `papagaio/chat.py`: conversa (`python -m papagaio.chat`, `--diga` para teste sem interação).
- `checkpoints/papagaio.pt`: pesos em fp16 (~21 MB), **fora do git**, recriados pelo treino.
- `.venv/`: Python 3.13 com torch 2.11.0+cu128 (sm_120 da 5070 está na lista).

## Decisões

- **Texto de treino escrito à mão pelo Claude**, nada baixado: é o "seu próprio
  modelo" do pedido e evita baixar dataset de terceiros. Para ele falar melhor,
  o caminho é mais texto aqui, não modelo maior (o corpus é o gargalo).
- O texto do Papagaio não usa travessão nem mineirês (regra da raiz: é texto que ele lê).
- **Repositório público** (MIT, escolha dele em 27/11/2026). O que cita o nome
  dele ou o PC dele mora em `data/topics.local.txt` e `data/dialogues.local.txt`,
  fora do git; o `corpus.py` soma esses arquivos se existirem. Coisa pessoal
  nova vai lá, nunca nos arquivos públicos. Antes de cada push, passar a lista
  `clave/testes/privacidade-local.txt` nos arquivos do git.
- Caractere em vez de BPE: vocabulário pequeno e nenhuma dependência além do torch.
- Versão mora em `papagaio/__init__.py` e no topo do `CHANGELOG.md`.

## Medições (atualizar ao treinar de novo)

- 27/11/2026, RTX 5070, padrão (5000 passos, lote 64, 4 mi de letras): **~4 min**
  (223 a 260 s), GPU a 97% e ~4 GB de VRAM, perda de validação 0,153. A
  validação sai da mesma distribuição sorteada, então perda baixa quer dizer
  "decorou bem as falas", não "generaliza".
- Corpus público: 94 assuntos, cerca de 490 jeitos de perguntar, 340 respostas,
  26 conversas inteiras; a parte local soma 1 assunto, linhas em 3 e 2 conversas.
  Segundo treino (com a parte local): 222 s, perda 0,152.
- Comportamento conferido com frases fora do treino (`--diga`): saudação,
  "tudo bem" com o "e você?" encadeado, contar algo ("conta mais") e pergunta
  que não sabe ("não sei") saem certos na maioria; ainda troca de assunto às
  vezes (ex.: "quem inventou o avião?" → resposta de "contou algo"). É o
  tamanho dele: melhorar é escrever mais texto em `data/`.
