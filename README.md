# Papagaio

Uma IA de conversa minúscula, feita do zero: o código do modelo, o texto de
treino e o treino em si. Nada de modelo pronto, nada de API, nada baixado da
internet além do PyTorch. Ele só sabe bater papo em português, e mal, do jeito
que um modelo de 10 milhões de parâmetros consegue.

## Como usar

- **Conversar:** dois cliques no `chat.bat`. Digita, Enter, ele responde.
  `/limpar` esquece a conversa, `/sair` fecha.
- **Treinar de novo:** dois cliques no `train.bat` (uns minutos na RTX 5070).
  Sobrescreve `checkpoints/papagaio.pt`.
- **Ensinar coisa nova:** abre `data/topics.txt`, cria um bloco novo e treina
  de novo:

  ```
  ## nome_do_assunto
  > jeito de a pessoa perguntar
  > outro jeito de perguntar
  < uma resposta do Papagaio
  < outra resposta possível
  ```

  Conversas inteiras, com começo, meio e fim, vão no `data/dialogues.txt`
  (separadas por linha em branco).

  Coisa pessoal (teu nome, teu PC) vai em `data/topics.local.txt` e
  `data/dialogues.local.txt`, no mesmo formato: o treino lê se existirem e o
  git ignora. Bloco com o mesmo `## nome` de um que já existe soma linhas a ele.

Opções pelo terminal, de dentro da pasta:

```powershell
.venv\Scripts\python.exe -m papagaio.chat --temperatura 1.0
```

```powershell
.venv\Scripts\python.exe -m papagaio.chat --diga "oi" --diga "quem é você?"
```

```powershell
.venv\Scripts\python.exe -m papagaio.train --steps 8000
```

Temperatura mais alta deixa ele mais criativo (e mais doido); mais baixa deixa
mais repetitivo e certinho.

## O que ele é por dentro

Um transformer só de decoder (o mesmo tipo do GPT), que lê e escreve **uma
letra por vez**: 6 camadas, 6 cabeças de atenção, 384 de largura, janela de
256 letras. O texto de treino sai de 94 assuntos (quase 500 jeitos de
perguntar e 340 respostas), mais 26 conversas inteiras, sorteados em milhares de
conversas com a digitação "suja" do lado da pessoa (sem acento, sem
pontuação, caixa alta) pra ele aguentar o jeito que a gente digita.

O que ele **não** faz: não sabe fatos (fora meia dúzia que estão no texto),
não faz conta, não lembra de nada depois de fechar e não entende de verdade.
Ele aprendeu quais letras costumam vir depois de quais. Pergunta fora do que
ele viu sai resposta genérica ou sem pé nem cabeça.

## Instalação do zero

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

```powershell
.venv\Scripts\python.exe -m pip install numpy
```

Depois `train.bat`. Os pesos ficam fora do git (`checkpoints/`), porque saem
de novo do treino.
