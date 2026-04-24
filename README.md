# API de Recomendação de Livros com Machine Learning

Desafio técnico da **L5 Networks** para desenvolvimento de uma API REST com Flask e Machine Learning.

API REST construída com Flask para cadastro de usuários, avaliação de livros e geração de recomendações personalizadas com `scikit-learn`.

---

## Tecnologias

- Python 3.8+
- Flask
- requests
- scikit-learn
- NumPy
- pytest
- Dados mantidos em memória

---

## Como executar

**1. Crie e ative o ambiente virtual:**

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS
```

**2. Instale as dependências:**

```bash
pip install -r requirements.txt
```

**3. Inicie a aplicação:**

```bash
python app.py
```

Disponível em `http://127.0.0.1:5000`.

Na inicialização, a aplicação tenta buscar livros na Google Books API. Se a busca falhar, continua com uma base local de apoio com mais de 30 títulos.

---

## Testes

```bash
python -m pytest
```

Cobrem os fluxos principais: cadastro de usuário, listagem de livros, avaliação, geração de recomendação e validação de nota fora do intervalo permitido.

---

## Endpoints

### `POST /register` — Cadastrar usuário

**Requisição:**
```json
{
  "nome": "João",
  "genero_preferido": "Romance"
}
```

**Resposta:**
```json
{
  "user_id": "1"
}
```

---

### `GET /books` — Listar livros

**Resposta:**
```json
[
  {
    "book_id": "abc123",
    "titulo": "Dom Casmurro",
    "autores": ["Machado de Assis"],
    "generos": ["Romance", "Clássico"]
  }
]
```

---

### `POST /rate` — Avaliar livro

**Requisição:**
```json
{
  "user_id": "1",
  "book_id": "abc123",
  "nota": 5
}
```

**Resposta:**
```json
{
  "mensagem": "Avaliação registrada com sucesso."
}
```

Regras de validação:
- `user_id` deve existir
- `book_id` deve existir na lista de livros
- `nota` deve ser um inteiro entre 1 e 5
- Se o usuário já avaliou o livro, a nota é atualizada
- O modelo é re-treinado após cada avaliação

---

### `GET /recommend/<user_id>` — Receber recomendação

**Resposta:**
```json
{
  "book_id": "def456",
  "titulo": "Orgulho e Preconceito",
  "autores": ["Jane Austen"],
  "generos": ["Romance"],
  "nota_prevista": 4.8
}
```

Retorna apenas livros que o usuário ainda não avaliou.

---

### `GET /user-ratings/<user_id>` — Listar avaliações do usuário (opcional)

**Resposta:**
```json
[
  {
    "nota": 5,
    "livro": {
      "book_id": "abc123",
      "titulo": "Dom Casmurro",
      "autores": ["Machado de Assis"],
      "generos": ["Romance", "Clássico"]
    }
  }
]
```

---

## Exemplos com curl

```bash
# Cadastrar usuário
curl -X POST http://127.0.0.1:5000/register \
  -H "Content-Type: application/json" \
  -d "{\"nome\":\"Larissa\",\"genero_preferido\":\"Fantasy\"}"

# Listar livros
curl http://127.0.0.1:5000/books

# Avaliar um livro
curl -X POST http://127.0.0.1:5000/rate \
  -H "Content-Type: application/json" \
  -d "{\"user_id\":\"1\",\"book_id\":\"fallback-009\",\"nota\":5}"

# Receber recomendação
curl http://127.0.0.1:5000/recommend/1

# Listar avaliações
curl http://127.0.0.1:5000/user-ratings/1
```

---

## Como o modelo funciona

O projeto utiliza `KNeighborsRegressor` do scikit-learn para prever a nota que um usuário daria a livros ainda não avaliados.

**Features extraídas por livro:**

| Feature | Descrição |
|---|---|
| `preferencia_usuario_presente` | Indica se o gênero preferido do usuário aparece nos gêneros do livro |
| `quantidade_generos` | Quantidade de categorias do livro |
| `quantidade_autores` | Quantidade de autores |
| `genero=<nome>` | One-hot encoding dos gêneros do livro |

O `DictVectorizer` converte essas informações em uma matriz numérica antes do treino.

**O modelo é treinado por usuário.** Toda vez que uma avaliação é criada ou atualizada via `POST /rate`, o treino é executado novamente com o histórico atualizado.

Se o usuário ainda não possui avaliações, a recomendação usa uma heurística simples: livros compatíveis com o gênero preferido recebem uma pontuação inicial maior.

**Fluxo de recomendação:**

1. Lista os livros que o usuário ainda não avaliou
2. O modelo prevê uma nota para cada candidato
3. Retorna o livro com a maior nota prevista

---

## Limitações e decisões de projeto

- Os dados ficam somente em memória e são perdidos ao reiniciar a aplicação
- O modelo aprende exclusivamente com as avaliações do próprio usuário, sem filtragem colaborativa entre usuários
- Com poucas avaliações, o modelo tem histórico limitado para aprender
- A Google Books API pode retornar categorias em inglês ou português dependendo dos dados disponíveis
