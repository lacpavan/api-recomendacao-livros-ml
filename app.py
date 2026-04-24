from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
from flask import Flask, jsonify, request
from sklearn.feature_extraction import DictVectorizer
from sklearn.neighbors import KNeighborsRegressor


app = Flask(__name__)

# Dados em memória, como pedido no desafio.
usuarios: Dict[str, Dict] = {}
avaliacoes: List[Dict] = []
livros: List[Dict] = []

# O modelo é treinado de novo quando o usuário avalia um livro.
modelos_usuarios: Dict[str, Dict] = {}
proximo_user_id = 1


# Lista local usada caso a busca na Google Books API falhe ou traga poucos resultados.
LIVROS_FALLBACK = [
    {"book_id": "fallback-001", "titulo": "Orgulho e Preconceito", "autores": ["Jane Austen"], "generos": ["Romance", "Classic"]},
    {"book_id": "fallback-002", "titulo": "Dom Casmurro", "autores": ["Machado de Assis"], "generos": ["Romance", "Classic"]},
    {"book_id": "fallback-003", "titulo": "A Moreninha", "autores": ["Joaquim Manuel de Macedo"], "generos": ["Romance", "Classic"]},
    {"book_id": "fallback-004", "titulo": "Iracema", "autores": ["José de Alencar"], "generos": ["Romance", "Fiction"]},
    {"book_id": "fallback-005", "titulo": "1984", "autores": ["George Orwell"], "generos": ["Science Fiction", "Dystopia"]},
    {"book_id": "fallback-006", "titulo": "Admirável Mundo Novo", "autores": ["Aldous Huxley"], "generos": ["Science Fiction", "Dystopia"]},
    {"book_id": "fallback-007", "titulo": "Duna", "autores": ["Frank Herbert"], "generos": ["Science Fiction", "Adventure"]},
    {"book_id": "fallback-008", "titulo": "Neuromancer", "autores": ["William Gibson"], "generos": ["Science Fiction", "Cyberpunk"]},
    {"book_id": "fallback-009", "titulo": "O Hobbit", "autores": ["J. R. R. Tolkien"], "generos": ["Fantasy", "Adventure"]},
    {"book_id": "fallback-010", "titulo": "A Sociedade do Anel", "autores": ["J. R. R. Tolkien"], "generos": ["Fantasy", "Adventure"]},
    {"book_id": "fallback-011", "titulo": "Harry Potter e a Pedra Filosofal", "autores": ["J. K. Rowling"], "generos": ["Fantasy", "Young Adult"]},
    {"book_id": "fallback-012", "titulo": "As Crônicas de Nárnia", "autores": ["C. S. Lewis"], "generos": ["Fantasy", "Adventure"]},
    {"book_id": "fallback-013", "titulo": "Assassinato no Expresso do Oriente", "autores": ["Agatha Christie"], "generos": ["Mystery", "Crime"]},
    {"book_id": "fallback-014", "titulo": "O Caso dos Dez Negrinhos", "autores": ["Agatha Christie"], "generos": ["Mystery", "Crime"]},
    {"book_id": "fallback-015", "titulo": "O Nome da Rosa", "autores": ["Umberto Eco"], "generos": ["Mystery", "Historical Fiction"]},
    {"book_id": "fallback-016", "titulo": "Sherlock Holmes", "autores": ["Arthur Conan Doyle"], "generos": ["Mystery", "Crime"]},
    {"book_id": "fallback-017", "titulo": "Sapiens", "autores": ["Yuval Noah Harari"], "generos": ["History", "Nonfiction"]},
    {"book_id": "fallback-018", "titulo": "Uma Breve História do Tempo", "autores": ["Stephen Hawking"], "generos": ["Science", "Nonfiction"]},
    {"book_id": "fallback-019", "titulo": "O Gene Egoísta", "autores": ["Richard Dawkins"], "generos": ["Science", "Nonfiction"]},
    {"book_id": "fallback-020", "titulo": "Cosmos", "autores": ["Carl Sagan"], "generos": ["Science", "Nonfiction"]},
    {"book_id": "fallback-021", "titulo": "Steve Jobs", "autores": ["Walter Isaacson"], "generos": ["Biography", "Nonfiction"]},
    {"book_id": "fallback-022", "titulo": "Longa Caminhada Até a Liberdade", "autores": ["Nelson Mandela"], "generos": ["Biography", "History"]},
    {"book_id": "fallback-023", "titulo": "Anne Frank: O Diário de uma Jovem", "autores": ["Anne Frank"], "generos": ["Biography", "History"]},
    {"book_id": "fallback-024", "titulo": "Eu Sou Malala", "autores": ["Malala Yousafzai"], "generos": ["Biography", "Nonfiction"]},
    {"book_id": "fallback-025", "titulo": "A Menina que Roubava Livros", "autores": ["Markus Zusak"], "generos": ["Historical Fiction", "Drama"]},
    {"book_id": "fallback-026", "titulo": "O Sol e Para Todos", "autores": ["Harper Lee"], "generos": ["Drama", "Classic"]},
    {"book_id": "fallback-027", "titulo": "Cem Anos de Solidão", "autores": ["Gabriel García Márquez"], "generos": ["Magical Realism", "Fiction"]},
    {"book_id": "fallback-028", "titulo": "O Alquimista", "autores": ["Paulo Coelho"], "generos": ["Fiction", "Adventure"]},
    {"book_id": "fallback-029", "titulo": "A Revolução dos Bichos", "autores": ["George Orwell"], "generos": ["Fiction", "Political Fiction"]},
    {"book_id": "fallback-030", "titulo": "Capitães da Areia", "autores": ["Jorge Amado"], "generos": ["Fiction", "Brazilian Literature"]},
    {"book_id": "fallback-031", "titulo": "O Pequeno Príncipe", "autores": ["Antoine de Saint-Exupéry"], "generos": ["Fiction", "Children"]},
    {"book_id": "fallback-032", "titulo": "Percy Jackson e o Ladrão de Raios", "autores": ["Rick Riordan"], "generos": ["Fantasy", "Young Adult"]},
]


def normalizar_livro(volume: Dict) -> Optional[Dict]:
    info = volume.get("volumeInfo", {})
    titulo = info.get("title")
    if not titulo:
        return None

    categorias = info.get("categories") or ["Não informado"]
    return {
        "book_id": volume.get("id"),
        "titulo": titulo,
        "autores": info.get("authors") or ["Autor desconhecido"],
        "generos": categorias,
    }


def carregar_livros_google() -> List[Dict]:
    assuntos = ["romance", "science fiction", "fantasy", "mystery", "history", "biography"]
    livros_carregados: Dict[str, Dict] = {}

    for assunto in assuntos:
        try:
            # Busca livros de gêneros variados para montar a base inicial.
            resposta = requests.get(
                "https://www.googleapis.com/books/v1/volumes",
                params={"q": f"subject:{assunto}", "maxResults": 10, "langRestrict": "pt"},
                timeout=8,
            )
            resposta.raise_for_status()
        except requests.RequestException:
            continue

        for item in resposta.json().get("items", []):
            livro = normalizar_livro(item)
            if livro and livro["book_id"]:
                livros_carregados[livro["book_id"]] = livro

    # Se a API não devolver livros suficientes, usa a base local para garantir o mínimo pedido.
    if len(livros_carregados) < 30:
        for livro in LIVROS_FALLBACK:
            livros_carregados.setdefault(livro["book_id"], livro)

    return list(livros_carregados.values())[:40]


def buscar_livro(book_id: str) -> Optional[Dict]:
    return next((livro for livro in livros if livro["book_id"] == book_id), None)


def buscar_avaliacoes_usuario(user_id: str) -> List[Dict]:
    return [avaliacao for avaliacao in avaliacoes if avaliacao["user_id"] == user_id]


def montar_features_livro(livro: Dict, usuario: Dict) -> Dict[str, float]:
    preferencia_usuario = usuario["genero_preferido"].lower()
    generos_livro = [genero.lower() for genero in livro.get("generos", [])]

    # Essas features são a base usada pelo modelo para tentar prever a nota.
    features = {
        "preferencia_usuario_presente": float(any(preferencia_usuario in genero for genero in generos_livro)),
        "quantidade_generos": float(len(livro.get("generos", []))),
        "quantidade_autores": float(len(livro.get("autores", []))),
    }

    # Cada gênero vira uma coluna separada no DictVectorizer.
    for genero in generos_livro:
        features[f"genero={genero}"] = 1.0

    return features


def treinar_modelo_usuario(user_id: str) -> Optional[Dict]:
    usuario = usuarios.get(user_id)
    avaliacoes_usuario = buscar_avaliacoes_usuario(user_id)
    if not usuario or not avaliacoes_usuario:
        modelos_usuarios.pop(user_id, None)
        return None

    # Monta a base de treino só com as avaliações do próprio usuário.
    linhas_features = []
    notas_alvo = []
    for avaliacao in avaliacoes_usuario:
        livro = buscar_livro(avaliacao["book_id"])
        if livro:
            linhas_features.append(montar_features_livro(livro, usuario))
            notas_alvo.append(avaliacao["nota"])

    if not linhas_features:
        modelos_usuarios.pop(user_id, None)
        return None

    vectorizer = DictVectorizer(sparse=False)
    x_train = vectorizer.fit_transform(linhas_features)
    y_train = np.array(notas_alvo, dtype=float)

    # Evita usar mais vizinhos do que avaliações disponíveis.
    vizinhos = min(3, len(notas_alvo))
    modelo = KNeighborsRegressor(n_neighbors=vizinhos, weights="distance")
    modelo.fit(x_train, y_train)

    modelos_usuarios[user_id] = {"model": modelo, "vectorizer": vectorizer}
    return modelos_usuarios[user_id]


def prever_nota(user_id: str, livro: Dict) -> float:
    usuario = usuarios[user_id]
    modelo_treinado = modelos_usuarios.get(user_id) or treinar_modelo_usuario(user_id)

    if not modelo_treinado:
        # Se ainda não houver histórico, usa a preferência cadastrada como base.
        features = montar_features_livro(livro, usuario)
        return 4.0 if features["preferencia_usuario_presente"] else 3.0

    feature = montar_features_livro(livro, usuario)
    x_predict = modelo_treinado["vectorizer"].transform([feature])
    return float(modelo_treinado["model"].predict(x_predict)[0])


def melhor_recomendacao(user_id: str) -> Tuple[Optional[Dict], Optional[float]]:
    # A recomendação considera apenas livros que o usuário ainda não avaliou.
    livros_avaliados_ids = {avaliacao["book_id"] for avaliacao in buscar_avaliacoes_usuario(user_id)}
    livros_candidatos = [livro for livro in livros if livro["book_id"] not in livros_avaliados_ids]

    if not livros_candidatos:
        return None, None

    livros_pontuados = [(livro, prever_nota(user_id, livro)) for livro in livros_candidatos]
    return max(livros_pontuados, key=lambda item: item[1])


@app.route("/", methods=["GET"])
def inicio():
    # Rota inicial simples para confirmar que a API está no ar.
    return jsonify(
        {
            "mensagem": "API de recomendação de livros em execução.",
            "endpoints": [
                "GET /books",
                "POST /register",
                "POST /rate",
                "GET /recommend/<user_id>",
                "GET /user-ratings/<user_id>",
            ],
        }
    )


@app.route("/register", methods=["POST"])
def cadastrar_usuario():
    global proximo_user_id
    data = request.get_json(silent=True) or {}
    nome = data.get("nome")
    genero_preferido = data.get("genero_preferido")

    # Valida os campos obrigatórios do cadastro.
    if not nome or not genero_preferido:
        return jsonify({"erro": "Informe nome e genero_preferido."}), 400

    user_id = str(proximo_user_id)
    proximo_user_id += 1
    usuarios[user_id] = {"user_id": user_id, "nome": nome, "genero_preferido": genero_preferido}

    return jsonify({"user_id": user_id}), 201


@app.route("/books", methods=["GET"])
def listar_livros():
    return jsonify(livros)


@app.route("/rate", methods=["POST"])
def avaliar_livro():
    data = request.get_json(silent=True) or {}
    user_id = str(data.get("user_id", ""))
    book_id = data.get("book_id")
    nota = data.get("nota")

    # Confere se usuário e livro existem antes de registrar a avaliação.
    if user_id not in usuarios:
        return jsonify({"erro": "Usuário não encontrado."}), 404

    if not buscar_livro(book_id):
        return jsonify({"erro": "Livro não encontrado."}), 404

    try:
        nota = int(nota)
    except (TypeError, ValueError):
        return jsonify({"erro": "A nota deve ser um número inteiro entre 1 e 5."}), 400

    if nota < 1 or nota > 5:
        return jsonify({"erro": "A nota deve estar entre 1 e 5."}), 400

    # Se o usuário já avaliou esse livro, a nota é atualizada.
    avaliacao_existente = next(
        (avaliacao for avaliacao in avaliacoes if avaliacao["user_id"] == user_id and avaliacao["book_id"] == book_id),
        None,
    )
    if avaliacao_existente:
        avaliacao_existente["nota"] = nota
    else:
        avaliacoes.append({"user_id": user_id, "book_id": book_id, "nota": nota})

    # O modelo é atualizado a cada nova avaliação.
    treinar_modelo_usuario(user_id)
    return jsonify({"mensagem": "Avaliação registrada com sucesso."}), 201


@app.route("/recommend/<user_id>", methods=["GET"])
def recomendar_livro(user_id):
    if user_id not in usuarios:
        return jsonify({"erro": "Usuário não encontrado."}), 404

    # Retorna o livro com maior nota prevista entre os ainda não avaliados.
    livro, nota_prevista = melhor_recomendacao(user_id)
    if not livro:
        return jsonify({"erro": "Não existem livros disponíveis para recomendar."}), 404

    resposta = dict(livro)
    resposta["nota_prevista"] = round(nota_prevista, 2)
    return jsonify(resposta)


@app.route("/user-ratings/<user_id>", methods=["GET"])
def listar_avaliacoes_usuario(user_id):
    if user_id not in usuarios:
        return jsonify({"erro": "Usuário não encontrado."}), 404

    # Junta a nota com os dados do livro para facilitar a visualização da resposta.
    resultado = []
    for avaliacao in buscar_avaliacoes_usuario(user_id):
        livro = buscar_livro(avaliacao["book_id"])
        if livro:
            resultado.append({"nota": avaliacao["nota"], "livro": livro})

    return jsonify(resultado)


# Carrega os livros quando a aplicação sobe.
livros = carregar_livros_google()


if __name__ == "__main__":
    app.run(debug=True)
