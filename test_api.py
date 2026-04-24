from app import app, livros


def test_main_flow():
    """Valida o fluxo principal: cadastro, listagem, avaliacao e recomendacao."""
    client = app.test_client()

    register_response = client.post(
        "/register",
        json={"nome": "Maria", "genero_preferido": "Fantasy"},
    )
    assert register_response.status_code == 201
    user_id = register_response.get_json()["user_id"]

    books_response = client.get("/books")
    assert books_response.status_code == 200
    assert len(books_response.get_json()) >= 30

    rate_response = client.post(
        "/rate",
        json={"user_id": user_id, "book_id": livros[0]["book_id"], "nota": 5},
    )
    assert rate_response.status_code == 201

    recommend_response = client.get(f"/recommend/{user_id}")
    assert recommend_response.status_code == 200
    assert "nota_prevista" in recommend_response.get_json()


def test_invalid_rating_value():
    """Garante que notas fora do intervalo permitido sejam recusadas."""
    client = app.test_client()

    register_response = client.post(
        "/register",
        json={"nome": "Pedro", "genero_preferido": "Romance"},
    )
    user_id = register_response.get_json()["user_id"]

    response = client.post(
        "/rate",
        json={"user_id": user_id, "book_id": livros[0]["book_id"], "nota": 6},
    )
    assert response.status_code == 400
