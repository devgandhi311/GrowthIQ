from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health():

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_overview():

    response = client.get("/overview")

    assert response.status_code == 200
    assert "gross_sales" in response.json()


def test_forecast():

    response = client.get("/forecast")

    assert response.status_code == 200
    assert len(response.json()) == 28


def test_sentiment():

    response = client.post(
        "/sentiment",
        json={"text": "Excellent product and good quality"}
    )

    assert response.status_code == 200

    assert response.json()["sentiment"] in [
        "positive", "negative", "neutral"
    ]


def test_recommendations():

    response = client.get(
        "/products/search",
        params={"query": "shirt"}
    )

    assert response.status_code == 200

    products = response.json()

    assert len(products) > 0

    product_id = products[0]["pid"]

    response = client.get(
        f"/recommendations/{product_id}"
    )

    assert response.status_code == 200
    assert len(response.json()) <= 5


def test_marketing():

    response = client.get("/marketing")

    assert response.status_code == 200
    assert len(response.json()) == 3


def test_missing_customer():

    response = client.get(
        "/customers/nonexistent_customer"
    )

    assert response.status_code == 404