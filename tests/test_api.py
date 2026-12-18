import pytest
from fastapi.testclient import TestClient

from portfolio.main import app

client = TestClient(app)


def test_index_page() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Generate portfolio" in response.text


def test_api_portfolio_moderate() -> None:
    response = client.get(
        "/api/portfolio",
        params={
            "risk_profile": "moderate",
            "amount": 100000,
            "horizon": 1,
        },
    )
    assert response.status_code == 200
    data = response.json()

    assert "allocation" in data
    assert "portfolio" in data
    assert len(data["allocation"]) >= 2

    total_weight = sum(asset["weight"] for asset in data["allocation"])
    assert abs(total_weight - 1.0) < 1e-6

    metrics = data["portfolio"]
    assert "expected_return" in metrics
    assert "volatility" in metrics
    assert "weighted_volatility" in metrics
    assert "diversification_effect" in metrics
    assert "sharpe" in metrics


@pytest.mark.parametrize(
    "risk_profile",
    ["conservative", "moderate", "aggressive"],
)
def test_api_portfolio_all_profiles(risk_profile: str) -> None:
    response = client.get(
        "/api/portfolio",
        params={"risk_profile": risk_profile},
    )
    assert response.status_code == 200
    data = response.json()
    total_weight = sum(asset["weight"] for asset in data["allocation"])
    assert abs(total_weight - 1.0) < 1e-6


def test_api_portfolio_conservative_vs_aggressive() -> None:
    r_cons = client.get(
        "/api/portfolio",
        params={"risk_profile": "conservative"},
    ).json()
    r_aggr = client.get(
        "/api/portfolio",
        params={"risk_profile": "aggressive"},
    ).json()

    # Aggressive profile should have at least as high expected return
    # as conservative profile on the same dataset
    assert r_aggr["portfolio"]["expected_return"] >= r_cons["portfolio"]["expected_return"]


def test_generate_form_html() -> None:
    response = client.post(
        "/generate",
        data={
            "risk_profile": "moderate",
            "amount": 100000,
            "horizon": 1,
        },
    )
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Portfolio risk" in response.text
    assert "Diversification effect" in response.text
    assert "Not an investment recommendation" in response.text


def test_api_invalid_profile() -> None:
    response = client.get(
        "/api/portfolio",
        params={"risk_profile": "invalid_profile"},
    )
    assert response.status_code in (400, 422, 500)
