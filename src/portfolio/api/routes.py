from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from typing import Literal
from portfolio.config import settings
from portfolio.schemas import AssetAllocation, PortfolioMetrics, PortfolioResponse
from portfolio.services.charts import clusters_scatter, dendrogram_chart, portfolio_pie
from portfolio.services.clustering import build_portfolio, fit_clusters
from portfolio.services.data import get_features_and_returns

router = APIRouter()
templates = Jinja2Templates(directory=str(settings.templates_dir))


def _to_allocations(reps) -> list[AssetAllocation]:
    tickers = [str(t) for t in reps["ticker"].tolist()]
    clusters = reps["cluster"].tolist()
    weights = reps["weight"].tolist()
    sharpes = reps["sharpe"].tolist()
    returns = reps["annual_return"].tolist()
    vols = reps["annual_volatility"].tolist()

    return [
        AssetAllocation(
            ticker=str(t),
            cluster=int(c),
            weight=float(w),
            sharpe=float(s),
            annual_return=float(r),
            annual_volatility=float(v),
        )
        for t, c, w, s, r, v in zip(tickers, clusters, weights, sharpes, returns, vols)
    ]


@router.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@router.post("/generate", response_class=HTMLResponse)
def generate(
    request: Request,
    risk_profile: str = Form(...),
    amount: float = Form(...),
    horizon: int = Form(...),
):
    features, returns = get_features_and_returns()
    reps, metrics = build_portfolio(features, returns, risk_profile)

    clustered, Z = fit_clusters(features)
    scatter_url = clusters_scatter(clustered, reps)
    pie_url = portfolio_pie(reps)
    dendro_url = dendrogram_chart(Z, [str(t) for t in clustered["ticker"].tolist()])

    allocations = _to_allocations(reps)

    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context={
            "allocation": [a.model_dump() for a in allocations],
            "metrics": metrics,
            "risk_profile": risk_profile,
            "amount": amount,
            "horizon": horizon,
            "scatter_url": scatter_url,
            "pie_url": pie_url,
            "dendro_url": dendro_url,
        },
    )


@router.get("/api/portfolio", response_model=PortfolioResponse)
def api_portfolio(
    risk_profile: Literal["conservative", "moderate", "aggressive"] = "moderate",
    amount: float = 100000,
    horizon: int = 1,
):
    _ = amount, horizon
    features, returns = get_features_and_returns()
    reps, metrics = build_portfolio(features, returns, risk_profile)
    allocations = _to_allocations(reps)

    return PortfolioResponse(
        allocation=allocations,
        portfolio=PortfolioMetrics(**metrics),
    )
