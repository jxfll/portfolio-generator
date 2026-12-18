from pydantic import BaseModel, Field
from typing import Literal


class PortfolioRequest(BaseModel):
    risk_profile: Literal["conservative", "moderate", "aggressive"]
    amount: float = Field(gt=0)
    horizon: int = Field(ge=1, le=10)


class AssetAllocation(BaseModel):
    ticker: str
    weight: float
    sharpe: float
    annual_return: float
    annual_volatility: float
    cluster: int


class PortfolioMetrics(BaseModel):
    expected_return: float
    volatility: float
    weighted_volatility: float
    diversification_effect: float
    sharpe: float


class PortfolioResponse(BaseModel):
    allocation: list[AssetAllocation]
    portfolio: PortfolioMetrics
    disclaimer: str = "DISCLAMER"
