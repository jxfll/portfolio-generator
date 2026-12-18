from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from portfolio.config import settings
from portfolio.api.routes import router

app = FastAPI(
    title="Portfolio Generator",
    description="ML-powered diversified portfolio generator",
    version="0.1.0",
)
app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")
app.include_router(router)
