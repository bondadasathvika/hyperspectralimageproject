"""HyperMineral FastAPI application.  Run:  uvicorn app.main:app --port 8000  (from backend/)."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core import config

app = FastAPI(title="HyperMineral API", version="1.0.0",
              description="Mineral detection and abundance estimation from hyperspectral / multispectral imagery.")
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"], expose_headers=["X-Bounds", "X-Composite-Bands"])
app.include_router(router)

# Serve the built map viewer (frontend/dist, from `npm run build`) at "/" when it exists.
_DIST = config.BACKEND_DIR.parent / "frontend" / "dist"
if _DIST.is_dir():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="viewer")
