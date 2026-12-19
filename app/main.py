import logging

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.core.exceptions import RAGError
from app.routes import chat_routes, document_routes

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="RAGBench AI")
app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")
app.include_router(document_routes.router)
app.include_router(chat_routes.router)


@app.get("/")
def index():
    return FileResponse("frontend/index.html")


@app.exception_handler(RAGError)
async def rag_error_handler(request: Request, exc: RAGError):
    logger.error("%s: %s", type(exc).__name__, exc.message)
    return JSONResponse(status_code=exc.status_code, content={"error": exc.message})


@app.get("/health")
def health():
    return {"status": "ok"}
