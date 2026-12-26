"""HTTP API and the web page."""

import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .answer import ChatModel
from .library import Library, NoText
from .models import Embedder, Reranker
from .pdf import UnreadablePdf

MAX_BYTES = 25 * 1024 * 1024


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    documents: list[int] | None = None


def create_app(library: Library | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.library = library or Library(
            os.environ.get("NOTHI_DB", "data/nothi.db"),
            Embedder(),
            Reranker(),
            ChatModel.from_environment(),
        )
        yield

    app = FastAPI(title="Nothi", lifespan=lifespan)

    @app.get("/api/documents")
    def documents(request: Request):
        return [asdict(d) for d in request.app.state.library.documents()]

    @app.post("/api/documents", status_code=201)
    def upload(request: Request, response: Response, file: UploadFile):
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "The file is larger than 25 MB.")
        name = Path((file.filename or "document.pdf").replace("\\", "/")).name
        try:
            document, new = request.app.state.library.add(name, data)
        except (UnreadablePdf, NoText) as error:
            raise HTTPException(422, str(error)) from error
        if not new:
            response.status_code = 200
        return asdict(document)

    @app.delete("/api/documents/{document_id}", status_code=204)
    def delete(request: Request, document_id: int):
        if not request.app.state.library.delete(document_id):
            raise HTTPException(404, "There is no such document.")

    @app.get("/api/documents/{document_id}/pages/{page}.png")
    def page(request: Request, document_id: int, page: int):
        image = request.app.state.library.page_image(document_id, page)
        if image is None:
            raise HTTPException(404, "There is no such page.")
        return Response(image, media_type="image/png")

    @app.post("/api/ask")
    def ask(request: Request, body: Question):
        chosen = set(body.documents) if body.documents is not None else None
        result, hits, timing = request.app.state.library.ask(body.question, chosen)
        return {
            **asdict(result),
            "sources": [
                {**asdict(hit.passage), "score": round(hit.score, 2), "number": i}
                for i, hit in enumerate(hits, 1)
            ]
            if result.found
            else [],
            "timing": timing,
        }

    app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))
    return app


app = create_app()
