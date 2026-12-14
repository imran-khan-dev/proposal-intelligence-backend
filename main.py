from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi

from app.core.database import initialize_database, shutdown_database
from app.core.singletons import initialize_singletons, shutdown_singletons
from app.router import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: initialize singletons and database on startup, shutdown on exit."""
    initialize_database()
    initialize_singletons()
    try:
        yield
    finally:
        shutdown_singletons()
        await shutdown_database()


def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    openapi_schema = get_openapi(
        title="Proposal Intelligence API",
        version="0.1.0",
        routes=app.routes,
    )
    # Fix the bulk upload schema: Swagger UI needs format:binary for file arrays
    component_name = "Body_ingest_document_route_api_documents_ingest_post"
    if component_name in openapi_schema.get("components", {}).get("schemas", {}):
        schema = openapi_schema["components"]["schemas"][component_name]
        props = schema.get("properties", {})
        if "file" in props:
            props["file"] = {"type": "string", "format": "binary"}
        if "files" in props:
            props["files"] = {"type": "array", "items": {"type": "string", "format": "binary"}}
    app.openapi_schema = openapi_schema
    return app.openapi_schema


app = FastAPI(title="Proposal Intelligence API", lifespan=lifespan)
app.openapi = custom_openapi

app.include_router(router, prefix="/api")


@app.get("/health")
def health_check():
    return {"status": "ok"}

# uvicorn main:app --reload
#  python -m uvicorn main:app --reload
# python -m pip install -r requirements.txt
