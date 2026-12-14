"""OpenAPI schema regression tests for the documents ingestion endpoint."""

from fastapi.testclient import TestClient

from main import app


client = TestClient(app)


def test_ingest_endpoint_openapi_schema():
    """Verify the OpenAPI schema for POST /api/documents/ingest has correct file upload definitions."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()

    # Locate the ingest endpoint
    ingest_path = schema["paths"]["/api/documents/ingest"]["post"]

    # Verify requestBody is multipart/form-data
    request_body = ingest_path["requestBody"]
    assert "content" in request_body
    assert "multipart/form-data" in request_body["content"]

    # Get the referenced component schema
    content_schema = request_body["content"]["multipart/form-data"]["schema"]
    assert "$ref" in content_schema
    ref = content_schema["$ref"]
    assert ref == "#/components/schemas/Body_ingest_document_route_api_documents_ingest_post"

    # Verify the component schema
    component_name = "Body_ingest_document_route_api_documents_ingest_post"
    component = schema["components"]["schemas"][component_name]

    # Verify file field
    assert "file" in component["properties"]
    file_prop = component["properties"]["file"]
    assert file_prop == {"type": "string", "format": "binary"}

    # Verify files field (array of binary files)
    assert "files" in component["properties"]
    files_prop = component["properties"]["files"]
    assert files_prop == {"type": "array", "items": {"type": "string", "format": "binary"}}

    # Verify both fields are optional (not in required array)
    required = component.get("required", [])
    assert "file" not in required
    assert "files" not in required

    # Verify response schemas are preserved
    responses = ingest_path["responses"]["200"]["content"]["application/json"]["schema"]
    assert "anyOf" in responses
    assert len(responses["anyOf"]) == 2
    response_refs = [r["$ref"] for r in responses["anyOf"]]
    assert "#/components/schemas/DocumentIngestResponse" in response_refs
    assert "#/components/schemas/DocumentBulkIngestResponse" in response_refs

    # Verify no conflicting duplicate schema (no inline properties alongside $ref in requestBody)
    # The schema should only have $ref, not inline properties
    assert "properties" not in content_schema or content_schema.get("properties") is None


def test_swagger_ui_compatibility():
    """Verify the schema uses format:binary which Swagger UI recognizes for file uploads."""
    response = client.get("/openapi.json")
    schema = response.json()

    component = schema["components"]["schemas"]["Body_ingest_document_route_api_documents_ingest_post"]

    # Both file and files.items should use format:binary (Swagger UI compatible)
    assert component["properties"]["file"].get("format") == "binary"
    assert component["properties"]["files"]["items"].get("format") == "binary"

    # Should NOT use contentMediaType (OpenAPI 3.1 style that Swagger UI doesn't recognize for arrays)
    assert "contentMediaType" not in component["properties"]["file"]
    assert "contentMediaType" not in component["properties"]["files"]["items"]