"""Final entry point; preserves the original main.py and avoids duplicate routers."""
from dotenv import load_dotenv
load_dotenv()
from app.main import app
from app.research_api import router as research_router
from app.managed_api import router as managed_router
from app.final_api import router as final_router

# OpenAPI also works with FastAPI versions that wrap included routers.
paths = set(app.openapi().get('paths', {}))
for path, router in [('/research', research_router), ('/runs', managed_router), ('/jobs', final_router)]:
    if path not in paths:
        app.include_router(router)
app.openapi_schema = None
