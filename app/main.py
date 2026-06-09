from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.admin.router import router as admin_router
from app.api.router import api_router
from app.core.config import get_settings
from app.core.paths import BACKEND_DIR, ensure_storage_dirs
from app.db.database import close_db_pool, init_db_pool
from app.services.process_control import terminate_all_job_processes
from app.services.video_job_state import cancel_unfinished_jobs_on_shutdown


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_storage_dirs()
    init_db_pool()
    yield
    cancel_unfinished_jobs_on_shutdown()
    terminate_all_job_processes()
    close_db_pool()


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        lifespan=lifespan,
    )

    app.mount(
        "/static",
        StaticFiles(directory=str(BACKEND_DIR / "app" / "static")),
        name="static",
    )

    app.include_router(api_router, prefix=settings.api_prefix)
    app.include_router(admin_router)

    return app


app = create_app()
