from fastapi import APIRouter

from app.core.config import get_settings
from app.db.database import get_connection


router = APIRouter(prefix="/health", tags=["health"])


@router.get("")
def health_check() -> dict:
    settings = get_settings()

    with get_connection() as conn:
        db_row = conn.execute(
            """
            SELECT
                current_database() AS database_name,
                current_user AS database_user;
            """
        ).fetchone()

    return {
        "status": "ok",
        "app_name": settings.app_name,
        "app_env": settings.app_env,
        "database": db_row,
    }