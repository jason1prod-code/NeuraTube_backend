from app.db.database import get_connection


def list_available_chat_models() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                provider,
                model_name,
                display_name,
                description,
                model_type,
                is_available,
                is_default
            FROM llm_models
            WHERE is_available = TRUE
              AND model_type = 'chat'
            ORDER BY is_default DESC, display_name ASC;
            """
        ).fetchall()

    return [dict(row) for row in rows]


def chat_model_exists(model_name: str) -> bool:
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT EXISTS (
                SELECT 1
                FROM llm_models
                WHERE model_name = %(model_name)s
                  AND is_available = TRUE
                  AND model_type = 'chat'
            ) AS exists;
            """,
            {
                "model_name": model_name,
            },
        ).fetchone()

    return bool(row["exists"])


def get_available_chat_model(model_name: str) -> dict | None:
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT
                id,
                provider,
                model_name,
                display_name,
                description,
                model_type,
                is_available,
                is_default
            FROM llm_models
            WHERE model_name = %(model_name)s
              AND is_available = TRUE
              AND model_type = 'chat';
            """,
            {
                "model_name": model_name,
            },
        ).fetchone()

    return dict(row) if row else None
