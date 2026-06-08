from fastapi import APIRouter, Request
from fastapi.templating import Jinja2Templates

from app.core.paths import BACKEND_DIR
from app.db.repositories.llm_models_repo import list_available_chat_models
from app.services.upload_form_state import load_upload_settings


templates = Jinja2Templates(directory=str(BACKEND_DIR / "app" / "templates"))

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("")
def admin_index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="admin_index.html",
        context={
            "page_title": "NeuraTube Admin",
        },
    )


@router.get("/upload")
def upload_page(request: Request):
    chat_models = list_available_chat_models()
    upload_settings = load_upload_settings()

    return templates.TemplateResponse(
        request=request,
        name="upload.html",
        context={
            "page_title": "Create shorts",
            "chat_models": chat_models,
            "has_chat_models": len(chat_models) > 0,
            "upload_settings": upload_settings,
        },
    )
