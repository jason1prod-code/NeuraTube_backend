from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates

from app.core.paths import BACKEND_DIR
from app.db.repositories.llm_models_repo import list_available_chat_models
from app.services.upload_form_state import (
    get_selected_profile,
    load_upload_profiles_state,
)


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
def upload_page():
    return RedirectResponse(url="/admin/clips", status_code=307)


@router.get("/clips")
def clips_page(request: Request):
    chat_models = list_available_chat_models()
    upload_profiles_state = load_upload_profiles_state()
    upload_settings = get_selected_profile(upload_profiles_state)["settings"]

    return templates.TemplateResponse(
        request=request,
        name="upload.html",
        context={
            "page_title": "Clips",
            "chat_models": chat_models,
            "has_chat_models": len(chat_models) > 0,
            "upload_profiles": upload_profiles_state["profiles"],
            "selected_profile_id": upload_profiles_state["selected_profile_id"],
            "upload_settings": upload_settings,
        },
    )
