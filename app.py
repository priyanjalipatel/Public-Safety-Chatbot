"""
app.py
------
Public + Authority Chatbot API
- Static HTML UI
- JWT authentication
- Multi-agent orchestration
"""

from fastapi import FastAPI, HTTPException, Depends
from fastapi.staticfiles import StaticFiles
from datetime import datetime

from chatbot import Chatbot
from login.login_user import authenticate_user, AuthError
from auth_service import create_access_token, require_authority
from schemas import (
    LoginRequest,
    LoginResponse,
    PublicChatRequest,
    AuthorityChatRequest,
)


# ---------- App ----------

app = FastAPI(
    title="Public Safety Chatbot API",
    version="1.0.0",
)

# Serve frontend UI
# http://localhost:8000/ui
app.mount("/ui", StaticFiles(directory="static", html=True), name="static")

chatbot = Chatbot()


# ---------- Root & Health ----------

@app.get("/")
def root():
    return {
        "service": "Public Safety Chatbot API",
        "ui": "/ui",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat(),
    }


# ---------- Auth ----------

@app.post("/auth/login", response_model=LoginResponse)
def login(req: LoginRequest):
    """
    Authenticate user and issue JWT
    """
    try:
        user = authenticate_user(
            username=req.username,
            password=req.password,
            role=req.role,
        )

        token = create_access_token(
            {
                "user_id": user["user_id"],
                "role": user["role"],
                "account": user["account"],
            }
        )

        return {"access_token": token}

    except AuthError as e:
        raise HTTPException(status_code=401, detail=str(e))


# ---------- Public Chat ----------

@app.post("/chat/public")
def chat_public(req: PublicChatRequest):
    """
    Public chatbot (no auth required)
    """
    answer = chatbot.ask_public(req.question)
    return {"answer": answer}


# ---------- Authority Chat ----------

@app.post("/chat/authority")
def chat_authority(
    req: AuthorityChatRequest,
    payload=Depends(require_authority),
):
    """
    Authority-only chatbot
    Requires:
      Authorization: Bearer <JWT>
    """

    answer = chatbot.ask_authority(
        question=req.question,
        user_id=payload["user_id"],
        role=payload["role"],
    )

    return {"answer": answer}
