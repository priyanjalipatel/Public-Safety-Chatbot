"""
schemas.py
----------
Pydantic models for API requests & responses
"""

from pydantic import BaseModel


# ---------- Auth ----------

class LoginRequest(BaseModel):
    username: str
    password: str
    role: str   # authority | public


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


# ---------- Chat ----------

class PublicChatRequest(BaseModel):
    question: str


class AuthorityChatRequest(BaseModel):
    question: str
