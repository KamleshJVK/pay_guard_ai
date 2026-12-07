from __future__ import annotations

from fastapi import APIRouter, Cookie, Depends, Header, Response
from pydantic import BaseModel, Field

from payguard.api.auth import AuthService, extract_session_token, require_auth
from payguard.api.dependencies import get_auth

router = APIRouter(prefix="/auth", tags=["auth"])


class AuthCredentialsRequest(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key="pg_session",
        value=token,
        httponly=True,
        samesite="lax",
        max_age=24 * 3600,
    )


@router.post("/login")
def login(
    body: AuthCredentialsRequest,
    response: Response,
    auth: AuthService = Depends(get_auth),
) -> dict[str, object]:
    username, token = auth.login(body.username, body.password)
    _set_session_cookie(response, token)
    return {"username": username, "access_token": token, "token_type": "bearer"}


@router.post("/register", status_code=201)
def register(
    body: AuthCredentialsRequest,
    response: Response,
    auth: AuthService = Depends(get_auth),
) -> dict[str, object]:
    username, token = auth.register(body.username, body.password)
    _set_session_cookie(response, token)
    return {"username": username, "access_token": token, "token_type": "bearer"}


@router.get("/me")
def me(username: str = Depends(require_auth)) -> dict[str, object]:
    return {"authenticated": True, "username": username}


@router.post("/logout")
def logout(
    response: Response,
    authorization: str | None = Header(default=None),
    pg_session: str | None = Cookie(default=None),
    auth: AuthService = Depends(get_auth),
) -> dict[str, bool]:
    token = extract_session_token(authorization=authorization, pg_session=pg_session)
    auth.logout(token)
    response.delete_cookie("pg_session")
    return {"logged_out": True}
