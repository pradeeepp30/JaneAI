"""Loopback identities. Provision accounts with python -m src.api.identity."""
import argparse
import asyncio
import getpass
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response, Request
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse

from src.models.registry import PROJECT_ROOT

COOKIE = "jane_session"
LIFETIME = 8 * 3600
IDLE = 1800
ROLES = ("admin", "investigator", "viewer")
router = APIRouter(prefix="/auth")
login_slot = threading.BoundedSemaphore(2)


@dataclass(frozen=True)
class Identity:
    username: str
    tenant: str
    role: str


current = ContextVar("identity", default=None)


def owner():
    user = current.get()
    return user.username if user else None


def legacy():
    return Path(os.getenv("JANE_CASE_DB", str(PROJECT_ROOT / "data/jane-cases.sqlite3")))


def case_path():
    user = current.get()
    base = legacy()
    if user is None or user.tenant == "legacy":
        return base
    return base.parent / (base.name + ".tenants") / ("tenant-" + user.tenant) / "cases.sqlite3"


@contextmanager
def database():
    path = legacy().with_name(legacy().name + ".accounts")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("Unsafe identity storage")
    if not path.exists():
        path.touch(mode=0o600)
    db = sqlite3.connect(path, timeout=5)
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS users(name TEXT PRIMARY KEY, tenant TEXT, role TEXT, salt BLOB, verifier BLOB)")
            db.execute("CREATE TABLE IF NOT EXISTS sessions(digest TEXT PRIMARY KEY, name TEXT, expires REAL, seen REAL)")
            db.execute("CREATE TABLE IF NOT EXISTS failures(at REAL)")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > 1:
                raise ValueError("Identity database requires newer software.")
            if version == 0:
                db.execute("PRAGMA user_version=1")
            yield db
    finally:
        db.close()


def derive(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 600000)


def create(name, tenant, role, password, *, first_only=False):
    if not all(re.fullmatch("[a-z][a-z0-9_-]{1,39}", x) for x in (name, tenant)):
        raise ValueError("Use 2-40 lowercase letters, digits, hyphens or underscores starting with a letter.")
    if role not in ROLES or not 15 <= len(password) <= 256:
        raise ValueError("Choose a valid role and a 15-256 character password.")
    salt = secrets.token_bytes(16)
    with database() as db:
        if first_only:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM users LIMIT 1").fetchone():
                raise ValueError("An account already exists. Sign in or contact the local operator.")
        db.execute("INSERT INTO users VALUES(?,?,?,?,?)", (name, tenant, role, salt, derive(password, salt)))


def revoke(name):
    with database() as db:
        db.execute("DELETE FROM sessions WHERE name=?", (name,))


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def authenticate(name, password):
    if not login_slot.acquire(False):
        raise HTTPException(429, "Sign-in busy. Retry shortly.")
    try:
        with database() as db:
            now = time.time()
            db.execute("DELETE FROM failures WHERE at < ?", (now-60,))
            if db.execute("SELECT COUNT(*) FROM failures").fetchone()[0] >= 10:
                raise HTTPException(429, "Too many attempts. Wait one minute.")
            row = db.execute("SELECT tenant,role,salt,verifier FROM users WHERE name=?", (name,)).fetchone()
            attempt = derive(password, row[2] if row else bytes(16))
            if row and hmac.compare_digest(attempt, row[3]):
                token = secrets.token_urlsafe(32)
                db.execute("DELETE FROM sessions WHERE expires<=? OR seen<=? OR name=?", (now,now-IDLE,name))
                db.execute("INSERT INTO sessions VALUES(?,?,?,?)",(digest(token),name,now+LIFETIME,now))
                return token, Identity(name,*row[:2])
            db.execute("INSERT INTO failures VALUES(?)", (now,))
        raise HTTPException(401, "Invalid username or password.")
    finally:
        login_slot.release()


def lookup(token, touch=True):
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        return None
    now = time.time()
    key = digest(token)
    with database() as db:
        row = db.execute("""SELECT users.name,tenant,role,seen FROM sessions JOIN users USING(name)
                          WHERE digest=? AND expires>? AND seen>?""",(key,now,now-IDLE)).fetchone()
        if row:
            if touch and now-row[3]>30:
                db.execute("UPDATE sessions SET seen=? WHERE digest=?", (now,key))
            return Identity(*row[:3])


class Login(BaseModel):
    username: str = Field(min_length=1,max_length=40)
    password: str = Field(min_length=1,max_length=256,repr=False)


@router.post("/login")
def login(body: Login, response: Response):
    token, user = authenticate(body.username, body.password)
    response.set_cookie(COOKIE, token, httponly=True, samesite="strict", max_age=LIFETIME)
    return user


@router.get("/session")
def session():
    return current.get()


@router.post("/logout")
def logout(request: Request, response: Response):
    with database() as db:
        db.execute("DELETE FROM sessions WHERE digest=?", (digest(request.cookies.get(COOKIE,"")),))
    response.delete_cookie(COOKIE, httponly=True, samesite="strict")
    return {"signed_out": True}


def permitted(user, method, path):
    if path == "/model-downloads" and method != "GET":
        return user.role == "admin" and user.tenant == "legacy"
    if user.role == "admin":
        return True
    if user.role == "investigator":
        return method != "DELETE" or path.startswith("/jobs/")
    return (method == "GET" and not path.endswith(("/export","/pdf","/original","/similar"))
            and not path.startswith("/jobs"))


class SessionGuard:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        path = scope["path"]
        if path == "/health" and request.method == "GET" and not request.cookies.get(COOKIE):
            return await JSONResponse({"status":"ok"})(scope, receive, send)
        if path in ("/auth/login","/auth/logout") and request.method=="POST":
            return await self.app(scope, receive, send)
        user = await asyncio.to_thread(lookup, request.cookies.get(COOKIE,""), path not in ("/auth/session","/health"))
        if not user or not permitted(user, request.method, path):
            return await JSONResponse({"detail":"Sign in required." if not user else "Insufficient permissions."},
                                      401 if not user else 403)(scope, receive, send)
        key = current.set(user)
        try:
            return await self.app(scope, receive, send)
        finally:
            current.reset(key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["create","revoke","disable","password"])
    parser.add_argument("name")
    parser.add_argument("--tenant")
    parser.add_argument("--role", choices=ROLES,default="investigator")
    args = parser.parse_args()
    if args.action=="create":
        if not args.tenant:
            parser.error("Specify --tenant. Use legacy only for access to existing cases.")
        secret = getpass.getpass("Password (15+ characters): ")
        if secret != getpass.getpass("Repeat password: "):
            parser.error("Passwords differ.")
        create(args.name,args.tenant,args.role,secret)
    elif args.action=="password":
        password = getpass.getpass("New password (15-256 characters): ")
        if not 15 <= len(password) <= 256 or password != getpass.getpass("Repeat password: "):
            parser.error("Invalid password length or confirmation.")
        salt = secrets.token_bytes(16)
        with database() as db:
            if not db.execute("UPDATE users SET salt=?,verifier=? WHERE name=?",
                              (salt,derive(password,salt),args.name)).rowcount:
                parser.error("Unknown account.")
            db.execute("DELETE FROM sessions WHERE name=?",(args.name,))
    elif args.action=="disable":
        with database() as db:
            db.execute("UPDATE users SET verifier=randomblob(32) WHERE name=?",(args.name,))
            db.execute("DELETE FROM sessions WHERE name=?",(args.name,))
    else:
        revoke(args.name)
