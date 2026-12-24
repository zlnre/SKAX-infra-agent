"""Optional REST frontend. In the IDE app.py can run the exact graph in-process."""
import hashlib
import secrets
import time
from threading import RLock
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from config import Settings, env
from graph import Advisor
from rag import Retriever
from tools import Scenario

app = FastAPI(title="Orbit GPU Studio", version="1.0")
settings = Settings.read()
index = Retriever(settings)
pool = {}
lock = RLock()
TTL = 1800
MAX_SESSIONS = 64


def access(authorization: str = Header(default="")):
    token = env("ORBIT_API_TOKEN")
    if token and not secrets.compare_digest(authorization.encode(), ("Bearer "+token).encode()):
        raise HTTPException(401, "인증이 필요합니다.")


class Query(BaseModel):
    session: str | None = Field(None, pattern=r"^[a-f0-9]{48}$")
    question: str = Field("", max_length=700)
    scenario: Scenario | None = None
    intent: Literal["design","compare","knowledge","catalog"] = "design"


def sid(token):
    return hashlib.sha256(token.encode()).digest()


def get_session(token):
    with lock:
        now = time.monotonic()
        for key, (last, _) in list(pool.items()):
            if now-last > TTL:
                pool.pop(key)
        if token is not None:
            if sid(token) not in pool:
                raise HTTPException(404, "세션이 만료되었습니다. 새 대화를 시작하세요.")
            advisor = pool[sid(token)][1]
        else:
            if len(pool) >= MAX_SESSIONS:
                raise HTTPException(503, "사용 가능한 세션이 없습니다.")
            token = secrets.token_hex(24)
            advisor = Advisor(settings,index)
        pool[sid(token)] = (now,advisor)
        return token,advisor


@app.get("/health")
def health():
    return {"ok":True,"cloud_configured":bool(settings.ready and settings.chat)}


@app.post("/v1/analyze", dependencies=[Depends(access)])
def analyze(body: Query):
    if body.intent=="compare" and body.scenario and body.scenario.batch not in (1,8,32):
        raise HTTPException(422, "동시 요청은 1·8·32건만 지원합니다.")
    token, advisor = get_session(body.session)
    reply = advisor.run(body.question,body.scenario,body.intent)
    return {"session":token,"result":reply}


@app.delete("/v1/session", dependencies=[Depends(access)])
def release(x_orbit_session: str = Header(default="")):
    with lock:
        pool.pop(sid(x_orbit_session),None)
    return {"ok":True}
