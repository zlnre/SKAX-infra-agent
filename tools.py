"""Pure calculations are shared by LangChain tools, tests and audit checks."""
from decimal import Decimal as D, ROUND_HALF_UP
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field
from rag import DB

TASKS = ["텍스트 분류", "문서 요약", "번역", "긴 답변 생성"]
PAIRS = ["512/512", "1024/1024", "4096/1024"]
INSTANCE = next(i for i in DB["cloud"] if i["instance"] == "g6e.xlarge")
SPEC = next(s for s in DB["gpus"] if s["gpu"] == INSTANCE["gpu"])
RATE = D(str(INSTANCE["usd_hour"]))
Intent = Literal["design", "compare", "catalog", "knowledge", "other"]
Task = Literal["텍스트 분류", "문서 요약", "번역", "긴 답변 생성"]


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    task: Task = "문서 요약"
    users: int = Field(10, ge=1, le=1000000)
    goal: float = Field(4, ge=0.01, le=600)
    hours: int = Field(100, ge=1, le=744)
    budget: float | None = Field(200, ge=0, le=10000000)
    pair: Literal["512/512", "1024/1024", "4096/1024"] = "512/512"
    batch: int = Field(8, ge=1, le=1000000)


def row_for(s):
    return next((r for r in DB["cisco"] if r["task"] == s.task and r["users"] == s.users), None)


def lookup(s, intent):
    if intent == "compare":
        rows = [r for r in DB["koyeb"] if r["users"] == s.batch
                and f'{r["input_tokens"]}/{r["output_tokens"]}' == s.pair]
        return {"rank": sorted(rows, key=lambda r: -r["throughput"])}
    if intent != "design":
        return {}
    row = row_for(s)
    if row is None:
        return {"available": False}
    seconds = float(D(str(row["e2e_ms"])) / 1000)
    return {"available": True, "seconds": seconds, "met": seconds <= s.goal, "raw": row}


def estimate(s):
    row = row_for(s)
    count = row["count"] if row else 1
    servers = (count + INSTANCE["count"] - 1) // INSTANCE["count"]
    cost = (RATE * servers * s.hours).quantize(D("0.01"), rounding=ROUND_HALF_UP)
    balance = None if s.budget is None else D(str(s.budget)) - cost
    return {"instance": INSTANCE["instance"], "servers": servers, "gpu": SPEC["gpu"],
            "count": count, "hourly": float(RATE), "cost": float(cost),
            "watts": SPEC["watts"], "kwh": count * SPEC["watts"] * s.hours / 1000,
            "balance": None if balance is None else round(float(balance), 2),
            "within": None if balance is None else balance >= 0}


def allowed_hours(s):
    if s.budget is None:
        return None
    # Compare the rounded bill, not a fractional millidollar.
    price = RATE * estimate(s)["servers"]
    result = (D(str(s.budget)) + D("0.004")) // price
    return min(744, int(result))


def required_docs(s, intent, question):
    if intent == "design":
        row = row_for(s)
        if row:
            return [f'c{row["table"]}_{s.users}', "pricing", "power", "instance"]
        return ["capacity", "pricing", "power", "instance"]
    if intent == "compare":
        return ["throughput"]
    if intent == "catalog":
        return ["instance", "pricing"]
    for words, k in [(("전력", "kwh", "전기"), "power"), (("서버", "동시"), "capacity"),
                     (("처리량", "tps"), "throughput"), (("요금", "비용"), "pricing"),
                     (("응답", "완료", "ttft", "e2e", "토큰"), "latency")]:
        if any(w in question.lower() for w in words):
            return [k]
    return []


def performance_tools(s, intent, question, retriever):
    """Bind trusted state to tools. The model never supplies SQL, prices or URLs."""
    @tool
    def search_evidence(query: str = "") -> dict:
        """Search technical passages and the FAISS index for the current request."""
        search = f"{s.task} {question} {query[:120]}"
        return retriever.search(search, required_docs(s, intent, question))

    @tool
    def lookup_measurements() -> dict:
        """Read exact Cisco E2E or Koyeb throughput rows matching validated inputs."""
        return lookup(s, intent)

    return [search_evidence, lookup_measurements] if intent in ("design", "compare") else [search_evidence]


def cost_tools(s):
    @tool
    def estimate_resources() -> dict:
        """Calculate reference instance count, cost and GPU peak-based energy."""
        return estimate(s)

    @tool
    def budget_hours() -> dict:
        """Maximum whole hours for the given monthly budget, capped at 744."""
        return {"max_hours": allowed_hours(s)}

    return [estimate_resources] + ([budget_hours] if s.budget is not None else [])
