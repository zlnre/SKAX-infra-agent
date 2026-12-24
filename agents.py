"""Role-scoped LLM calls, deterministic constraints, and bounded tool/observation loops."""
import json
import re
from typing import Literal
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field, ValidationError
from rag import DB
from prompts import WORKLOAD, SUPERVISOR, PERFORMANCE, COST, VALIDATOR
from tools import (Scenario, Intent, Task, PAIRS, TASKS, performance_tools, cost_tools,
                   required_docs, estimate, allowed_hours, lookup)


class Changes(BaseModel):
    """Only fields explicitly supplied by this turn."""
    intent: Intent = "design"
    task: Task | None = None
    users: int | None = None
    goal: float | None = None
    hours: int | None = None
    budget: float | None = None
    pair: str | None = None


class Plan(BaseModel):
    route: Literal["full", "reuse", "research"] = "full"


class Recommendation(BaseModel):
    advice: str = Field(max_length=310)
    evidence_ids: list[str]
    retry: bool = False


def payload(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


class Calls:
    """One request's model availability and tool trace. No secrets or private model traces."""
    def __init__(self, model):
        self.model = model
        self.used = False
        self.failed = False
        self.events = []

    def failed_call(self, error):
        self.events.append("Azure 호출 실패 · "+type(error).__name__+" · 로컬 전환")
        self.failed, self.model = True, None

    def structured(self, prompt, data, schema):
        if self.model is None:
            return None
        try:
            llm = self.model.with_structured_output(schema, method="function_calling")
            reply = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=payload(data))])
            if not isinstance(reply, schema):
                raise ValueError("Unexpected response")
            self.used = True
            self.events.append("구조화 응답 · "+schema.__name__)
            return reply
        except Exception as err:
            self.failed_call(err)
            return None

    def react(self, prompt, data, tools):
        # Model acts, observes tool returns and can select the remaining tool.
        available = {t.name: t for t in tools}
        values = {}
        messages = [SystemMessage(content=prompt), HumanMessage(content=payload(data))]
        if self.model:
            try:
                model = self.model.bind_tools(tools)
                for _ in range(3):
                    response = model.invoke(messages)
                    self.used = True
                    messages.append(response)
                    if not response.tool_calls:
                        break
                    for call in response.tool_calls:
                        name = call["name"]
                        if name in available and name not in values:
                            values[name] = available[name].invoke(call["args"])
                            self.events.append("모델 호출 · "+name)
                        content = payload(values.get(name, {"error":"허용된 도구만 사용하세요."}))
                        messages.append(ToolMessage(content=content, tool_call_id=call["id"]))
            except Exception as err:
                self.failed_call(err)
        for name, fn in available.items():
            if name not in values:
                values[name] = fn.invoke({})
                self.events.append(("필수 도구 보완 · " if self.model else "로컬 도구 · ")+name)
        return values


def parse(q, old, last_intent, generated=None):
    """UI choices are defaults. Explicit numbers and negations override model extraction."""
    t = re.sub(r"(?<=\d),(?=\d{3})", "", q.lower())
    data = generated.model_dump(exclude_none=True) if generated else {}
    intent = data.pop("intent", "design")
    tasks = [r"분류|라벨", r"요약|요점", r"번역|통역", r"긴\s*(답|응)|장문|글쓰기"]
    task = next((name for name, rex in zip(TASKS, tasks) if re.search(rex, t)), None)
    n = re.search(r"(\d+)\s*(?:명|인분|건|개\s*요청)", t) or re.search(r"동시(?:\s*사용자)?\s*(\d+)(?![\d.])", t)
    h = re.search(r"(\d+(?:\.\d+)?)\s*시간", t)
    g = re.search(r"(\d+(?:\.\d+)?)\s*초", t)
    money = re.search(r"(\d+(?:\.\d+)?)\s*(?:달러|usd|\$)", t) or re.search(r"(?:예산(?:은|을)?|\$)\s*(\d+(?:\.\d+)?)", t)
    pair = re.search(r"(\d+)\s*[/×x]\s*(\d+)", t) or re.search(r"입력\s*(\d+).*출력\s*(\d+)", t)
    compare = bool(re.search(r"처리량\s*비교|gpu.{0,10}비교|비교.{0,7}gpu|koyeb|gpu\s*5종|가장 빠른 gpu", t))
    if re.search(r"요금표|가격표|사양표|클라우드\s*(가격|비교)|gpu\s*사양|인스턴스\s*목록", t):
        intent = "catalog"
    elif compare or pair and not task or (last_intent=="compare" and n and not (task or h or money or g)):
        intent = "compare"
    elif not (task or n or h or g or money) and re.search(r"어떻게|계산법|산출법|기준|뭐|왜|차이|설명|뜻|정의", t) and re.search(r"에너지|전력|토큰|비용|요금|응답|ttft|e2e|서버|처리량|kwh|gpu",t):
        intent = "knowledge"
    elif task or n or h or g or money or re.search(r"예산|비용|계산|설계|초기화|원래대로|기본 조건", t):
        intent = "design"
    elif re.search(r"첫 토큰|ttft|itl|지연|토큰|처리량|응답|전력|서버|e2e|성능|요금|gpu|kw|메모리", t):
        intent = "knowledge"
    elif not generated and q.strip():
        intent = "other"
    if re.search(r"(\d+\s*만?\s*원|₩)", t):
        return old, "other", "현재 요금과 예산은 미국 달러 기준입니다. 달러로 입력해 주세요."
    if re.search(r"(?:^|\s)-\s*\d|[0-9]+\.[0-9]+\s*명", t):
        return old, "other", "시간과 인원은 양의 정수로, 금액은 0 이상으로 입력해 주세요."
    if re.search(r"\b(?:70|405|13|7|32|72)b\b|gpt[- ]?[34]|qwen|gemma|mistral|딥시크|deepseek", t):
        return old, "other", "성능 자료는 Llama 3.1 8B Instruct에만 있습니다. 이 모델로 조건을 다시 입력해 주세요."
    if intent == "design" and re.search(r"\b(?:h100|a100|h200|a10|l4|t4|a40)\b", t):
        return old, "other", "목표시간 분석은 L40S만 지원합니다. 다른 GPU는 ‘GPU 5종 처리량 비교’ 또는 ‘GPU 사양표’를 이용해 주세요."
    if intent == "other":
        return old, "other", "작업과 동시 사용자를 알려 주세요. 예를 들어 ‘10명이 문서를 요약하면 4초 안에 될까?’라고 물어보세요."
    if intent in ("catalog","knowledge"):
        return old, intent, ""
    if "초기화" in t or "원래대로" in t or "기본 조건" in t:
        old = Scenario()
    if n:
        data["users"] = int(n[1])
    if pair:
        data["pair"] = f"{pair[1]}/{pair[2]}"
    if intent == "compare":
        if data.get("pair", old.pair) not in PAIRS or data.get("users", old.batch) not in (1,8,32):
            return old, "other", "비교 조건은 입력/출력 512/512, 1024/1024, 4096/1024 토큰과 동시 요청 1·8·32건입니다."
        return old.model_copy(update={"pair":data.get("pair",old.pair),"batch":data.get("users",old.batch)}), intent, ""
    if task:
        data["task"] = task
    if h:
        hours = float(h[1])
        if re.search(r"하루|일일|매일", t):
            days = re.search(r"(\d+)\s*일",t)
            hours *= int(days[1]) if days else 30
        data["hours"] = hours
    if g:
        data["goal"] = float(g[1])
    if money:
        data["budget"] = float(money[1])
    if re.search(r"예산\s*(?:없|해제|취소)",t):
        data["budget"] = None
    token_pair = data.pop("pair",None)
    try:
        s = Scenario(**{**old.model_dump(),**data})
    except ValidationError:
        return old, "other", "월 1~744시간(정수), 목표 0.01~600초, 인원 1명 이상, 월 예산 0~1천만 달러 범위로 설정해 주세요."
    if token_pair:
        ref = next(r for r in DB["cisco"] if r["task"] == s.task)
        if token_pair != f'{ref["input_tokens"]}/{ref["output_tokens"]}':
            return old, "other", "선택한 작업과 토큰 길이에 일치하는 벤치마크가 없습니다. 기본 토큰 조건으로 다시 요청해 주세요."
    return s, intent, ""


def workload(calls, request, previous):
    old = Scenario(**previous["scenario"]) if previous else Scenario()
    if request.get("scenario") is not None:
        return Scenario(**request["scenario"]), request.get("intent", "design"), ""
    q = request["question"].strip()
    if not q:
        return old,"other","질문을 입력하거나 왼쪽에서 분석을 실행해 주세요."
    generated = calls.structured(WORKLOAD, {"question":q,"previous":old.model_dump(),
        "previous_intent":previous.get("intent")}, Changes)
    return parse(q, old, previous.get("intent"), generated)


def supervise(calls, ctx, prev):
    s = ctx["scenario"]
    if ctx["intent"] == "other":
        return "clarify"
    same = (ctx["intent"]=="design" and prev.get("intent")=="design" and
            all(s[k]==prev["scenario"][k] for k in ("task","users","goal")) and
            not prev.get("mode","").startswith("예시") and prev.get("evidence") and prev.get("measurement"))
    plan = calls.structured(SUPERVISOR, {"intent":ctx["intent"],"scenario":s,
        "can_reuse":bool(same),"question":ctx["question"]}, Plan)
    if ctx["intent"] != "design":
        return "research"
    return "reuse" if same and (not plan or plan.route == "reuse") else "full"


def performance(calls, ctx, retriever):
    s = Scenario(**ctx["scenario"])
    bundle = performance_tools(s,ctx["intent"],ctx["question"],retriever)
    result = calls.react(PERFORMANCE, {k:ctx[k] for k in ("question","scenario","intent","retry")}, bundle)
    return {"evidence":result["search_evidence"],"measurement":result.get("lookup_measurements",{})}


def cost(calls, ctx):
    s = Scenario(**ctx["scenario"])
    result = calls.react(COST, {k:ctx[k] for k in ("scenario","measurement")}, cost_tools(s))
    return {**result["estimate_resources"],**result.get("budget_hours",{})}


def audit(ctx):
    s = Scenario(**ctx["scenario"])
    intent = ctx["intent"]
    docs = {d["id"] for d in ctx["evidence"]["docs"]}
    if not set(required_docs(s, intent, ctx["question"])).issubset(docs):
        return False
    if ctx["measurement"] != lookup(s,intent):
        return False
    if intent == "design":
        price = estimate(s)
        if s.budget is not None:
            price["max_hours"] = allowed_hours(s)
        return price == ctx["resources"]
    if intent == "compare":
        return len(ctx["measurement"]["rank"]) == 5
    return True


def validate(calls, ctx):
    if not audit(ctx):
        return {"retry_requested":True, "invalid":True, "advice":""}
    data = {k:ctx[k] for k in ("question","scenario","intent","measurement","resources","evidence")}
    proposal = calls.structured(VALIDATOR,data,Recommendation)
    fallback = ""
    if ctx["intent"] == "knowledge":
        fallback = ctx["evidence"]["docs"][0]["text"]
    if proposal:
        ids = {d["id"] for d in ctx["evidence"]["docs"]}
        if proposal.retry or not proposal.evidence_ids or not set(proposal.evidence_ids).issubset(ids):
            return {"retry_requested":True,"invalid":False,"advice":fallback}
        if not re.search(r"\d|https?:|[<>]",proposal.advice):
            return {"retry_requested":False,"invalid":False,"advice":proposal.advice,
                    "cited":proposal.evidence_ids}
    return {"retry_requested":False,"invalid":False,"advice":fallback}
