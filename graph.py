"""A private, bounded LangGraph session shared by Streamlit and FastAPI."""
from threading import RLock
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from agents import Calls, workload, supervise, performance, cost, validate
from config import Settings
from rag import Retriever
from tools import Scenario

LABELS = {"workload":"요청 해석", "supervisor":"작업 계획", "performance":"성능·근거 검색",
          "cost":"비용·전력 계산", "validation":"결과 검증", "finish":"답변 생성"}


class State(TypedDict, total=False):
    request: dict
    previous: dict
    current: dict


def compose(ctx):
    mode = ctx["intent"]
    s, m, r = ctx["scenario"],ctx["measurement"],ctx["resources"]
    if ctx.get("invalid"):
        return "출처와 계산값을 대조하지 못해 분석을 중단했습니다. 조건을 확인하고 다시 시도해 주세요."
    if mode=="other":
        return ctx["notice"]
    if mode=="catalog":
        return "클라우드 요금은 인스턴스 전체의 시간당 가격입니다. GPU 개수와 리전, 세부 규격을 함께 확인하세요."
    if mode=="knowledge":
        return ctx.get("advice") or ctx["evidence"]["docs"][0]["text"]
    if mode=="compare":
        top=m["rank"][0]
        return (f'입력/출력 {s["pair"]}토큰, 동시 {s["batch"]}건에서 {top["gpu"]}의 공개 처리량이 '
                f'초당 {top["throughput"]:,}토큰으로 가장 높습니다. 장비 수가 미공개여서 장당 성능이나 응답시간은 판정할 수 없습니다.')
    if m["available"]:
        diff=abs(m["seconds"]-s["goal"])
        gap=f"{diff:.2f}" if diff>=0.1 else f"{diff:.4f}".rstrip("0").rstrip(".")
        delta = "목표와 같습니다" if diff < 0.000001 else (
            f'목표보다 약 {gap}초 빠릅니다' if m["met"] else f'목표를 약 {gap}초 초과합니다')
        sentence = f'{s["task"]} · 동시 {s["users"]}명에서 답변 완료시간은 {m["seconds"]:.2f}초로 {delta}.'
    else:
        sentence = (f'동시 {s["users"]}명에 해당하는 측정값이 없어 응답시간 판정을 보류합니다. '
                    '1·10·50명 중 선택하거나 같은 조건에서 부하 시험을 진행하세요. 비용은 기준 서버 1대의 예시입니다.')
    money = ""
    if r["balance"] is not None:
        money = (' 예산과 동일합니다.' if r["balance"]==0 else
                 f' 예산보다 {abs(r["balance"]):,.2f}달러 '+'적습니다.' if r["within"] else
                 f' 예산을 {abs(r["balance"]):,.2f}달러 초과합니다.')
        money += f' 이 예산으로 월 최대 {r["max_hours"]}시간 운용할 수 있습니다.'
    return sentence+f' 월 {s["hours"]}시간 기준 비용은 {r["cost"]:,.2f}달러입니다.'+money


class Advisor:
    """One instance per conversation. No class-level memory or shared graph checkpoints."""
    def __init__(self, settings=None, retriever=None):
        self.settings = settings or Settings.read()
        self.retriever = retriever or Retriever(self.settings)
        self.lock = RLock()
        self.config = {"configurable":{"thread_id":"session"}, "recursion_limit":18}
        self.turns = 0
        self.last = {}
        self._compile()

    def _compile(self):
        g = StateGraph(State)
        for name in LABELS:
            g.add_node(name, getattr(self, "_"+name))
        g.add_edge(START,"workload")
        g.add_edge("workload","supervisor")
        g.add_conditional_edges("supervisor", lambda state: state["current"]["route"],
            {"clarify":"finish","reuse":"cost","research":"performance","full":"performance"})
        g.add_conditional_edges("performance", lambda state: state["current"]["intent"]=="design",
                                {True:"cost",False:"validation"})
        g.add_edge("cost","validation")
        g.add_conditional_edges("validation",lambda state:state["current"]["repeat"],
                                {True:"performance",False:"finish"})
        g.add_edge("finish",END)
        self.graph = g.compile(checkpointer=InMemorySaver())

    def _record(self, name, note):
        self.trace.append({"step":name, "label":LABELS[name],"detail":note,
                           "events":self.calls.events[:]})
        self.calls.events.clear()
        if self.callback:
            self.callback(LABELS[name])

    def _workload(self,state):
        req=state["request"]
        s,intent,notice=workload(self.calls,req,state.get("previous",{}))
        self._record("workload", "입력 보완 요청" if notice else f"{s.task} · 월 {s.hours}시간")
        return {"current":{"scenario":s.model_dump(),"intent":intent,
          "question":req.get("question",""),"notice":notice,"retry":0,
          "measurement":{},"resources":{},"evidence":{"engine":"미사용","docs":[]}}}

    def _supervisor(self,state):
        ctx=dict(state["current"])
        prev=state.get("previous",{})
        route=supervise(self.calls,ctx,prev)
        ctx["route"]=route
        if route == "reuse":
            ctx.update({k:prev[k] for k in ("measurement","evidence")})
        self._record("supervisor",{"full":"성능 조회와 비용 분석","reuse":"이전 측정값 재사용",
                                    "research":"자료 조회","clarify":"조건 확인"}[route])
        return {"current":ctx}

    def _performance(self,state):
        ctx=dict(state["current"])
        retriever = self.local_retriever if self.preview else self.retriever
        ctx.update(performance(self.calls,ctx,retriever))
        self._record("performance",ctx["evidence"]["engine"])
        return {"current":ctx}

    def _cost(self,state):
        ctx=dict(state["current"])
        ctx["resources"]=cost(self.calls,ctx)
        self._record("cost","인스턴스 단가와 GPU 전력 사양 적용")
        return {"current":ctx}

    def _validation(self,state):
        ctx=dict(state["current"])
        ctx.update(validate(self.calls,ctx))
        ctx["repeat"]=ctx["retry_requested"] and ctx["retry"]<1
        if ctx["repeat"]:
            ctx["retry"]+=1
        self._record("validation","근거 재검색" if ctx["repeat"] else
            "검증 보류" if ctx["invalid"] else "원본 및 계산식 대조")
        return {"current":ctx}

    def _finish(self,state):
        ctx=dict(state["current"])
        ctx["answer"]=compose(ctx)
        if ctx.get("invalid"):
            ctx.update(measurement={},resources={},intent="other")
        if ctx.get("retry_requested"):
            ctx["advice"]=""
        self._record("finish","분석 결과와 출처 전달")
        ctx["trace"]=self.trace[:]
        ctx["mode"]=("예시 · 로컬" if self.preview else "연결 오류 · 로컬 보완" if self.calls.failed
                     else "Azure OpenAI" if self.calls.used else "로컬 데모")
        updates={"current":ctx}
        if ctx["intent"]!="other":
            updates["previous"]={k:ctx[k] for k in ("scenario","intent","measurement","evidence","mode")}
        return updates

    def run(self, question="", scenario=None, intent="design", preview=False, callback=None):
        """The first preview never spends Azure tokens. A form submission specifies full conditions."""
        if not isinstance(question,str) or len(question)>700:
            raise ValueError("질문은 700자 이내로 입력하세요.")
        if intent not in ("design","compare","knowledge","catalog"):
            raise ValueError("지원하는 분석 유형을 선택하세요.")
        if scenario is not None:
            scenario=Scenario.model_validate(scenario).model_dump()
            if intent=="compare" and scenario["batch"] not in (1,8,32):
                raise ValueError("동시 요청은 1·8·32건만 지원합니다.")
        with self.lock:
            self.trace=[]
            self.callback=callback
            self.preview=preview
            self.calls=Calls(None)
            if preview:
                self.local_retriever=Retriever(Settings("","","","","",True))
            else:
                try:
                    self.calls.model=self.settings.model()
                except Exception as err:
                    self.calls.failed_call(err)
            req={"question":question,"scenario":scenario,"intent":intent}
            data={"request":req}
            if self.turns>=10:
                self._compile()
                self.turns=0
            if not self.turns:
                data["previous"]=self.last
            try:
                result=self.graph.invoke(data,config=self.config)
                self.turns+=1
                self.last=result.get("previous",{})
                return result["current"]
            finally:
                self.callback=None
