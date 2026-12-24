"""Run with streamlit run app.py."""
import base64
import html
import json

import httpx
import streamlit as st

from config import ROOT, env, Settings
from graph import Advisor
from rag import DB, Retriever
from report import report
from tools import Scenario, TASKS, PAIRS, SPEC, row_for

st.set_page_config(page_title="Orbit GPU Studio", page_icon="🪐", layout="wide",
                   initial_sidebar_state="collapsed")
ss = st.session_state
assets = ROOT / "assets"
icons = json.loads((assets/"icons.json").read_text(encoding="utf-8"))
logo = (assets/"orbit.svg").read_text(encoding="utf-8")
chip = base64.b64encode((assets/"chip.webp").read_bytes()).decode()
endpoint = env("ORBIT_API_URL").rstrip("/")
headers = {"Authorization": "Bearer "+env("ORBIT_API_TOKEN")} if env("ORBIT_API_TOKEN") else {}


def show(s):
    st.markdown(s,unsafe_allow_html=True)


def icon(k,n=18):
    return (f'<svg width="{n}" height="{n}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">{icons[k]}</svg>')


def title(ic,t):
    show(f'<div class="h">{icon(ic,22)}{html.escape(t)}</div>')


def tag(ok,text):
    color="gray" if ok is None else ("" if ok else "w")
    return f'<span class="tag {color}">{text}</span>'


@st.cache_resource
def search_index():
    return Retriever(Settings.read())


def start():
    ss.advisor=Advisor(retriever=search_index())
    ss.result=ss.advisor.run(scenario=Scenario(),preview=True)
    ss.recent=[]
    ss.sess=None
    ss.epoch=ss.get("epoch",0)+1


def execute(question="", scenario=None, intent="design"):
    with st.status("분석을 진행하고 있어요", expanded=False) as status:
        try:
            if endpoint:
                # Seed a new remote session with the visible setup when chatting.
                def remote(payload):
                    resp=httpx.post(endpoint+"/v1/analyze", json=dict(payload,session=ss.sess),
                                    headers=headers, timeout=160)
                    resp.raise_for_status()
                    data=resp.json()
                    ss.sess=data["session"]
                    return data["result"]
                if not ss.sess and question and ss.result["scenario"]!=Scenario().model_dump():
                    remote({"scenario":ss.result["scenario"]})
                output=remote({"question":question,"scenario":scenario,"intent":intent})
            else:
                output=ss.advisor.run(question,scenario,intent,callback=lambda msg:status.write(msg))
        except (httpx.HTTPError,ValueError,KeyError,RuntimeError):
            status.update(label="연결이나 입력을 확인한 뒤 다시 실행하세요.",state="error")
            st.error("세션이 만료된 경우 새 분석을 시작하세요. 별도 API 사용 시 서버 주소와 인증 설정을 확인하세요.")
            st.stop()
        status.update(label="분석 완료",state="complete")
    ss.result=output
    ss.recent=([output]+ss.recent)[:8]
    ss.epoch+=1
    st.rerun()


def results(d):
    s,m,r=d["scenario"],d["measurement"],d["resources"]
    if d["intent"]=="other":
        st.warning(d["answer"])
        return
    if d["intent"]=="compare":
        with st.container(key="rank"):
            title("ChartColumn","GPU 5종 처리량 비교")
            st.caption(f'Koyeb  ·  입력 / 출력 {s["pair"]} 토큰  ·  동시 {s["batch"]}건  ·  tokens/s')
            rows=m["rank"]
            bars=[]
            for row in rows:
                v=row["throughput"]
                bars.append(f'<div class="rnk"><b>{row["gpu"]}</b><div><i style="width:{100*v/rows[0]["throughput"]}%"></i></div><strong>{v:,}</strong></div>')
            show("<section>"+"".join(bars)+"</section>")
            st.caption("동일한 토큰 길이와 동시 요청 조건에서의 전체 처리량입니다.")
        return
    if d["intent"]=="catalog":
        with st.container(key="params"):
            title("Database","GPU 사양과 클라우드 단가")
            a,b=st.tabs(["인스턴스 14종","GPU 14종"])
            a.dataframe([{"제공사":v["provider"],"인스턴스":v["instance"],"GPU":v["gpu"],
                        "수량":v["count"],"USD/h":v["usd_hour"],"리전":v["region"]} for v in DB["cloud"]],
                        hide_index=True,use_container_width=True,height=296)
            a.caption("p5.48xlarge는 원본 수량과 공식 사양이 달라 수량을 비워 두었습니다.")
            b.dataframe([{"GPU":v["gpu"],"메모리 GB":v["vram_gb"],"대역폭 GB/s":str(v["bw_gbs"]),
                          "전력 W":v["watts"],"기준":v["basis"]} for v in DB["gpus"]],
                        hide_index=True,use_container_width=True,height=296)
        return
    if d["intent"]=="knowledge":
        return
    if m["available"]:
        time=f'{m["seconds"]:.2f}<small>초</small>'
        met=tag(m["met"],"목표 충족" if m["met"] else "목표 초과")
        label="벤치마크 기반 GPU 후보"
    else:
        time="미측정"
        met=tag(None,"판정 보류")
        label="비용 예시용 기준 GPU"
    cost_color="#bd5011" if r["within"] is False else "#6042df"
    money="" if r["within"] is None else tag(r["within"],"예산 이내" if r["within"] else "예산 초과")
    def metric(ic,name,value,note,color="#121a37"):
        return (f'<div class="kpi"><div class="m-key">{icon(ic)}{name}</div><strong style="color:{color}">'
                f'{value}</strong><div class="unitnote">{note}</div></div>')
    show(f"""<div class="hero-box"><div class="hero-top">
<img alt="" class="chip" src="data:image/webp;base64,{chip}">
<div class="hdr">{icon("Cpu",19)} {label}</div>
<div class="herotitle">{r["gpu"]} <i>× {r["count"]}</i></div>
<div class="herospec">{SPEC["vram_gb"]} GB VRAM　·　{SPEC["bw_gbs"]} GB/s　·　{SPEC["watts"]} W</div></div>
<div class="metrics">
{metric("Timer","답변 완료시간",time,met+f' {s["goal"]:g}초 기준')}
{metric("Cloud","시간당 요금",'$'+str(r["hourly"]),'AWS '+r["instance"])}
{metric("Wallet","월 예상 비용",f'${r["cost"]:,.2f}',money+f' {s["hours"]}시간',cost_color)}
</div><div class="usage">
<div class="m-key">{icon("Server")}기준 서버 수　<b>{r["servers"]}대</b></div>
<div class="m-key">{icon("Zap")}월 GPU 전력 사용량　<b>{r["kwh"]:g} kWh</b></div>
<span class="micro">최대 {r["watts"]} W 기준 추정</span></div></div>""")


show("<style>"+(assets/"style.css").read_text(encoding="utf-8")+"</style>")
if "advisor" not in ss:
    start()
d=ss.result
s=Scenario(**d["scenario"])
key=str(ss.epoch)
brand,public_site,helpcol,reset=st.columns([4.6,1.65,1.3,1.15])
with brand:
    show(f'<div class="brand">{logo} Orbit GPU <span>AI 인프라 설계</span></div>')
with public_site:
    st.link_button("스튜디오 열기 ↗", "https://orbit-gpu-studio-v72.choicetruffle64.chatgpt.site/studio", use_container_width=True,
                   help="기존 공개 스튜디오 데모를 새 탭에서 엽니다.")
with helpcol:
    with st.popover("데이터 정보",use_container_width=True):
        st.write("**캡스톤 데이터셋**")
        st.write("GPU 14종 · 클라우드 14개 · 성능 측정 57건 · 시나리오 21개")
        st.caption("성능은 Cisco의 L40S 1장 시험 결과입니다. AWS 미국 동부 리전 단가는 별도 자료이며 실시간 가격이 아닙니다. GPU 전력량은 CPU·냉각을 제외한 최대 사양 기준 추정입니다.")
        st.divider()
        cfg=ss.advisor.settings
        st.write("**연결 정보**")
        if endpoint:
            st.caption("별도 FastAPI 서버 · 분석 후 실행 기록에서 상태 확인")
        else:
            st.caption("채팅 모델 · "+("설정 감지" if cfg.ready and cfg.chat else "로컬 데모"))
            st.caption("검색 · "+("Azure 설정 감지" if cfg.ready and cfg.embedding else "로컬 임베딩")+" + FAISS")
        st.caption("첫 화면은 API 호출이 없는 예시입니다. 입력을 바꾸고 분석을 실행하면 실제 모드를 표시합니다.")
with reset:
    if st.button("새 분석",use_container_width=True):
        if endpoint and ss.sess:
            try:
                httpx.delete(endpoint+"/v1/session",headers={**headers,"X-Orbit-Session":ss.sess},timeout=4)
            except httpx.HTTPError:
                pass
        start()
        st.rerun()
on="live" if d["mode"]=="Azure OpenAI" else ""
show(f'<div class="studio-title"><b>GPU 설계 스튜디오</b><div class="mode {on}">{html.escape(d["mode"])}</div></div>')
left,right=st.columns([1,2.27],gap="medium")
with left:
    with st.container(key="work"):
        title("SlidersHorizontal","워크로드 설정")
        show('<div class="tiny-line">'+icon("Cpu",17)+' Llama 3.1 8B Instruct</div>')
        with st.form("setup"+key, border=False):
            task=st.selectbox("작업 유형",TASKS,index=TASKS.index(s.task))
            options=sorted({1,10,50,s.users})
            users=st.radio("동시 사용자 수",options,index=options.index(s.users),
                           format_func=lambda x:f"{x}명",horizontal=True)
            goal=st.number_input("목표 응답시간 (초)",0.01,600.0,float(s.goal),0.1,format="%.2f")
            hours=st.number_input("월 사용 시간",1,744,int(s.hours),1)
            budget=st.number_input("월 예산 (USD)",0.0,10000000.,s.budget,10.,format="%.2f",placeholder="선택 사항")
            if st.form_submit_button("인프라 분석하기",type="primary",use_container_width=True):
                execute(scenario={**s.model_dump(),"task":task,"users":users,"goal":goal,"hours":hours,"budget":budget})
        st.caption("조건 변경 후 분석 버튼을 눌러 주세요.")
    with st.expander("GPU 비교 · 요금표"):
        pair=st.selectbox("입력 / 출력 토큰",PAIRS,index=PAIRS.index(s.pair),key="p"+key)
        batch=st.selectbox("동시 요청 수",[1,8,32],index=[1,8,32].index(s.batch),key="b"+key)
        if st.button("GPU 5종 비교",use_container_width=True):
            execute(scenario={**s.model_dump(),"pair":pair,"batch":batch},intent="compare")
        if st.button("GPU 사양과 요금표",use_container_width=True):
            execute(scenario=s.model_dump(),intent="catalog")
    if len(ss.recent)>1:
        with st.expander("이전 결과 다시 보기"):
            for i,item in enumerate(ss.recent[1:]):
                prev=item["scenario"]
                label=item["question"] or f'{prev["task"]} · {prev["users"]}명 · {prev["hours"]}시간'
                if st.button(label[:42],key=f"hist{i}",use_container_width=True):
                    ss.advisor=Advisor(retriever=search_index())
                    ss.advisor.run(scenario=prev,preview=True,intent="compare" if item["intent"]=="compare" else "design")
                    ss.sess=None
                    ss.result=item
                    ss.epoch+=1
                    st.rerun()

with right:
    results(d)
    with st.container(key="insight"):
        title("Sparkles","Orbit 인사이트")
        if d.get("question"):
            st.caption("질문　"+d["question"])
        if d["intent"]!="other":
            show('<div class="answer">'+html.escape(d["answer"])+'</div>')
        if d.get("advice") and d["advice"]!=d["answer"]:
            st.write(d["advice"])
        with st.form("ask",border=False,clear_on_submit=True):
            query,send=st.columns([5,1])
            q=query.text_input("후속 질문",placeholder="예) 50명이 동시에 요약하면 4초 안에 가능할까?",label_visibility="collapsed",max_chars=700)
            if send.form_submit_button("질문",type="primary",use_container_width=True) and q.strip():
                execute(q.strip())
        st.caption("후속 질문은 마지막으로 분석한 조건을 이어갑니다.")
    with st.expander("분석 근거와 실행 기록"):
        st.caption(d["mode"]+"　/　"+d["evidence"]["engine"])
        show('<div class="graphbar">'+' → '.join('<b>'+html.escape(t["label"])+'</b>' for t in d["trace"])+'</div>')
        for item in d["trace"]:
            st.caption("　·　".join([item["label"],item["detail"],*item["events"]]))
        for doc in d["evidence"]["docs"]:
            st.markdown(f'**[{doc["title"]}]({doc["source"]})**')
            st.caption(doc["text"])
        st.caption("GPU 수와 측정 환경이 불명확한 Koyeb 처리량은 E2E 판정에 사용하지 않습니다.")
    if d["intent"]!="other":
        st.download_button("리포트 저장",report(d).encode("utf-8-sig"),"OrbitGPU-report.txt","text/plain")
st.caption("L40S 한 장의 공개 벤치마크와 AWS 요금표를 기준으로 합니다. 실제 운영 환경에서 성능과 청구 금액을 확인하세요.")
