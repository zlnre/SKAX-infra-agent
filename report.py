"""UTF-8 export built from the same result displayed by Streamlit."""
def report(result):
    s=result["scenario"]
    rows=["Orbit GPU Studio   |   분석 리포트", result["mode"], "",
          result["question"] or "설정 조건으로 분석",result["answer"]]
    if result.get("advice") and result["advice"]!=result["answer"]:
        rows.append(result["advice"])
    if result["intent"]=="design":
        m,r=result["measurement"],result["resources"]
        rows.extend(["", "Llama 3.1 8B Instruct",
            f'{s["task"]} · 동시 {s["users"]}명 · 목표 {s["goal"]:g}초',
            f'월 {s["hours"]}시간 · 예산 '+("미설정" if s["budget"] is None else f'${s["budget"]:,.2f}'),
            f'{r["gpu"]} {r["count"]}장 · {r["instance"]} 기준 서버 {r["servers"]}대',
            f'시간당 ${r["hourly"]} · 월 예상 비용 ${r["cost"]:,.2f}',
            f'월 GPU 전력 사용량 {r["kwh"]:g} kWh (최대 {r["watts"]} W 기준 추정)'])
        if m["available"]:
            raw=m["raw"]
            rows.extend([f'토큰 {raw["input_tokens"]} / {raw["output_tokens"]} · '
                         f'E2E {raw["e2e_ms"]} ms · TTFT {raw["ttft_ms"]} ms',
                         f'초당 요청 {raw["rps"]}건 · 초당 출력 {raw["tps"]}토큰'])
        rows.extend(["", "서버 수는 기준 구성입니다. 가장 적은 필요 서버 수는 별도 부하 시험으로 검증하세요.",
            "Cisco 공개 벤치마크와 AWS 미국 동부 인스턴스의 가격 예시를 조합했습니다.",
            "저장소·네트워크·세금은 제외했습니다. 전력량은 서버 전체 실측치와 다를 수 있습니다."])
    if result["intent"]=="compare":
        rows.extend([r["gpu"]+f'  {r["throughput"]:,} tokens/s' for r in result["measurement"]["rank"]])
    rows+=["","검토 자료"]
    for d in result["evidence"]["docs"]:
        rows += [d["title"], d["text"], d["source"], ""]
    rows.extend(["실행 단계"]+[e["label"]+" · "+e["detail"] for e in result["trace"]])
    return "\n".join(rows)
