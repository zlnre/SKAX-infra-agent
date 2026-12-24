"""Grounding documents from the capstone data. No external vector-store service."""
import hashlib
import json
import re
import threading
import unicodedata
from functools import lru_cache

import faiss
import numpy as np
from langchain_core.embeddings import Embeddings

from config import ROOT

DATA = ROOT / "data"
DB = json.loads((DATA / "dataset.json").read_text(encoding="utf-8"))


def corpus():
    """One independently citable passage per measurement or definition."""
    items = json.loads((DATA / "knowledge.json").read_text(encoding="utf-8"))
    for row in DB["cisco"]:
        items.append({"id": f'c{row["table"]}_{row["users"]}',
            "title": f'Cisco 표 {row["table"]} · {row["task"]} {row["users"]}명',
            "source": "cisco",
            "text": f'Llama 3.1 8B Instruct, L40S 1장. 입력 {row["input_tokens"]} / 출력 '
                    f'{row["output_tokens"]} 토큰. 동시 {row["users"]}건. 전체 완료 {row["e2e_ms"]} ms, '
                    f'첫 토큰 {row["ttft_ms"]} ms, 초당 요청 {row["rps"]}건.'})
    for i, row in enumerate(DB["gpus"]):
        items.append({"id": f"gpu{i}", "title": row["gpu"]+" 사양", "source": row["url"],
            "text": f'{row["interface"]}, 메모리 {row["vram_gb"]} GB, 대역폭 {row["bw_gbs"]} GB/s, '
                    f'{row["basis"]} {row["watts"]} W.'})
    for i, row in enumerate(DB["cloud"]):
        items.append({"id": f"cloud{i}", "title": row["provider"]+" "+row["instance"],
            "source": row["url"], "text": f'프로젝트 요금표. {row["gpu"]}, {row["region"]}, '
                f'{row["billing"]} 시간당 {row["usd_hour"]} USD. '+row.get("note", "")})
    result = {}
    for d in items:
        doc = {k: " ".join(unicodedata.normalize("NFC", v).split()) for k, v in d.items()}
        doc["source"] = DB["sources"].get(doc["source"], doc["source"])
        if doc["id"] in result or not doc["source"].startswith("https://"):
            raise ValueError("문서 ID 또는 출처 확인 필요")
        result[doc["id"]] = doc
    return result


DOCS = corpus()


class LocalEmbedding(Embeddings):
    """Offline, deterministic character n-gram vectors, distinct from semantic Azure embeddings."""
    def embed_query(self, text):
        v = np.zeros(2048, dtype="float32")
        for word in re.findall(r"[가-힣a-z0-9]+", text.lower()):
            for n in (1, 2, 3):
                for j in range(len(word) - n + 1):
                    token = word[j:j+n].encode()
                    bucket = int.from_bytes(hashlib.blake2s(token, digest_size=4).digest(), "little")
                    v[bucket % len(v)] += 0.4 if n == 1 else 1.0
        return v.tolist()

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


class Index:
    def __init__(self, encoder):
        self.encoder = encoder
        self.ids = list(DOCS)
        rows = [d["title"]+" "+d["text"] for d in DOCS.values()]
        vectors = np.asarray(encoder.embed_documents(rows), dtype="float32")
        if not np.isfinite(vectors).all() or len(vectors) != len(rows):
            raise ValueError("임베딩 확인 필요")
        faiss.normalize_L2(vectors)
        self.db = faiss.IndexFlatIP(vectors.shape[1])
        self.db.add(vectors)

    def nearest(self, query):
        v = np.asarray([self.encoder.embed_query(query)], dtype="float32")
        faiss.normalize_L2(v)
        _, ids = self.db.search(v, 6)
        return [self.ids[i] for i in ids[0] if i >= 0]


@lru_cache(maxsize=1)
def offline_index():
    return Index(LocalEmbedding())


class Retriever:
    def __init__(self, settings):
        self.settings = settings
        self.encoder = settings.ready and settings.embedding
        self.index = None
        self.lock = threading.Lock()

    def search(self, query, required=()):
        mode = "로컬 문자 임베딩"
        with self.lock:
            try:
                if self.encoder:
                    if self.index is None:
                        self.index = Index(self.settings.embedder())
                    ids = self.index.nearest(query)
                    mode = "Azure 임베딩"
                else:
                    ids = offline_index().nearest(query)
            except Exception:
                self.encoder = None
                ids = offline_index().nearest(query)
                mode = "Azure 임베딩 오류 → 로컬 검색"
        # Exact condition matches always precede similarity candidates.
        found = list(dict.fromkeys([*required, *ids]))
        return {"engine": mode+" · FAISS",
                "docs": [DOCS[k] for k in found[:max(len(required), 4)]]}
