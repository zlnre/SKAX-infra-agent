"""Reports availability, never names, keys, endpoint URLs or model output."""
from config import Settings
from rag import DB, DOCS
from tools import estimate, Scenario


if __name__ == "__main__":
    cfg=Settings.read()
    checks={"Azure endpoint":bool(cfg.endpoint), "Azure key":bool(cfg.key),
            "Chat deployment":bool(cfg.chat), "Embedding deployment":bool(cfg.embedding)}
    for label,found in checks.items():
        print(label, "OK" if found else "MISSING")
    print("Chat setup:", "configured" if cfg.ready and cfg.chat else "local demo")
    print("Embedding setup:", "configured" if cfg.ready and cfg.embedding else "local n-gram")
    print("Cisco:",len(DB["cisco"]), "Koyeb:",len(DB["koyeb"]), "RAG:",len(DOCS))
    assert estimate(Scenario())["cost"]==186.10
    print("Pricing test: OK. Network requests: 0.")
