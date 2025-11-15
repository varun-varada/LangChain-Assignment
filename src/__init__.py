import os
from src.rag_pipeline import build_index, answer_query

if not os.path.exists("vstore"):
    print("Building index...")
    build_index()

print("Enter your question (empty to exit):")
while True:
    q = input("Q> ").strip()
    if not q:
        break
    out = answer_query(q)
    print("\nAnswer:\n", out.get("result") or out.get("answer"))
    print("\nSources:")
    for d in out["source_documents"]:
        print("-", d.metadata.get("source", "unknown"))
