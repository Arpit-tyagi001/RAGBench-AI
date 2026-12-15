from pathlib import Path

from app.container import ingestion_service, retrieval_service

DOC = Path("data/uploads/sample_handbook.txt") # use data/uploads/... if that is where yours is
QUERIES = [
    "How often can I work remotely?",
    "How much time off do I get each year?",
    "HPL-98472",
    "ERR-4021",
    "Who is Priya Raghunathan?",
    "Can I get a laptop approved under HPL-98427?",
]
K = 3

print("Chunks created:", ingestion_service.ingest(DOC, DOC.name))

for q in QUERIES:
    print(f"\n{'=' * 70}\nQUERY: {q}")
    for name, results in retrieval_service.compare(q, K).items():
        print(f"  {name.upper()}:")
        if not results:
            print("    (no match)")
        for r in results:
            print(f"    {r.score:7.4f}  {r.chunk.text[:55]}")