from app.repositories.bm25_repository import BM25Repository

# --- Demo 1: the hand-worked example ---
docs = [
    "Python is used for machine learning",
    "JavaScript is used for web development",
    "Python and machine learning are popular",
]
bm25 = BM25Repository()
bm25.add(docs)

for q in ["Python machine learning", "web development"]:
    print(f"\nQuery: {q}")
    for idx, score in bm25.search(q, k=3):
        print(f"  {score:.3f}  D{idx + 1}: {docs[idx]}")

# --- Demo 2: exact ID lookup ---
policy = [
    "Employees may work remotely two days per week.",
    "Policy number HPL-98472 governs expense reimbursement.",
    "Policy number HPL-11200 governs travel allowance.",
]
bm25b = BM25Repository()
bm25b.add(policy)

print("\nQuery: HPL-98472")
for idx, score in bm25b.search("HPL-98472", k=3):
    print(f"  {score:.3f}  {policy[idx]}")