import chromadb
from rag import get_embedding,search

db = chromadb.PersistentClient(path="labs/chroma_db")

collection = db.get_or_create_collection(name="zorvex_kb",metadata={"hnsw:space":"cosine"})


TEST_SET = [
    {"question": "How many weeks of maternity leave do I get?",   "expected": "leave_policy.txt#3"},
    {"question": "How long is the notice period?",                 "expected": "hr_docs.txt#4"},
    {"question": "When can we deploy to production?",              "expected": "tech_docs.txt#1"},
    {"question": "What is the health insurance cover amount?",     "expected": "medical_policy.txt#0"},
    {"question": "How much is the referral bonus?",                "expected": "hiring_process.txt#2"},
    {"question": "What caused incident INC-4021?",                 "expected": "rca_docs.txt#2"},
    {"question": "What is the daily allowance on business trips?", "expected": "travel_expense.txt#2"},
    {"question": "Can I work from home?",                          "expected": "hr_docs.txt#1"},
]

my_hits = 0
chroma_hits = 0

for test in TEST_SET:
    question = test["question"]
    expected = test["expected"]

    #1. MY RAG
    mine = search(question,top_k=2)
    my_ids = []
    for r in mine:
        my_ids.append(r["source"] + "#" + str(r["chunk_id"]))

    #2. ChromaDB
    result = collection.query(query_embeddings=get_embedding(question),n_results=2)
    chroma_ids = result["ids"][0]

    #3. check: Is the expected chunk is in the top 2 ? 
    my_pass = expected in my_ids
    chroma_pass = expected in chroma_ids

    if my_pass:
        my_hits+=1

    if chroma_pass:
        chroma_hits+=1

    print(question)
    print(" expected: ",expected)
    print(" my RAG: ",my_ids, "Pass" if my_pass else "FAIL")
    print(" ChromaDB: ", chroma_ids,"Pass" if chroma_pass else "FAIL")

total = len(TEST_SET)

print("\nHit rate @2")
print(" My RAG: ",my_hits,"/",total)
print(" ChromaDB: ",chroma_hits,"/",total)
