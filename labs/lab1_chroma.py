import chromadb
from rag import chunks,get_embedding,search

db = chromadb.PersistentClient(path="labs/chroma_db")

collection = db.get_or_create_collection(name="zorvex_kb",metadata={"hnsw:space":"cosine"})

if collection.count() == 0:
    collection.add(
        ids = [f"{c['source']}#{c['chunk_id']}" for c in chunks],
        embeddings=[c["vector"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas = [{"source":c["source"],"chunk_id":c["chunk_id"]} for c in chunks],
    )

print("Chunks in ChromaDB:",collection.count())

question = "How manu weeks of maternity leave do we get?"

chroma = collection.query(query_embeddings=[get_embedding(question)],n_results=2)
mine = search(question,top_k=2)

for i in range(2):
    chunk_id = chroma["ids"][0][i]
    distance = chroma["distances"][0][i]
    similarity = 1-distance
    print(chunk_id,round(similarity,3))

for r in mine:
    chunk_id = r["source"] + "#" + str(r["chunk_id"])
    print(chunk_id,round(r["score"],3))


# def search_knowledge_base(query):
#     result = collection.query(query_embeddings=[get_embedding(query)], n_results=2)

#     log(f" Knowledge base search: {query}")

#     blocks = []
#     for i in range(len(result["ids"][0])):
#         chunkId = result["ids"][0][i]                 # "leave_policy.txt#3"
#         chunkText = result["documents"][0][i]         # chunk ka text
#         similarity = 1 - result["distances"][0][i]
#         log(f" {similarity:.2f}-{chunkId}")

#         block = f"[{chunkId}]\n{chunkText}"
#         blocks.append(block)
#     return "\n\n".join(blocks)

