import os
from rag import client,search

MODEL = os.getenv("MODEL")

def ask_llm(prompt):
    response = client.chat.completions.create(
        model = MODEL,
        messages=[{"role":"user","content":prompt}],
        temperature = 0
    )
    text = response.choices[0].message.content
    return text.split("</think>")[-1].strip()

def get_context(question):
    results = search(question,top_k=2)
    return "\n\n".join(r["text"] for r in results)

def generate_answer(question,context):
    prompt=(
        "Answer the question using ONLY the context."
        "If the answer is not in the context, say 'I Couldn't find this.' \n\n"
        f"Context:\n{context}\n\nQuestion:{question}\nAnswer in one sentence."
    )

    return ask_llm(prompt)

def judge(context,answer):
    prompt = (
        "You are a strict evaluator. Check if EVERY fact in the answer is supported by the context.\n"
        "Reply with PASS or FAIL on the first line, and a one-line reason on the second line.\n\n"
        f"Context:\n{context}\n\nAnswer:\n{answer}"
    )
    return ask_llm(prompt)

question = "How many weeks of maternity leave do I get?"

context = get_context(question)

answer = generate_answer(question,context)

print("\nJudge (real answer): ",judge(context,answer))

fake_answer = "Maternity leave is 52 weeks of paid leave."

print("\nJudge (fake answer):",judge(context,fake_answer))