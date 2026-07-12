def build_prompt(context, question):
    return f"""
You are a document question answering assistant.

Use only the context below.
Give a short, direct, specific answer.
Do not add unrelated details.
If the answer is not available in the context, say:
The answer is not available in the uploaded document.

Context:
{context}

Question:
{question}

Answer:
"""