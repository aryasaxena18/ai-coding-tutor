from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return [c.strip() for c in text.split("\n\n") if c.strip()]

def retrieve(question, chunks, top_k=2):
    chunk_vectors = model.encode(chunks)
    q_vector = model.encode(question)
    scores = util.cos_sim(q_vector, chunk_vectors)[0].tolist()
    ranked = sorted(zip(scores, chunks), reverse=True)
    return ranked[:top_k]

if __name__ == "__main__":
    chunks = load_chunks("notes.txt")
    question = input("Sawal: ")
    for score, chunk in retrieve(question, chunks):
        print(round(score, 2), "-", chunk)