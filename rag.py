from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from functools import lru_cache

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return [c.strip() for c in text.split("\n\n") if c.strip()]

def load_pdf_chunks(path, size=120, overlap=30):
    reader = PdfReader(path)
    text = " ".join(page.extract_text() or "" for page in reader.pages)
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)]

@lru_cache(maxsize=5)
def embed_chunks(chunks):
    print("Naye embeddings ban rahe hain...")
    return model.encode(list(chunks))

def retrieve(question, chunks, top_k=2):
    if not chunks:
        return []
    chunk_vectors = embed_chunks(tuple(chunks))
    q_vector = model.encode(question)
    scores = util.cos_sim(q_vector, chunk_vectors)[0].tolist()
    ranked = sorted(zip(scores, chunks), reverse=True)
    return ranked[:top_k]

if __name__ == "__main__":
    chunks = load_pdf_chunks("sample.pdf")
    print("Total chunks:", len(chunks))
    if not chunks:
        print("PDF se text nahi nikla. Text wali PDF use karo.")
    else:
        question = input("Sawal: ")
        for score, chunk in retrieve(question, chunks):
            print(round(score, 2), "-", chunk[:200])
            print()