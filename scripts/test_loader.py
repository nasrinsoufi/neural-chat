from rag.document_loader import load_document
from rag.text_splitter import split_text

text = load_document("data/documents/sample.txt")

chunks = split_text(text, chunk_size=100, chunk_overlap=20)

for index, chunk in enumerate(chunks):
    print(f"\n--- Chunk {index + 1} ---")
    print(chunk)