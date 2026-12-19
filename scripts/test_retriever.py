from rag.retriever import Retriever

retriever = Retriever()

query = "What is Python?"

results = retriever.retrieve(query, n_results=3)

for index, result in enumerate(results, start=1):
    print(f"\n--- Result {index} ---")
    print("Text:", result["text"])
    print("Source:", result["source"])
    print("Distance:", result["distance"])
    print("Page:", result["page"])
