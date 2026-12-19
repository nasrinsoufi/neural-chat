from rag.pipeline import RAGPipeline

rag = RAGPipeline()

result = rag.ask("What is Python?")

print("\nAnswer:")
print(result["answer"])

print("\nSources:")
for source in result["sources"]:
    print("-", source)