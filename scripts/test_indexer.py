from rag.indexer import DocumentIndexer

indexer = DocumentIndexer()

count = indexer.index_document(
    "data/documents/sample.txt"
)

print(f"Successfully indexed {count} chunks.")