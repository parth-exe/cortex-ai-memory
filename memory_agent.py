from src.weighted_retriever import WeightedMemoryRetriever
from sentence_transformers import SentenceTransformer
from src.helper_func import chat_with_assistant, ingest_text_to_memory_graph

embedder = SentenceTransformer('all-MiniLM-L6-v2')

import time
if __name__ == "__main__":
    retriever = WeightedMemoryRetriever(embedder=embedder)

    test_queries = [
    """PASTE_YOUR_QUERY_HERE""",
    ]
    
    for q in test_queries:
        time1 = time.time()
        print(f"\nQuery: {q}")
        results = retriever.search_weighted_memories(q, top_k=3)
        memories = [r['content'] for r in results]
        response = chat_with_assistant(q, memories=memories)
        print(f"\n Assistant Response: {response}")
        time2 = time.time()
        ingest_text_to_memory_graph(q, source="assistant_chat")
        print(f"\n Total Time Taken: {time2 - time1}")
        if not results:
            print("No relevant memories found.")
        else:
            for i, r in enumerate(results, 1):
                print(f"\nResult {i}:")
                print(f"Label: {r['label']}")
                print(f"Content: {r['content']}")
                retriever.reinforce_memory(r['label'])

    retriever.close()