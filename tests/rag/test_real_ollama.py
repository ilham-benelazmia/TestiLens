
"""
Real Ollama integration test for TestiLens.

Tests the complete pipeline:
retrieval -> context -> generation -> memory.
"""

from src.rag.schemas import (
    DocumentChunk,
    RetrievalRequest,
    VectorSearchHit,
)

from src.rag.memory.memory_manager import MemoryManager
from src.rag.context.context_manager import ContextManager
from src.rag.pipeline.rag_pipeline import RAGPipeline
from src.rag.generation.response_generator import ResponseGenerator


class DummyRetriever:
    """Provides controlled evidence for a real Ollama test."""

    def __init__(self, hits):
        self.hits = hits

    def retrieve(self, request):
        return self.hits


def main():

    # 1. Create test evidence
    text = (
        "Le témoin affirme avoir aperçu un véhicule noir "
        "stationné devant le bâtiment vers 21 heures. "
        "Le véhicule a quitté les lieux quelques minutes "
        "après l'arrivée du témoin."
    )

    chunk = DocumentChunk(
        chunk_id="REAL_TEST_001",
        text=text,
        id_dossier="CASE_TEST_001",
        id_entretien="INTERVIEW_TEST_001",
        id_passage="PASSAGE_TEST_001",
        source_start=0,
        source_end=len(text),
    )

    hit = VectorSearchHit(
        chunk=chunk,
        similarity=0.98,
    )

    # 2. Configure retrieval and memory
    retriever = DummyRetriever([hit])

    memory = MemoryManager()

    context_manager = ContextManager(
        memory_manager=memory,
    )

    # 3. Configure the real Ollama client
    response_generator = ResponseGenerator()

    # 4. Build complete RAG pipeline
    pipeline = RAGPipeline(
        retriever=retriever,
        context_manager=context_manager,
        response_generator=response_generator,
    )

    request = RetrievalRequest(
        query="Que sait-on du véhicule aperçu par le témoin ?",
        top_k=5,
    )

    print("\n========== TEST REAL OLLAMA ==========\n")

    # 5. Execute real generation
    result = pipeline.run_and_generate(
        session_id="real_ollama_session",
        request=request,
    )

    print("QUESTION:")
    print(request.query)

    print("\nCONTEXT:")
    print(result.context)

    print("\nGENERATED ANSWER:")
    print(result.answer)

    print("\nSOURCES:")
    for source in result.sources:
        print(source)

    print("\nTOKEN COUNT:")
    print(result.token_count)

    print("\nABSTAINED:")
    print(result.generated_response.is_abstained)

    print("\nMEMORY SIZE:")
    print(memory.session_size("real_ollama_session"))

    print("\n========== TEST COMPLETED ==========")


if __name__ == "__main__":
    main()
