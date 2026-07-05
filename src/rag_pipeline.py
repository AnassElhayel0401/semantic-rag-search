"""
Pipeline RAG (Retrieval-Augmented Generation).

Étapes :
  1. Retrieval  : recherche sémantique FAISS pour récupérer les k documents pertinents
  2. Augmentation : construction d'un prompt contextualisé (context injection)
  3. Generation : réponse générée à partir du contexte (template ou LLM optionnel)

Ce module fonctionne sans clé API : la génération par défaut utilise
un template structuré. Un LLM HuggingFace peut être branché en option.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

from src.embedder import SemanticSearchEngine


# ------------------------------------------------------------------
# Formateur de contexte
# ------------------------------------------------------------------

def _format_doc(doc: dict, rank: int) -> str:
    return (
        f"[Source {rank}] {doc.get('name', 'N/A')}\n"
        f"  Category  : {doc.get('category', 'N/A')}\n"
        f"  Supplier  : {doc.get('supplier', 'N/A')}\n"
        f"  Price     : {doc.get('price_range', 'N/A')}\n"
        f"  Lead time : {doc.get('lead_time_days', 'N/A')} days\n"
        f"  Score     : {doc.get('cosine_score', 0):.3f}\n"
        f"  Details   : {doc.get('description', '')}"
    )


# ------------------------------------------------------------------
# Template RAG (sans LLM externe)
# ------------------------------------------------------------------

RAG_TEMPLATE = """\
You are a technical procurement assistant. Answer the query based ONLY on the sources below.
If the answer is not in the sources, say "Information not found in catalog."

QUERY: {question}

RETRIEVED SOURCES:
{context}

ANSWER:
Based on the retrieved catalog entries, here is what I found:
{answer_body}
"""


def _template_generate(question: str, docs: list[dict]) -> str:
    """Génération par template (sans LLM, déterministe et reproductible)."""
    context = "\n\n".join(_format_doc(d, i + 1) for i, d in enumerate(docs))
    if not docs:
        return "No relevant documents found for this query."

    answer_lines = []
    for i, doc in enumerate(docs, 1):
        answer_lines.append(
            f"  {i}. {doc.get('name')} ({doc.get('category')}) — "
            f"Supplier: {doc.get('supplier')} | "
            f"Price: {doc.get('price_range')} | "
            f"Lead time: {doc.get('lead_time_days')}d | "
            f"Relevance: {doc.get('cosine_score', 0):.1%}"
        )

    answer_body = "\n".join(answer_lines)
    return RAG_TEMPLATE.format(
        question=question,
        context=context,
        answer_body=answer_body,
    )


# ------------------------------------------------------------------
# Classe principale RAG
# ------------------------------------------------------------------

class RAGPipeline:
    """
    Pipeline RAG complet : retrieval → augmentation → generation.

    Paramètres
    ----------
    engine : SemanticSearchEngine
        Moteur de recherche sémantique déjà initialisé.
    k : int
        Nombre de documents à récupérer.
    llm : optional
        LLM LangChain (ex. HuggingFacePipeline). Si None, utilise le template.
    """

    def __init__(
        self,
        engine: SemanticSearchEngine,
        k: int = 5,
        llm=None,
    ) -> None:
        self.engine = engine
        self.k = k
        self.llm = llm

        if llm is not None:
            self._setup_langchain_chain(llm)
        else:
            self._chain = None

    # ------------------------------------------------------------------
    # Chaîne LangChain optionnelle
    # ------------------------------------------------------------------

    def _setup_langchain_chain(self, llm) -> None:
        """Configure une chaîne LangChain RAG si un LLM est fourni."""
        prompt = PromptTemplate.from_template(
            "Answer the question based on the context below.\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer:"
        )
        self._chain = (
            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
            | prompt
            | llm
        )

    # ------------------------------------------------------------------
    # API principale
    # ------------------------------------------------------------------

    def query(self, question: str, verbose: bool = True) -> dict:
        """
        Exécute le pipeline RAG complet.

        Paramètres
        ----------
        question : str
            Question ou requête utilisateur.
        verbose : bool
            Si True, affiche le résultat dans le terminal.

        Retourne
        --------
        dict : {question, retrieved_docs, context, answer}
        """
        # 1. Retrieval
        docs = self.engine.search(question, k=self.k)

        # 2. Augmentation + Génération
        answer = _template_generate(question, docs)

        result = {
            "question": question,
            "retrieved_docs": docs,
            "context": "\n\n".join(_format_doc(d, i + 1) for i, d in enumerate(docs)),
            "answer": answer,
        }

        if verbose:
            self._print_result(result)

        return result

    @staticmethod
    def _print_result(result: dict) -> None:
        sep = "-" * 70
        print(f"\n{sep}")
        print(f"QUERY  : {result['question']}")
        print(sep)
        print(f"TOP-{len(result['retrieved_docs'])} RETRIEVED DOCUMENTS:")
        for i, doc in enumerate(result["retrieved_docs"], 1):
            print(
                f"  [{i}] {doc.get('name')} | {doc.get('category')} | "
                f"Score: {doc.get('cosine_score', 0):.3f} | "
                f"Supplier: {doc.get('supplier')}"
            )
        print(sep)
        print("GENERATED ANSWER:")
        print(result["answer"])
        print(sep)
