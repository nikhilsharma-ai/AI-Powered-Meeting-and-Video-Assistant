from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from core.llm import get_llm
from core.vector_store import build_vector_store, load_vector_store, get_retriever

_RAG_SYSTEM_PROMPT = """\
You are an expert AI Meeting Assistant. Answer the user's question using ONLY \
the meeting/document context below.

Rules:
1. Base every answer strictly on the provided context — do not invent facts.
2. If the context does not contain enough information, reply exactly:
   "I could not find this information in the meeting content."
3. Be concise, accurate, and professional.
4. When quoting decisions or action items, stay faithful to the source wording.
5. For Hindi/Hinglish content translated to English, preserve the original meaning.

Context:
{context}"""


def format_docs(docs) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def _build_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([
        ("system", _RAG_SYSTEM_PROMPT),
        ("human", "{question}"),
    ])


def _assemble_chain(retriever):
    return (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | _build_prompt()
        | get_llm(temperature=0.1)
        | StrOutputParser()
    )


def build_rag_chain(text: str, source_type: str = "meeting"):
    vector_store = build_vector_store(text, source_type=source_type)
    retriever = get_retriever(vector_store, k=5)
    return _assemble_chain(retriever)


def load_rag_chain():
    vector_store = load_vector_store()
    retriever = get_retriever(vector_store, k=5)
    return _assemble_chain(retriever)


def ask_question(rag_chain, question: str) -> str:
    return rag_chain.invoke(question)
