from concurrent.futures import ThreadPoolExecutor

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.llm import get_llm


def split_transcript(transcript: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200,
    )
    return splitter.split_text(transcript)


def summarize(transcript: str) -> str:
    llm = get_llm(temperature=0.2)

    map_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Summarize this portion of a meeting or document concisely. "
            "Capture key topics, decisions, and outcomes. Use bullet points.",
        ),
        ("human", "{text}"),
    ])
    map_chain = map_prompt | llm | StrOutputParser()

    chunks = split_transcript(transcript)
    if len(chunks) == 1:
        return map_chain.invoke({"text": chunks[0]})

    with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as executor:
        chunk_summaries = list(executor.map(
            lambda c: map_chain.invoke({"text": c}),
            chunks,
        ))

    combine_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert meeting summarizer. Combine these partial summaries "
            "into one clear, accurate meeting summary with bullet points. "
            "Remove duplicates and keep only facts present in the input.",
        ),
        ("human", "{text}"),
    ])
    combine_chain = combine_prompt | llm | StrOutputParser()
    return combine_chain.invoke({"text": "\n\n".join(chunk_summaries)})


def generate_title(transcript: str) -> str:
    llm = get_llm(temperature=0.2)
    title_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Based on the meeting or document content, generate a short professional title "
            "(max 8 words). Return only the title, nothing else.",
        ),
        ("human", "{text}"),
    ])
    title_chain = title_prompt | llm | StrOutputParser()
    return title_chain.invoke({"text": transcript[:2500]})
