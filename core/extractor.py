from concurrent.futures import ThreadPoolExecutor

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from core.llm import get_llm

_ACTION_ITEMS_PROMPT = (
    "You are an expert meeting analyst. From the content, extract all action items. "
    "For each provide:\n"
    "- Task description\n"
    "- Owner (who is responsible)\n"
    "- Deadline (if mentioned, else 'Not specified')\n\n"
    "Format as a numbered list. If none found say 'No action items found.' "
    "Only include items explicitly stated or clearly implied in the text."
)

_DECISIONS_PROMPT = (
    "You are an expert meeting analyst. Extract all key decisions made. "
    "Format as a numbered list. If none found say 'No key decisions found.' "
    "Only include decisions explicitly stated in the text."
)

_QUESTIONS_PROMPT = (
    "Extract all unresolved questions or topics needing follow-up. "
    "Format as a numbered list. If none found say 'No open questions found.' "
    "Only include questions or open items present in the text."
)


def _build_chain(system_prompt: str):
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{text}"),
    ])
    return prompt | get_llm(temperature=0.1) | StrOutputParser()


def _extract(transcript: str, system_prompt: str) -> str:
    return _build_chain(system_prompt).invoke({"text": transcript})


def extract_all(transcript: str) -> dict[str, str]:
    """Run all three extractions in parallel for faster execution."""
    tasks = {
        "action_items": _ACTION_ITEMS_PROMPT,
        "key_decisions": _DECISIONS_PROMPT,
        "open_questions": _QUESTIONS_PROMPT,
    }

    results = {}
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            key: executor.submit(_extract, transcript, prompt)
            for key, prompt in tasks.items()
        }
        for key, future in futures.items():
            results[key] = future.result()

    return results


def extract_action_items(transcript: str) -> str:
    return _extract(transcript, _ACTION_ITEMS_PROMPT)


def extract_key_decisions(transcript: str) -> str:
    return _extract(transcript, _DECISIONS_PROMPT)


def extract_questions(transcript: str) -> str:
    return _extract(transcript, _QUESTIONS_PROMPT)
