import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from structure_visualizer import DocumentStructureVisualizer
from vector_store import get_table_description

MAX_TABLE_CHARS = 12000
RULES_PATH = "deterministic_rules.txt"


def load_rules(path: str = RULES_PATH) -> list[dict]:
    raw = Path(path).read_text(encoding="utf-8").strip()

    # rules separated by blank lines; otherwise one rule per line
    chunks = (
        [c.strip() for c in raw.split("\n\n")] if "\n\n" in raw else raw.splitlines()
    )

    rules = []
    for chunk in chunks:
        text = " ".join(chunk.split())  # collapse line breaks inside a rule
        text = text.lstrip("-*•0123456789.) ").strip()  # drop bullets / numbering
        if text:
            rules.append({"id": f"R-{len(rules) + 1:02d}", "text": text})
    return rules


class Violation(BaseModel):
    rule_label: str = Field(
        description="Label of the chunk the rule came from, e.g. R1"
    )
    broken_rule: str = Field(
        description="The ONE broken rule, copied exactly as written in the rules. "
        "Never the whole list, never reworded."
    )
    evidence: str = Field(description="The exact table row(s) that break the rule")
    explanation: str


class TableCheck(BaseModel):
    applicable_rules: list[str] = Field(
        description="Labels of rules that apply to this table"
    )
    violations: list[Violation]


_llm = ChatOpenAI(
    model="gpt-6-luna", reasoning={"effort": "low"}
).with_structured_output(TableCheck)

PROMPT = """You validate a table extracted from a document against rules.

TABLE:
{table}

CANDIDATE RULES:
{rules}

1. Select only the rules that apply to this table. If none apply, return empty lists.
2. For each selected rule, check the rows. Report a violation only when the table clearly
   breaks the rule, and quote the exact row. If the data needed to check a rule is missing,
   do not report it.
3. For each violation, copy only the single broken rule line exactly as written.   
"""


def check_table(item, text: str | None = None) -> dict:
    table_text = (text or get_table_description(item))[:MAX_TABLE_CHARS]
    rules_block = load_rules()

    # print("prompt", PROMPT.format(table=table_text, rules=rules_block))

    result = _llm.invoke(PROMPT.format(table=table_text, rules=rules_block))

    violations = [
        {
            "rule": v.broken_rule,
            "evidence": v.evidence,
            "explanation": v.explanation,
        }
        for v in result.violations
    ]
    return {
        "table_number": item["table_number"],
        "pages": item["pages"],
        "heading": item.get("heading"),
        "violations": violations,
    }


def validate_document(doc, pdf_bytes) -> list[dict]:
    tables = DocumentStructureVisualizer(doc, pdf_bytes).get_tables_info(pdf_bytes)
    tables = [t for t in tables if not t["dataframe"].empty]
    with ThreadPoolExecutor(max_workers=4) as ex:
        return list(ex.map(lambda t: check_table(t), tables))


def _part_no(t: str) -> int:
    m = re.search(r"\(Part (\d+) of \d+\)", t)
    return int(m.group(1)) if m else 0


def validate_indexed(table_chunks) -> list[dict]:
    """Re-validate tables from stored chunks, joining the parts of split tables."""
    groups: dict = {}
    for c in table_chunks:
        m = c.get("metadata") or {}
        key = (m.get("title"), m.get("caption"), tuple(m.get("page_numbers") or []))
        groups.setdefault(key, []).append(c["text"])

    items = []
    for n, ((title, caption, pages), texts) in enumerate(groups.items(), 1):
        texts.sort(key=_part_no)
        body = "\n".join(re.sub(r"\(Part \d+ of \d+\)\n?", "", t) for t in texts)
        items.append(
            ({"table_number": n, "pages": list(pages), "heading": title}, body)
        )

    with ThreadPoolExecutor(max_workers=4) as ex:
        return list(ex.map(lambda it: check_table(it[0], text=it[1]), items))
