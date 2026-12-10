import re
from pathlib import Path
from urllib.parse import quote

STATIC_DIR = Path("static")

PAGE_RE = re.compile(r"(?i)\b(pages?|pp?\.)\s*(\d+(?:\s*(?:,|-|–|and|&)\s*\d+)*)")


def save_pdf(uploaded_file) -> str | None:
    name = Path(uploaded_file.name).name
    if name.lower().endswith(".pdf"):
        STATIC_DIR.mkdir(exist_ok=True)
        (STATIC_DIR / name).write_bytes(uploaded_file.getvalue())
        return name
    return None


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", Path(s).stem.lower())


def find_pdf(name: str | None) -> str | None:
    if not name:
        return None
    if (STATIC_DIR / name).is_file():  # exact file name
        return name
    target = _norm(name)
    for p in STATIC_DIR.glob("*.pdf"):
        n = _norm(p.name)
        if n and (n == target or n in target or target in n):
            return p.name
    return None


PAGE_RE = re.compile(
    r"(?i)\b(pages?|pp?\.)(\W{0,4}?)(\d+(?:\s*(?:,|-|–|and|&)\s*\d+)*)"
)


def linkify_pages(text: str, table_name: str | None) -> str:
    """Link every page number, e.g. 'pages: 1, 2' or 'pages: 1,2'."""
    pdf = find_pdf(table_name) if table_name else None
    if not pdf:
        return text

    def num_link(n):
        return (
            f'<a href="/app/static/{quote(pdf)}#page={n.group()}" '
            f'target="_blank">{n.group()}</a>'
        )

    def link(m):
        return f"{m.group(1)}{m.group(2)}{re.sub(r'\d+', num_link, m.group(3))}"

    return PAGE_RE.sub(link, text)
