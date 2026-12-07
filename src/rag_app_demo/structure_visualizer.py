"""
Document structure visualization for Docling processed documents.
"""

import io
from typing import Any

import pandas as pd
import pdfplumber
from docling_core.types.doc import (
    DoclingDocument,
    PictureItem,
    SectionHeaderItem,
    TableItem,
    TitleItem,
)
from PIL import ImageStat


class DocumentStructureVisualizer:
    """Extracts and organizes document structure from Docling documents."""

    def __init__(self, docling_document: DoclingDocument, pdf_bytes=None):
        """
        Initialize with a Docling document.

        Args:
            docling_document: The DoclingDocument object from conversion
        """
        self.doc = docling_document
        if pdf_bytes:
            self.pdf_bytes = pdf_bytes

    def get_document_hierarchy(self) -> list[dict[str, Any]]:
        """
        Extract document hierarchy (headings and structure).

        Returns:
            List of dictionaries containing hierarchical structure info
        """
        hierarchy = []

        if not hasattr(self.doc, "texts") or not self.doc.texts:
            return hierarchy

        for item in self.doc.texts:
            # Get label to identify item type
            label = getattr(item, "label", None)

            # Focus on headers and titles
            if label and "header" in label.lower():
                text = getattr(item, "text", "")
                prov = getattr(item, "prov", [])
                page_no = prov[0].page_no if prov else None

                hierarchy.append(
                    {
                        "type": label,
                        "text": text,
                        "page": page_no,
                        "level": self._infer_heading_level(label),
                    }
                )

        return hierarchy

    def _infer_heading_level(self, label: str) -> int:
        """Infer heading level from label."""
        if "title" in label.lower():
            return 1
        elif "section" in label.lower():
            return 2
        elif "subsection" in label.lower():
            return 3
        else:
            return 4

    def get_tables_info(self, pdf_bytes) -> list[dict[str, Any]]:
        """
        Extract table information and convert to DataFrames.

        Returns:
            List of dictionaries with table metadata and DataFrame
        """
        tables_info = []

        if not hasattr(self.doc, "tables") or not self.doc.tables:
            return tables_info

        headings_map = self._get_headings_map()  # once, before the loop
        prev_df, prev_page, carry = None, None, {}

        for i, table in enumerate(self.doc.tables, 1):
            try:
                headings = headings_map.get(table.self_ref, [])

                df = None
                if pdf_bytes:
                    try:
                        df = plumber_df(
                            pdf_bytes, table
                        )  # header already set from row 0
                    except Exception as e:  # noqa: BLE001
                        print(f"pdfplumber failed for table {i}: {e}")

                if df is None:
                    # Export table to DataFrame
                    df = table.export_to_dataframe(doc=self.doc)
                    df = fill_merged_groups(table, df)
                    if first_row_is_shaded(table, self.doc):
                        df = promote_header(df)

                    if df.columns.duplicated().any():
                        print(f"Skipping table {i}: Duplicate column names")
                        continue

                # Get provenance
                prov = getattr(table, "prov", [])
                page_no = prov[0].page_no if prov else None
                all_pages = sorted({p.page_no for p in prov}) if prov else []

                # inside the loop, after df is final and page_no is known
                is_cont = (
                    prev_df is not None
                    and page_no == (prev_page or 0) + 1
                    and df.shape[1] == prev_df.shape[1]
                    and not df.empty
                )
                if is_cont:
                    df = stitch(prev_df, df, carry)

                carry_cols = None
                if is_cont:
                    shaded = shaded_header_cols(table, self.doc)
                    carry_cols = (
                        set(range(df.shape[1])) - shaded
                    )  # unshaded header -> carry
                    df = carry_leading(df, carry, carry_cols)
                df = fill_group_cols(df, carry if is_cont else None, carry_cols)

                # Get caption if available
                caption_text = getattr(table, "caption_text", None)
                caption = (
                    caption_text
                    if caption_text and not callable(caption_text)
                    else None
                )

                tables_info.append(
                    {
                        "table_number": i,
                        "pages": all_pages,
                        "caption": caption,
                        "dataframe": df,
                        "shape": df.shape,
                        "is_empty": df.empty,
                        "heading": headings[-1]
                        if headings
                        else None,  # immediate heading
                        "heading_path": headings,
                    }
                )

                prev_df, prev_page = df, page_no
                carry = {
                    j: next(
                        (
                            str(v).strip()
                            for v in reversed(df.iloc[:, j].tolist())
                            if not _blank(v)
                        ),
                        carry.get(j),
                    )
                    for j in range(df.shape[1])
                }

            except Exception as e:  # noqa: BLE001
                # Handle tables that can't be converted
                print(f"Warning: Could not process table {i}: {e}")
                continue

        return tables_info

    def get_pictures_info(self) -> list[dict[str, Any]]:
        """
        Extract picture/image metadata and image data.

        Returns:
            List of dictionaries with picture information and PIL images
        """
        pictures_info = []

        if not hasattr(self.doc, "pictures") or not self.doc.pictures:
            return pictures_info

        headings_map = self._get_headings_map()  # once, before the loop

        for i, pic in enumerate(self.doc.pictures, 1):
            prov = getattr(pic, "prov", [])

            headings = headings_map.get(pic.self_ref, [])

            if prov:
                page_no = prov[0].page_no
                bbox = prov[0].bbox

                # Get caption if available
                caption_text = getattr(pic, "caption_text", None)
                caption = (
                    caption_text
                    if caption_text and not callable(caption_text)
                    else None
                )

                # Get PIL image if available
                pil_image = None
                try:
                    if hasattr(pic, "image") and pic.image is not None:  # noqa: SIM102
                        if hasattr(pic.image, "pil_image"):
                            pil_image = pic.image.pil_image
                except Exception as e:  # noqa: BLE001
                    print(f"Warning: Could not extract image {i}: {e}")

                pictures_info.append(
                    {
                        "picture_number": i,
                        "page": page_no,
                        "caption": caption,
                        "pil_image": pil_image,  # Add PIL image
                        "heading": headings[-1]
                        if headings
                        else None,  # immediate heading
                        "heading_path": headings,
                        "bounding_box": {
                            "left": bbox.l,
                            "top": bbox.t,
                            "right": bbox.r,
                            "bottom": bbox.b,
                        }
                        if bbox
                        else None,
                    }
                )

        # print("pictures info", pictures_info)
        return pictures_info

    def get_document_summary(self) -> dict[str, Any]:
        """
        Get overall document summary statistics.

        Returns:
            Dictionary with document statistics
        """
        pages = getattr(self.doc, "pages", {})
        texts = getattr(self.doc, "texts", [])
        tables = getattr(self.doc, "tables", [])
        pictures = getattr(self.doc, "pictures", [])

        # Count different text types
        text_types = {}
        for item in texts:
            label = getattr(item, "label", "unknown")
            text_types[label] = text_types.get(label, 0) + 1

        return {
            "name": self.doc.name,
            "num_pages": len(pages) if pages else 0,
            "num_texts": len(texts),
            "num_tables": len(tables),
            "num_pictures": len(pictures),
            "text_types": text_types,
        }

    def export_full_structure(self) -> dict[str, Any]:
        """
        Export complete document structure.

        Returns:
            Dictionary containing all structure information
        """
        return {
            "summary": self.get_document_summary(),
            "hierarchy": self.get_document_hierarchy(),
            "tables": self.get_tables_info(self.pdf_bytes),
            "pictures": self.get_pictures_info(),
        }

    def _get_headings_map(self) -> dict[str, list[str]]:
        """Map each table/picture self_ref to its heading path (outermost -> immediate)."""
        headings_map = {}
        stack: dict[int, str] = {}  # level -> heading text

        for item, _ in self.doc.iterate_items(traverse_pictures=True):
            if isinstance(item, (TitleItem, SectionHeaderItem)):
                level = item.level if isinstance(item, SectionHeaderItem) else 0
                # drop headings at the same or a deeper level
                stack = {lvl: text for lvl, text in stack.items() if lvl < level}
                stack[level] = item.text
            elif isinstance(item, (TableItem, PictureItem)):
                headings_map[item.self_ref] = [stack[lvl] for lvl in sorted(stack)]

        return headings_map


def first_row_is_shaded(table, doc, min_diff: float = 4) -> bool:
    """True if the first row's background is darker than the second row's."""
    if not table.prov:
        return False
    page = doc.pages[table.prov[0].page_no]
    if page.image is None:
        return False
    image = page.image.pil_image.convert("L")
    scale = image.width / page.size.width

    def brightness(row):
        values = []
        for cell in table.data.table_cells:
            if cell.start_row_offset_idx == row and cell.bbox and cell.text.strip():
                b = cell.bbox.to_top_left_origin(page.size.height)
                crop = image.crop(tuple(round(v * scale) for v in (b.l, b.t, b.r, b.b)))
                values.append(ImageStat.Stat(crop).median[0])
        return sum(values) / len(values) if values else None

    header, body = brightness(0), brightness(1)
    return header is not None and body is not None and body - header >= min_diff


def promote_header(df):
    """Use the first row as the header of a headerless table."""
    headerless = [str(c) for c in df.columns] == [str(i) for i in range(df.shape[1])]
    if not headerless or len(df) < 2:
        return df
    header = [str(v).strip() for v in df.iloc[0]]
    if not all(header):
        return df
    df = df.iloc[1:].reset_index(drop=True)
    df.columns = header
    return df


def fill_merged_groups(table, df):
    # only touch columns Docling reports as merged somewhere
    merged_cols = {
        c.start_col_offset_idx
        for c in table.data.table_cells
        if not c.column_header and c.end_row_offset_idx - c.start_row_offset_idx >= 2
    }
    for col in merged_cols:
        if col >= len(df.columns):
            continue
        s = df.iloc[:, col].replace(r"^\s*$", pd.NA, regex=True)
        df.iloc[:, col] = s.ffill().bfill()  # bfill only reaches leading blanks
    return df


def carry_leading(df, carry, carry_cols):
    """Fill the leading blank run of each carried column with the previous page's last value."""
    for j in carry_cols:
        val = carry.get(j)
        if not val or j >= df.shape[1]:
            continue
        for r in range(len(df)):
            if not _blank(df.iat[r, j]):
                break  # first real value: a new group starts here
            df.iat[r, j] = val
    return df


def plumber_df(pdf_bytes: bytes, table, pad: float = 0) -> pd.DataFrame | None:
    """
    Read a Docling-located table with pdfplumber.

    Returns a DataFrame, or None if the result looks unreliable so the
    caller can fall back to Docling.
    """
    if not pdf_bytes or not table.prov:
        return None

    prov = table.prov[0]

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        page = pdf.pages[prov.page_no - 1]  # Docling pages are 1-based

        b = prov.bbox.to_top_left_origin(page.height)
        x0, x1 = sorted((b.l, b.r))
        top, bottom = sorted((b.t, b.b))

        crop = page.crop(
            (
                max(x0 - pad, 0),
                max(top - pad, 0),
                min(x1 + pad, page.width),
                min(bottom + pad, page.height),
            ),
            strict=False,
        )

        rows = crop.extract_table(
            {"vertical_strategy": "lines", "horizontal_strategy": "lines"}
        )

    if not rows or len(rows) < 2:
        return None

    def is_blank(v):
        return v is None or not str(v).strip()

    # 1. Drop columns that are empty in every row (stray border lines)
    keep = [j for j in range(len(rows[0])) if any(not is_blank(r[j]) for r in rows)]
    if not keep:
        return None
    rows = [[r[j] for j in keep] for r in rows]
    ncols = len(keep)

    # 2. Reject tables pdfplumber is likely to get wrong
    if ncols <= 2:
        return None  # key-value tables: Docling handles these better
    if any(len(str(c or "")) > 400 for r in rows for c in r):
        return None  # one giant cell = broken grid detection

    # 3. Row 0 must be a believable header, otherwise use Docling
    def looks_like_header(r):
        good = sum(1 for c in r if not is_blank(c) and len(str(c)) < 40)
        return good >= 0.6 * ncols

    if not looks_like_header(rows[0]):
        return None

    header = [
        str(c or "").replace("\n", " ").strip() or f"col_{j}"
        for j, c in enumerate(rows[0])
    ]
    body = rows[1:]

    # 4. Sanity checks on the header
    if len(set(header)) != len(header):
        return None
    if sum(h.startswith("col_") for h in header) > ncols // 3:
        return None
    if any(len(h) > 40 for h in header):
        return None

    df = pd.DataFrame(body, columns=header)

    # 5. None = merged area -> fill down. "" = real empty cell -> left alone.
    first = df.columns[0]
    df[first] = df[first].ffill()

    df = df.fillna("")
    df = df.apply(lambda col: col.map(lambda v: str(v).replace("\n", " ").strip()))
    return df


def _blank(v):
    return v is None or str(v).strip() in ("", "nan", "None")


def fill_group_cols(df, carry=None, carry_cols=None):
    carry = carry or {}
    for j in range(df.shape[1]):
        s = df.iloc[:, j].map(lambda v: pd.NA if _blank(v) else str(v).strip())
        n = s.notna().sum()
        if n == 0 or n > 0.5 * len(s) or s.dropna().nunique() != n:
            continue
        allowed = carry_cols is None or j in carry_cols
        if allowed and pd.isna(s.iloc[0]) and carry.get(j):
            s.iloc[0] = carry[j]
        df.isetitem(j, s.ffill().fillna(""))
    return df


def stitch(prev_df, df, carry):
    """df continues prev_df from the previous page."""
    df.columns = prev_df.columns

    # drop repeated header row
    if [str(v).strip() for v in df.iloc[0]] == [
        str(c).strip() for c in prev_df.columns
    ]:
        df = df.iloc[1:].reset_index(drop=True)
    if df.empty:
        return df

    # orphan row: first column blank and at most 2 cells filled -> tail of previous row
    row = df.iloc[0]
    filled = [c for c in df.columns if not _blank(row[c])]
    if filled and len(filled) <= 2 and _blank(row[df.columns[0]]):
        last = prev_df.index[-1]
        for c in filled:
            prev_df.at[last, c] = f"{prev_df.at[last, c]} {row[c]}".strip()
        df = df.iloc[1:].reset_index(drop=True)
    return df


def shaded_header_cols(table, doc, min_diff: float = 4) -> set[int]:
    """Columns whose header cell (row 0) is darker than the cell below it."""
    if not table.prov:
        return set()
    page = doc.pages[table.prov[0].page_no]
    if page.image is None:
        return set()
    image = page.image.pil_image.convert("L")
    scale = image.width / page.size.width

    def bright(cell):
        b = cell.bbox.to_top_left_origin(page.size.height)
        crop = image.crop(tuple(round(v * scale) for v in (b.l, b.t, b.r, b.b)))
        return ImageStat.Stat(crop).median[0]

    cells = table.data.table_cells
    body = {
        c.start_col_offset_idx: bright(c)
        for c in cells
        if c.start_row_offset_idx == 1 and c.bbox
    }
    return {
        c.start_col_offset_idx
        for c in cells
        if c.start_row_offset_idx == 0
        and c.bbox
        and c.start_col_offset_idx in body
        and body[c.start_col_offset_idx] - bright(c) >= min_diff
    }
