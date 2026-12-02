"""
Document structure visualization for Docling processed documents.
"""

from typing import Any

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

    def __init__(self, docling_document: DoclingDocument):
        """
        Initialize with a Docling document.

        Args:
            docling_document: The DoclingDocument object from conversion
        """
        self.doc = docling_document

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

    def get_tables_info(self) -> list[dict[str, Any]]:
        """
        Extract table information and convert to DataFrames.

        Returns:
            List of dictionaries with table metadata and DataFrame
        """
        tables_info = []

        if not hasattr(self.doc, "tables") or not self.doc.tables:
            return tables_info

        headings_map = self._get_headings_map()  # once, before the loop

        for i, table in enumerate(self.doc.tables, 1):
            try:
                headings = headings_map.get(table.self_ref, [])
                # Export table to DataFrame
                df = table.export_to_dataframe(doc=self.doc)

                if first_row_is_shaded(table, self.doc):
                    df = promote_header(df)

                if df.columns.duplicated().any():
                    print(f"Skipping table {i}: Duplicate column names")
                    continue

                # Get provenance
                prov = getattr(table, "prov", [])
                page_no = prov[0].page_no if prov else None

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
                        "page": page_no,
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
            "tables": self.get_tables_info(),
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
