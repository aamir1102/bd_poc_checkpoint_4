"""
rag_core.py
Everything except the UI: config, OCR helper, one chunking function per
file type, a router, Qdrant vector store helpers, and an answer function.
No classes - just functions.
"""
import os
import io
import base64
import logging
import warnings
from collections import Counter

import pandas as pd
import pdfplumber
import fitz  # PyMuPDF
import docx
from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.shapes import PP_PLACEHOLDER
from dotenv import load_dotenv

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("RAGCore")

warnings.filterwarnings("ignore", message=".*quantize_per_tensor.*")
warnings.filterwarnings("ignore", message=".*pin_memory.*")

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_community.document_loaders import TextLoader, CSVLoader
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from groq import Groq
from langchain_core.prompts import ChatPromptTemplate
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from sentence_transformers import CrossEncoder

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "BD_VECTOR_DB")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GOOGLE_EMBED_MODEL = os.getenv("GOOGLE_EMBED_MODEL", "models/gemini-embedding-001")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_CHAT_MODEL = os.getenv("GROQ_CHAT_MODEL", "llama-3.3-70b-versatile")

# NOTE: The vision model below is used ONLY at query time, when a user attaches
# an image directly in the Chat Studio (see agent_graph.py's ocr_node). Document
# ingestion/chunking (this file) deliberately uses OCR only - no vision captioning -
# to keep indexing fast/cheap and avoid vision-model hallucination in stored chunks.
GROQ_VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.6-27b")
MAX_VISION_DIM = 1600

RERANKER_MODEL_NAME = os.getenv("RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2")

QDRANT_TIMEOUT = int(os.getenv("QDRANT_TIMEOUT", "60"))
UPLOAD_BATCH_SIZE = int(os.getenv("QDRANT_UPLOAD_BATCH_SIZE", "32"))

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
VECTOR_SIZE = 3072

splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

CODE_LANGUAGES = {
    ".py": Language.PYTHON, ".js": Language.JS, ".ts": Language.TS,
    ".java": Language.JAVA, ".cpp": Language.CPP, ".c": Language.C,
    ".go": Language.GO, ".rb": Language.RUBY, ".php": Language.PHP,
    ".html": Language.HTML,
}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}

_reader = None
_reranker_instance = None


def _get_reranker():
    """Lazy-load the CrossEncoder reranker model to optimize initialization time."""
    global _reranker_instance
    if _reranker_instance is None:
        logger.info(f"Loading Cross-Encoder model: {RERANKER_MODEL_NAME}...")
        _reranker_instance = CrossEncoder(RERANKER_MODEL_NAME)
        logger.info("Cross-Encoder reranker model loaded successfully.")
    return _reranker_instance


def ocr_image(image_path):
    global _reader
    if _reader is None:
        logger.info("Initializing EasyOCR reader...")
        import easyocr
        _reader = easyocr.Reader(["en"], gpu=False)
    logger.info(f"Running OCR on image: {image_path}")
    results = _reader.readtext(image_path)
    return " ".join(text for _, text, _ in results).strip()


VISION_PROMPT = """You are captioning an image that will be embedded into a document search index. Someone will later ask natural-language questions and need YOUR caption alone - without seeing the image - to answer them correctly.

Write 3-6 sentences covering whatever applies, in this order:
1. What kind of visual this is (bar/line/pie chart, table rendered as an image, flowchart/diagram, screenshot, photo, logo, scanned page, etc).
2. Its title/subject, and for charts or graphs: every series name, and what each axis measures (with units).
3. The actual data - specific numbers, which value is highest/lowest, the direction and size of any trend, how series compare to each other. Not "revenue grew over time" but the real figures and the real trend.
4. Any other visible text, labels, or captions not already covered.
5. One final line: "This image answers questions about: ..." naming the concrete things someone could ask about it.

Be concrete and literal - transcribe exact numbers and labels you can read rather than rounding or paraphrasing them away. Skip a point if it doesn't apply. No design commentary, no opinions, no hedging about what you "can't be sure" of."""

_groq_vision_client = None


def _groq_client():
    global _groq_vision_client
    if _groq_vision_client is None:
        _groq_vision_client = Groq(api_key=GROQ_API_KEY)
    return _groq_vision_client


def _image_to_data_url(image_path):
    try:
        with Image.open(image_path) as im:
            im = im.convert("RGB")
            im.thumbnail((MAX_VISION_DIM, MAX_VISION_DIM))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception:
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def describe_image(image_path, ocr_text=""):
    """Vision-model captioning. Called ONLY at chat query time (agent_graph.py's
    ocr_node) for images a user attaches live - never during document ingestion."""
    if not GROQ_API_KEY:
        logger.warning("GROQ_API_KEY is missing. Skipping Vision LLM captioning.")
        return ""

    logger.info(f"Generating Vision caption for image: {image_path}")
    prompt = VISION_PROMPT
    if ocr_text:
        prompt += (
            "\n\nFor reference, OCR already pulled this raw text out of the image - use it to "
            f"get exact numbers/labels right, don't just repeat it verbatim:\n{ocr_text}"
        )
    try:
        resp = _groq_client().chat.completions.create(
            model=GROQ_VISION_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": _image_to_data_url(image_path)}},
                ],
            }],
            max_tokens=400,
            temperature=0.2,
        )
        description = resp.choices[0].message.content.strip()
        logger.info(f"Vision caption generated successfully ({len(description)} chars).")
        return description
    except Exception as e:
        logger.error(f"Failed to generate vision description: {e}")
        return ""


def _table_to_md(rows):
    return "\n".join(" | ".join((c or "").replace("\n", " ").strip() for c in r) for r in rows)


def _save_and_ocr(blob, fp):
    """Persist an embedded image to disk and extract its text via OCR only.
    Ingestion/chunking never calls the vision model - see describe_image()'s
    docstring for where captioning happens instead (live chat image queries)."""
    with open(fp, "wb") as f:
        f.write(blob)
    try:
        ocr_text = ocr_image(fp)
    except Exception as e:
        logger.error(f"OCR failed for {fp}: {e}")
        ocr_text = ""

    # Log the actual extracted text (not just that OCR ran) so a silent OCR
    # miss - blank/garbled result on a real image - is visible in the logs
    # instead of only showing up later as "context wasn't grounded enough".
    preview = ocr_text[:200].replace("\n", " ") if ocr_text else "(none)"
    logger.info(f"OCR result for {fp}: {preview}")

    parts = [f"[image {fp}]"]
    if ocr_text:
        parts.append(f"OCR text: {ocr_text}")
    else:
        parts.append("(No text detected via OCR.)")
    return "\n".join(parts)


PAGE_EDGE_PT = 100
MAX_TABLE_PAGE_COVERAGE = 0.8


def _is_real_table(t, rows, page_area):
    if not rows or not rows[0] or len(rows[0]) < 2:
        return False
    area = (t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1])
    return area / page_area < MAX_TABLE_PAGE_COVERAGE


def _rows_equal(a, b):
    norm = lambda row: [str(c or "").strip().lower() for c in row]
    return norm(a) == norm(b)


# --- Layout-awareness for PDFs: detect headings from font size so text chunks
# can carry "which section am I in" context, the same way tables already do. ---
LINE_Y_TOLERANCE = 3       # points - words within this vertical gap are one line
HEADER_SIZE_RATIO = 1.15   # a line must be this much bigger than body text to count as a header
HEADER_MAX_WORDS = 12      # headers are short; long lines in a big font are just big body text


def _group_words_into_lines(words):
    """Group words (with a 'size' attr) into text lines by vertical position."""
    lines = []
    for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if lines and abs(w["top"] - lines[-1]["top"]) <= LINE_Y_TOLERANCE:
            lines[-1]["words"].append(w)
        else:
            lines.append({"top": w["top"], "words": [w]})
    for line in lines:
        line["text"] = " ".join(w["text"] for w in line["words"]).strip()
        sizes = [w.get("size", 0) for w in line["words"]]
        line["size"] = max(sizes) if sizes else 0
    return lines


def _detect_headers(page):
    """Return header line texts on this page, top-to-bottom, using font size
    relative to the page's most common (body-text) size as the signal."""
    try:
        words = page.extract_words(extra_attrs=["size"])
    except Exception:
        return []
    lines = _group_words_into_lines(words)
    lines = [l for l in lines if l["text"]]
    if not lines:
        return []

    sizes = [round(l["size"], 1) for l in lines]
    body_size = Counter(sizes).most_common(1)[0][0]
    if body_size <= 0:
        return []

    return [
        l["text"] for l in lines
        if l["size"] >= body_size * HEADER_SIZE_RATIO and len(l["words"]) <= HEADER_MAX_WORDS
    ]


def chunk_pdf(path, img_dir=None):
    logger.info(f"Chunking PDF: {path}")
    img_dir = img_dir or os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(img_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    chunks = []
    prev_table = None
    current_section = ""  # nearest heading seen so far, carried across pages

    with pdfplumber.open(path) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            page_area = page.width * page.height

            headers = _detect_headers(page)
            if headers:
                current_section = headers[-1]  # nearest/most specific heading on this page

            found = [(t, t.extract()) for t in page.find_tables()]
            real = [(t, rows) for t, rows in found if _is_real_table(t, rows, page_area)]
            bboxes = [t.bbox for t, _ in real]

            for t, rows in real:
                ncols = len(rows[0])
                top_gap = t.bbox[1]
                bottom_gap = page.height - t.bbox[3]

                continues_prev = (
                    prev_table is not None
                    and prev_table["page"] == pno - 1
                    and prev_table["ncols"] == ncols
                    and top_gap <= PAGE_EDGE_PT
                    and prev_table["bottom_gap"] <= PAGE_EDGE_PT
                )

                if continues_prev:
                    body_rows = rows[1:] if _rows_equal(rows[0], prev_table["header"]) else rows
                    idx = prev_table["chunk_idx"]
                    chunks[idx].page_content += "\n" + _table_to_md(body_rows)
                    start_page = str(chunks[idx].metadata["page"]).split("-")[0]
                    chunks[idx].metadata["page"] = f"{start_page}-{pno}"
                    prev_table = {"chunk_idx": idx, "header": prev_table["header"], "ncols": ncols,
                                  "page": pno, "bottom_gap": bottom_gap}
                else:
                    chunks.append(Document(page_content=_table_to_md(rows),
                                            metadata={"source": path, "page": pno, "type": "table",
                                                      "section": current_section}))
                    prev_table = {"chunk_idx": len(chunks) - 1, "header": rows[0], "ncols": ncols,
                                  "page": pno, "bottom_gap": bottom_gap}

            def keep(o, b=bboxes):
                xm, ym = (o["x0"] + o["x1"]) / 2, (o["top"] + o["bottom"]) / 2
                return not any(x0 <= xm < x1 and top <= ym < bot for x0, top, x1, bot in b)

            text = (page.filter(keep).extract_text() or "").strip()
            for piece in splitter.split_text(text):
                if piece.strip():
                    content = f"Section: {current_section}\n{piece}" if current_section else piece
                    chunks.append(Document(page_content=content,
                                            metadata={"source": path, "page": pno, "type": "text",
                                                      "section": current_section}))

    doc = fitz.open(path)
    try:
        seen = set()
        for pno in range(len(doc)):
            for img in doc[pno].get_images(full=True):
                xref = img[0]
                if (pno, xref) in seen:
                    continue
                seen.add((pno, xref))
                base = doc.extract_image(xref)
                fp = os.path.join(img_dir, f"{stem}_p{pno + 1}_img{xref}.{base['ext']}")
                content = _save_and_ocr(base["image"], fp)
                chunks.append(Document(page_content=content,
                                        metadata={"source": path, "page": pno + 1, "type": "image", "path": fp}))
    finally:
        doc.close()

    logger.info(f"Extracted {len(chunks)} chunks from PDF: {path}")
    return chunks


def chunk_docx(path, img_dir=None):
    logger.info(f"Chunking DOCX: {path}")
    img_dir = img_dir or os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(img_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    document = docx.Document(path)
    chunks = []

    for i, table in enumerate(document.tables):
        rows = [[c.text for c in row.cells] for row in table.rows]
        md = _table_to_md(rows)
        if md.strip():
            chunks.append(Document(page_content=md, metadata={"source": path, "type": "table", "index": i}))

    # Layout-aware text chunking: walk paragraphs in order, track the heading
    # hierarchy via paragraph styles ("Heading 1", "Heading 2", ...), and
    # flush a new chunk group whenever we cross into a new section instead of
    # dumping every paragraph in the file into one undifferentiated blob.
    heading_stack = []   # list of (level, text) - current breadcrumb path
    section_buffer = []

    def flush_section():
        text = "\n".join(section_buffer).strip()
        section_buffer.clear()
        if not text:
            return
        section_title = " > ".join(t for _, t in heading_stack)
        for piece in splitter.split_text(text):
            if piece.strip():
                content = f"Section: {section_title}\n{piece}" if section_title else piece
                chunks.append(Document(page_content=content,
                                        metadata={"source": path, "type": "text", "section": section_title}))

    for p in document.paragraphs:
        text = p.text.strip()
        if not text:
            continue
        style = (p.style.name if p.style else "") or ""
        if style == "Title" or style.startswith("Heading"):
            flush_section()
            if style == "Title":
                level = 0
                heading_stack = []
            else:
                try:
                    level = int(style.split()[-1])
                except ValueError:
                    level = 1
                heading_stack = [(l, t) for l, t in heading_stack if l < level]
            heading_stack.append((level, text))
        else:
            section_buffer.append(text)
    flush_section()

    for rel_id, rel in document.part.rels.items():
        if "image" in rel.reltype:
            ext = rel.target_part.content_type.split("/")[-1]
            fp = os.path.join(img_dir, f"{stem}_img_{rel_id}.{ext}")
            content = _save_and_ocr(rel.target_part.blob, fp)
            chunks.append(Document(page_content=content, metadata={"source": path, "type": "image", "path": fp}))

    return chunks


def _iter_shapes(shapes):
    """Recursively walk a slide's shapes, descending into group shapes so
    pictures nested inside a group aren't skipped entirely (the previous
    implementation only iterated the top-level shape collection)."""
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_shapes(shape.shapes)
        else:
            yield shape


def _is_picture_shape(shape):
    """True for ordinary inserted pictures AND pictures placed inside a
    picture placeholder. python-pptx reports a placeholder-picture's
    shape_type as PLACEHOLDER (not PICTURE), so a bare
    `shape.shape_type == MSO_SHAPE_TYPE.PICTURE` check - the previous
    implementation - silently misses any image inserted via a slide layout's
    picture placeholder, which is a very common way to add slide images."""
    if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
        return True
    try:
        return bool(shape.is_placeholder) and shape.placeholder_format.type == PP_PLACEHOLDER.PICTURE
    except Exception:
        return False


def chunk_pptx(path, img_dir=None):
    logger.info(f"Chunking PPTX: {path}")
    img_dir = img_dir or os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(img_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    prs = Presentation(path)
    chunks = []

    for i, slide in enumerate(prs.slides, start=1):
        title_text = ""
        body_parts = []
        for shape in _iter_shapes(slide.shapes):
            if shape.has_text_frame and shape.text_frame.text.strip():
                text = shape.text_frame.text.strip()
                is_title = False
                try:
                    if shape.is_placeholder and shape.placeholder_format.type in (
                        PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.CENTER_TITLE
                    ):
                        is_title = True
                except Exception:
                    pass
                if is_title and not title_text:
                    title_text = text
                else:
                    body_parts.append(text)
            if shape.has_table:
                rows = [[c.text for c in row.cells] for row in shape.table.rows]
                body_parts.append(_table_to_md(rows))
            if _is_picture_shape(shape):
                # Wrapped per-image: a single broken/linked image (shape.image
                # can raise) no longer aborts extraction for the rest of the
                # slide/deck - it's logged and skipped instead.
                try:
                    fp = os.path.join(img_dir, f"{stem}_slide{i}_img{shape.shape_id}.{shape.image.ext}")
                    body_parts.append(_save_and_ocr(shape.image.blob, fp))
                except Exception as e:
                    logger.warning(f"Slide {i}, shape {shape.shape_id}: failed to extract/OCR image ({e}). Skipping.")
        if slide.has_notes_slide:
            note = slide.notes_slide.notes_text_frame.text.strip()
            if note:
                body_parts.append(f"Notes: {note}")

        parts = ([f"Title: {title_text}"] if title_text else []) + body_parts
        content = "\n".join(parts).strip()
        if content:
            chunks.append(Document(page_content=content,
                                    metadata={"source": path, "type": "slide", "slide": i, "title": title_text}))

    return chunks


def chunk_txt(path):
    logger.info(f"Chunking Text File: {path}")
    doc = TextLoader(path, encoding="utf-8", autodetect_encoding=True).load()[0]
    return [Document(page_content=p, metadata={"source": path, "type": "text"})
            for p in splitter.split_text(doc.page_content) if p.strip()]


def chunk_code(path):
    logger.info(f"Chunking Code File: {path}")
    ext = os.path.splitext(path)[1].lower()
    doc = TextLoader(path, encoding="utf-8", autodetect_encoding=True).load()[0]
    lang = CODE_LANGUAGES.get(ext)
    sp = (RecursiveCharacterTextSplitter.from_language(language=lang, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
          if lang else splitter)
    return [Document(page_content=p, metadata={"source": path, "type": "code", "language": ext})
            for p in sp.split_text(doc.page_content) if p.strip()]


def chunk_image(path):
    """Ingests a standalone image file using OCR only - no vision-model
    captioning during ingestion (that's reserved for live chat image queries,
    see describe_image() / agent_graph.py's ocr_node)."""
    logger.info(f"Chunking Image File: {path}")
    try:
        ocr_text = ocr_image(path)
    except Exception:
        ocr_text = ""

    content = f"OCR text: {ocr_text}" if ocr_text else f"[image {path}] (no text detected via OCR)"
    return [Document(page_content=content, metadata={"source": path, "type": "image", "path": path})]


def chunk_csv(path):
    logger.info(f"Chunking CSV File: {path}")
    docs = CSVLoader(file_path=path, encoding="utf-8").load()
    for i, d in enumerate(docs):
        d.metadata.update({"source": path, "type": "row", "row": i})
    return docs


def chunk_xlsx(path):
    logger.info(f"Chunking Excel File: {path}")
    df = pd.read_excel(path)
    cols = list(df.columns)
    chunks = []
    for idx, row in df.iterrows():
        content = "\n".join(f"{c}: {row[c]}" for c in cols if pd.notna(row[c]))
        if content.strip():
            chunks.append(Document(page_content=content, metadata={"source": path, "type": "row", "row": int(idx)}))
    return chunks


def chunk_file(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return chunk_pdf(path)
    if ext == ".docx":
        return chunk_docx(path)
    if ext == ".pptx":
        return chunk_pptx(path)
    if ext == ".txt":
        return chunk_txt(path)
    if ext == ".csv":
        return chunk_csv(path)
    if ext in (".xlsx", ".xls"):
        return chunk_xlsx(path)
    if ext in IMAGE_EXTS:
        return chunk_image(path)
    if ext in CODE_LANGUAGES or ext in (".css", ".json", ".sql"):
        return chunk_code(path)
    raise ValueError(f"Unsupported file type: {ext}")


dense_embeddings = GoogleGenerativeAIEmbeddings(model=GOOGLE_EMBED_MODEL, google_api_key=GOOGLE_API_KEY)
sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")


def _client():
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=QDRANT_TIMEOUT)


def _collection_exists():
    return QDRANT_COLLECTION in [c.name for c in _client().get_collections().collections]


_index_ensured = False


def get_vectorstore():
    global _index_ensured
    if not _collection_exists():
        return None
    if not _index_ensured:
        _ensure_user_id_index()
        _index_ensured = True
    client = _client()
    return QdrantVectorStore(
        client=client, collection_name=QDRANT_COLLECTION,
        embedding=dense_embeddings, sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
    )


def _ensure_user_id_index():
    try:
        client = _client()
        client.create_payload_index(
            collection_name=QDRANT_COLLECTION,
            field_name="metadata.user_id",
            field_schema="keyword",
        )
        logger.info("Ensured payload index on metadata.user_id")
    except Exception:
        pass


def _user_filter(user_id):
    if not user_id:
        return None
    return Filter(must=[FieldCondition(key="metadata.user_id", match=MatchValue(value=user_id))])


def add_documents(docs, user_id=None):
    if not docs:
        logger.warning("No documents provided to add_documents.")
        return 0
    if user_id:
        for d in docs:
            d.metadata["user_id"] = user_id

    logger.info(f"Indexing {len(docs)} document chunks for user_id='{user_id}'...")
    batches = [docs[i:i + UPLOAD_BATCH_SIZE] for i in range(0, len(docs), UPLOAD_BATCH_SIZE)]

    if not _collection_exists():
        logger.info(f"Creating new Qdrant collection '{QDRANT_COLLECTION}' with first batch...")
        QdrantVectorStore.from_documents(
            batches[0], embedding=dense_embeddings, sparse_embedding=sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
            url=QDRANT_URL, api_key=QDRANT_API_KEY, collection_name=QDRANT_COLLECTION,
            timeout=QDRANT_TIMEOUT,
        )
        batches = batches[1:]

    _ensure_user_id_index()

    if batches:
        vs = get_vectorstore()
        for idx, batch in enumerate(batches, start=1):
            logger.info(f"Uploading batch {idx}/{len(batches)} ({len(batch)} chunks)...")
            vs.add_documents(batch)

    logger.info("Document indexing completed successfully.")
    return len(docs)


def rerank_documents(query, docs, top_n=3):
    """Reranks retrieved candidate documents using a Cross-Encoder model."""
    if not docs:
        return []

    logger.info(f"Stage 2: Re-ranking {len(docs)} documents using Cross-Encoder...")
    reranker = _get_reranker()
    pairs = [[query, doc.page_content] for doc in docs]
    scores = reranker.predict(pairs)

    for doc, score in zip(docs, scores):
        doc.metadata["rerank_score"] = float(score)

    sorted_docs = sorted(docs, key=lambda x: x.metadata["rerank_score"], reverse=True)
    top_docs = sorted_docs[:top_n]

    logger.info(f"Stage 2 Complete. Top {len(top_docs)} scores:")
    for i, doc in enumerate(top_docs, 1):
        snippet = doc.page_content[:60].replace('\n', ' ')
        logger.info(f"  Rank {i} | Score: {doc.metadata['rerank_score']:6.3f} | Text: '{snippet}...'")

    return top_docs


def search(query, user_id=None, k=3, fetch_k=5):
    """Stage 1: Hybrid candidate retrieval (fetch_k=5).
    Stage 2: Cross-Encoder re-ranking down to top k=3 results."""
    logger.info(f"Starting Search for Query: '{query}' | user_id='{user_id}'")
    vs = get_vectorstore()
    if not vs:
        logger.warning("Vectorstore does not exist. Returning empty search results.")
        return []

    logger.info(f"Stage 1: Fetching top {fetch_k} hybrid candidates from Qdrant...")
    candidate_docs = vs.similarity_search(query, k=fetch_k, filter=_user_filter(user_id))

    if not candidate_docs:
        logger.info("Stage 1: No candidates retrieved.")
        return []

    logger.info(f"Stage 1 Complete: Retained {len(candidate_docs)} candidates.")
    return rerank_documents(query, candidate_docs, top_n=k)


STRICT_I_DONT_KNOW = "I don't have enough grounded information to answer that."

PROMPT = ChatPromptTemplate.from_template(
    "Answer the question using ONLY the information explicitly present in the context below.\n"
    "First, judge whether the context is actually relevant to the question - having *some* context "
    "present does not mean it answers this particular question.\n"
    "Do not use outside knowledge, do not guess, and do not fabricate or suggest any detail that is "
    "not clearly stated in the context.\n"
    f"If the answer is not present in the context, OR the context is not relevant to the question, "
    f"respond with EXACTLY this sentence and nothing else: \"{STRICT_I_DONT_KNOW}\"\n\n"
    "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
)


def answer_query(question, docs):
    logger.info(f"Generating answer for question: '{question}' using {len(docs)} context docs.")
    context = "\n\n".join(d.page_content for d in docs) if docs else "No context found."
    llm = ChatGroq(model=GROQ_CHAT_MODEL, groq_api_key=GROQ_API_KEY, temperature=0.0)
    chain = PROMPT | llm
    res = chain.invoke({"context": context, "question": question}).content
    logger.info("Answer generated successfully.")
    return res