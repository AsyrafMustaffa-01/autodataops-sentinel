import math
import re
import uuid
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from sentinel.db.postgres import get_pg_conn
from sentinel.llm.router import LLMRouter

_H1_PATTERN = re.compile(r"(?m)^#\s+(.+?)\s*$")
_H2_PATTERN = re.compile(r"(?m)^##[ \t]+(.+?)\s*$")
_CHUNK_NAMESPACE = uuid.UUID("61cd1de7-7e68-4aeb-9bca-fd48dd1a6a22")


@dataclass
class RunbookChunk:
    chunk_id: str
    doc_name: str
    section_heading: str
    content: str
    rrf_score: float


def chunk_markdown_runbooks(runbooks_dir: Path) -> list[dict[str, str]]:
    folder = Path(runbooks_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"Runbook directory does not exist: {folder}")

    chunks: list[dict[str, str]] = []
    for markdown_file in sorted(folder.glob("*.md")):
        text = markdown_file.read_text(encoding="utf-8").strip()
        if not text:
            continue

        title_match = _H1_PATTERN.search(text)
        title = title_match.group(1).strip() if title_match else markdown_file.stem
        headings = list(_H2_PATTERN.finditer(text))
        sections: list[tuple[str, str]] = []
        if headings:
            for index, match in enumerate(headings):
                section_end = (
                    headings[index + 1].start()
                    if index + 1 < len(headings)
                    else len(text)
                )
                section_body = text[match.end() : section_end].strip()
                sections.append((match.group(1).strip(), section_body))
        else:
            sections.append((title, text))

        heading_occurrences: defaultdict[str, int] = defaultdict(int)
        for heading, body in sections:
            heading_occurrences[heading] += 1
            content = f"# {title}\n\n## {heading}"
            if body:
                content = f"{content}\n\n{body}"
            identity = (
                f"{markdown_file.name}:{heading}:"
                f"{heading_occurrences[heading]}"
            )
            chunks.append(
                {
                    "chunk_id": str(
                        uuid.uuid5(_CHUNK_NAMESPACE, identity)
                    ),
                    "doc_name": markdown_file.name,
                    "section_heading": heading,
                    "content": content,
                }
            )
    return chunks


def _validated_embeddings(
    embeddings: list[list[float]], expected_count: int, expected_dimension: int
) -> list[list[float]]:
    if len(embeddings) != expected_count:
        raise ValueError(
            f"Expected {expected_count} embeddings, received {len(embeddings)}"
        )
    validated: list[list[float]] = []
    for index, embedding in enumerate(embeddings):
        if len(embedding) != expected_dimension:
            raise ValueError(
                f"Embedding {index} has dimension {len(embedding)}; "
                f"expected {expected_dimension}"
            )
        vector = [float(value) for value in embedding]
        if not all(math.isfinite(value) for value in vector):
            raise ValueError(f"Embedding {index} contains a non-finite value")
        validated.append(vector)
    return validated


def index_runbooks_to_postgres(runbooks_dir: Path, router: LLMRouter) -> int:
    chunks = chunk_markdown_runbooks(runbooks_dir)
    if not chunks:
        return 0

    embeddings = _validated_embeddings(
        router.embed_texts([chunk["content"] for chunk in chunks]),
        len(chunks),
        router.settings.embedding_dim,
    )
    with get_pg_conn() as conn:
        with conn.cursor() as cursor:
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                cursor.execute(
                    """
                    INSERT INTO rag.runbook_chunks
                        (chunk_id, doc_name, section_heading, content, embedding)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        doc_name = EXCLUDED.doc_name,
                        section_heading = EXCLUDED.section_heading,
                        content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding;
                    """,
                    (
                        chunk["chunk_id"],
                        chunk["doc_name"],
                        chunk["section_heading"],
                        chunk["content"],
                        embedding,
                    ),
                )
        conn.commit()
    return len(chunks)


def search_runbooks_hybrid(
    query: str, router: LLMRouter, top_k: int = 3
) -> list[RunbookChunk]:
    if not query.strip():
        raise ValueError("Runbook search query must not be empty")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    def local_search() -> list[RunbookChunk]:
        local_chunks = chunk_markdown_runbooks(router.settings.runbooks_dir)
        query_terms = {
            term
            for term in re.findall(r"[a-z0-9]+", query.lower())
            if len(term) >= 3
        }
        scored = sorted(
            local_chunks,
            key=lambda chunk: sum(
                1
                for term in query_terms
                if term in chunk["content"].lower()
            ),
            reverse=True,
        )
        return [
            RunbookChunk(
                chunk_id=chunk["chunk_id"],
                doc_name=chunk["doc_name"],
                section_heading=chunk["section_heading"],
                content=chunk["content"],
                rrf_score=0.03,
            )
            for chunk in scored[:top_k]
        ]

    candidate_limit = max(top_k * 4, 20)
    embedding = _validated_embeddings(
        router.embed_texts([query]), 1, router.settings.embedding_dim
    )[0]
    sql = """
    WITH vec_rank AS (
        SELECT chunk_id,
               ROW_NUMBER() OVER (ORDER BY distance, chunk_id) AS r_vec
        FROM (
            SELECT chunk_id, embedding <=> %s::vector AS distance
            FROM rag.runbook_chunks
            ORDER BY distance, chunk_id
            LIMIT %s
        ) AS nearest
    ),
    fts_rank AS (
        SELECT chunk_id,
               ROW_NUMBER() OVER (ORDER BY score DESC, chunk_id) AS r_fts
        FROM (
            SELECT chunk_id,
                   ts_rank_cd(
                       content_tsv, websearch_to_tsquery('english', %s)
                   ) AS score
            FROM rag.runbook_chunks
            WHERE content_tsv @@ websearch_to_tsquery('english', %s)
            ORDER BY score DESC, chunk_id
            LIMIT %s
        ) AS matching
    ),
    fused AS (
        SELECT COALESCE(v.chunk_id, f.chunk_id) AS chunk_id,
               COALESCE(1.0 / (60 + v.r_vec), 0.0)
                 + COALESCE(1.0 / (60 + f.r_fts), 0.0) AS rrf_score
        FROM vec_rank AS v
        FULL OUTER JOIN fts_rank AS f ON v.chunk_id = f.chunk_id
    )
    SELECT c.chunk_id::text, c.doc_name, c.section_heading, c.content,
           fused.rrf_score
    FROM fused
    JOIN rag.runbook_chunks AS c ON c.chunk_id = fused.chunk_id
    ORDER BY fused.rrf_score DESC, c.chunk_id
    LIMIT %s;
    """
    try:
        with get_pg_conn() as conn, conn.cursor() as cursor:
            cursor.execute(
                sql,
                (
                    embedding,
                    candidate_limit,
                    query,
                    query,
                    candidate_limit,
                    top_k,
                ),
            )
            rows = cursor.fetchall()
    except Exception:  # noqa: BLE001
        return local_search()

    return [
        RunbookChunk(
            chunk_id=row[0],
            doc_name=row[1],
            section_heading=row[2],
            content=row[3],
            rrf_score=round(float(row[4]), 5),
        )
        for row in rows
    ]
