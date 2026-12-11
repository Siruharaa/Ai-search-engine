
import sqlite3
import json
import math
import re

DB_PATH = "ai_search.db"


def get_connection():
    return sqlite3.connect(DB_PATH)



def create_table():
    conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_name TEXT,
            chunk_text TEXT,
            embedding TEXT,
            page_number INTEGER
        )
    """)

    # Safely upgrade existing databases
    columns = [
        row[1]
        for row in conn.execute("PRAGMA table_info(chunks)").fetchall()
    ]

    if "page_number" not in columns:
        conn.execute(
            "ALTER TABLE chunks ADD COLUMN page_number INTEGER"
        )

    # Create a full-text search index for BM25
    conn.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
        USING fts5(
            chunk_text,
            document_name UNINDEXED,
            page_number UNINDEXED
        )
    """)

    # Index existing chunks that are not yet in FTS5
    conn.execute("""
        INSERT INTO chunks_fts(
            rowid, chunk_text, document_name, page_number
        )
        SELECT
            c.id, c.chunk_text, c.document_name,
            COALESCE(c.page_number, 0)
        FROM chunks c
        WHERE NOT EXISTS (
            SELECT 1
            FROM chunks_fts f
            WHERE f.rowid = c.id
        )
    """)

    conn.commit()
    conn.close()





def save_chunk(document_name, chunk_text, embedding, page_number):

    conn = get_connection()

    cursor = conn.execute(
        """
        INSERT INTO chunks
        (document_name, chunk_text, embedding, page_number)
        VALUES (?, ?, ?, ?)
        """,
        (
            document_name,
            chunk_text,
            json.dumps(embedding),
            page_number
        )
    )

    # Get the ID assigned to this chunk
    chunk_id = cursor.lastrowid

    # Add the same chunk to the BM25 index
    conn.execute(
        """
        INSERT INTO chunks_fts
        (rowid, chunk_text, document_name, page_number)
        VALUES (?, ?, ?, ?)
        """,
        (
            chunk_id,
            chunk_text,
            document_name,
            page_number if page_number is not None else 0
        )
    )

    conn.commit()
    conn.close()



def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))

    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))

    if norm_a == 0 or norm_b == 0:
        return 0

    return dot / (norm_a * norm_b)




def search_chunks(query_embedding, top_k=3, min_score=0.50):
    conn = get_connection()

    rows = conn.execute(
        """
        SELECT id,document_name, chunk_text, embedding, page_number
        FROM chunks
        """
    ).fetchall()

    conn.close()

    results = []

    for chunk_id,document_name, chunk_text, embedding_json, page_number in rows:

        stored_embedding = json.loads(embedding_json)

        score = cosine_similarity(
            query_embedding,
            stored_embedding
        )

        if score >= min_score:
            results.append({
                "id": chunk_id,
                "document": document_name,
                "page": page_number,
                "text": chunk_text,
                "score": score
            })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]



def search_bm25(query, top_k=3):

    # Extract words and remove punctuation
    terms = re.findall(r"[A-Za-z0-9_]+", query)

    if not terms:
        return []

    # Build a safe FTS5 query
    fts_query = " OR ".join(
        f'"{term}"' for term in terms
    )

    conn = get_connection()

    rows = conn.execute(
        """
        SELECT
            rowid,
            document_name,
            chunk_text,
            page_number,
            bm25(chunks_fts) AS score
        FROM chunks_fts
        WHERE chunks_fts MATCH ?
        ORDER BY score
        LIMIT ?
        """,
        (fts_query, top_k)
    ).fetchall()

    conn.close()

    results = []

    for row_id, document_name, chunk_text, page_number, score in rows:

        results.append({
            "id": row_id,
            "document": document_name,
            "page": page_number if page_number != 0 else None,
            "text": chunk_text,
            "score": score
        })

    return results

def hybrid_search(
    query_embedding,
    query,
    top_k=3,
    candidate_k=10,
    min_score=0.50,
    rrf_k=60
):

    # Get independent rankings
    semantic_results = search_chunks(
        query_embedding,
        top_k=candidate_k,
        min_score=min_score
    )

    bm25_results = search_bm25(
        query,
        top_k=candidate_k
    )

    # Store results by their unique chunk ID
    combined = {}

    # Add semantic ranking contributions
    for rank, result in enumerate(semantic_results, start=1):

        chunk_id = result["id"]

        combined[chunk_id] = {
            "id": chunk_id,
            "document": result["document"],
            "page": result["page"],
            "text": result["text"],
            "semantic_score": result["score"],
            "bm25_score": None,
            "semantic_rank": rank,
            "bm25_rank": None,
            "rrf_score": 1 / (rrf_k + rank)
        }

    # Add BM25 ranking contributions
    for rank, result in enumerate(bm25_results, start=1):

        chunk_id = result["id"]

        if chunk_id not in combined:
            combined[chunk_id] = {
                "id": chunk_id,
                "document": result["document"],
                "page": result["page"],
                "text": result["text"],
                "semantic_score": None,
                "bm25_score": result["score"],
                "semantic_rank": None,
                "bm25_rank": rank,
                "rrf_score": 0
            }

        else:
            combined[chunk_id]["bm25_score"] = result["score"]
            combined[chunk_id]["bm25_rank"] = rank

        combined[chunk_id]["rrf_score"] += (
            1 / (rrf_k + rank)
        )

    # Sort by combined RRF score
    results = list(combined.values())

    results.sort(
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    return results[:top_k]

