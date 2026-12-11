
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import pymupdf
from app.llm import generate_answer

from app.chunking import create_chunks
from app.embeddings import generate_embedding
from app.vector_store import create_table, save_chunk, hybrid_search


app = FastAPI()

# Create database table when application starts
create_table()


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "AI Search Engine is running!"}



@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    pdf_bytes = await file.read()

    try:
        document = pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        # Step 1: Extract text page by page
        pages = []

        for page_number, page in enumerate(document, start=1):

            page_text = page.get_text()

            if page_text.strip():
                pages.append({
                    "page_number": page_number,
                    "text": page_text
                })

        document.close()

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read this PDF"
        )

    # Step 2: Check whether the PDF contains extractable text
    if not pages:
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in PDF"
        )

    # Step 3: Split each page into chunks
    all_chunks = []

    for page in pages:

        chunks = create_chunks(page["text"])

        for chunk in chunks:
            all_chunks.append({
                "text": chunk,
                "page_number": page["page_number"]
            })

    # Step 4: Generate embeddings and save chunks with page numbers
    for chunk in all_chunks:

        embedding = generate_embedding(chunk["text"])

        save_chunk(
            file.filename,
            chunk["text"],
            embedding,
            chunk["page_number"]
        )

    return {
        "filename": file.filename,
        "total_chunks": len(all_chunks),
        "message": "Document processed and stored successfully"
    }

@app.post("/ask")
def ask_question(request: QuestionRequest):

    question = request.question

    # Generate query embedding
    query_embedding = generate_embedding(question)

    # Retrieve using hybrid search
    results = hybrid_search(
        query_embedding=query_embedding,
        query=question,
        top_k=3,
        candidate_k=10,
        min_score=0.50
    )

    if not results:
        return {
            "question": question,
            "answer": "I could not find relevant information in the uploaded documents.",
            "sources": []
        }

    # Build context
    context = "\n\n".join(
        result["text"] for result in results
    )

    # Generate answer
    answer = generate_answer(question, context)

    sources = []

    for result in results:
        sources.append({
            "document": result["document"],
            "page": result["page"],
            "semantic_score": result["semantic_score"],
            "bm25_score": result["bm25_score"],
            "semantic_rank": result["semantic_rank"],
            "bm25_rank": result["bm25_rank"],
            "rrf_score": result["rrf_score"]
        })

    return {
        "question": question,
        "answer": answer,
        "sources": sources
    }