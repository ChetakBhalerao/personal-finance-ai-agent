import hashlib
import chromadb
import ollama
import pymupdf
from pii_masking import mask_sensitive_data
from policy_extractor import extract_structured_policy, load_structured_policy

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"

# PersistentClient keeps your indexed policies across Streamlit reruns and restarts
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="insurance_documents")


def extract_pdf_pages(pdf_bytes):
    """Extract text and tables from PDF pages, then mask PII."""
    pages = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        for page_number, page in enumerate(document, start=1):
            raw_text = page.get_text("text")

            # Extract tables as pipe-separated rows so labels stay paired with values
            table_lines = []
            try:
                tables = page.find_tables()
                for table in tables:
                    for row in table.extract():
                        cleaned_row = [
                            (cell or "").replace("\n", " ").strip()
                            for cell in row
                        ]
                        if any(cleaned_row):
                            table_lines.append(" | ".join(cleaned_row))
            except Exception:
                pass

            combined_text = raw_text
            if table_lines:
                combined_text += "\n\nExtracted Tables:\n" + "\n".join(table_lines)

            if combined_text.strip():
                pages.append({
                    "page": page_number,
                    "text": mask_sensitive_data(combined_text),
                })
    return pages


def split_text(text, chunk_size=800, overlap=150):
    """Split text into overlapping chunks."""
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def index_insurance_document(pdf_bytes):
    """Create embeddings and index an insurance PDF."""
    pages = extract_pdf_pages(pdf_bytes)
    structured_policy = None
    try:
        structured_policy = extract_structured_policy(pages)
    except Exception as val_err:
        print(f"Structured extraction warning: {val_err}")
    # Debug extracted pages using synthetic document only
    print("\nPDF extraction debug:")
    keywords = ["10,00,000", "1000000", "10 lakh", "sum insured", "policy schedule"]
    for page in pages:
        text = page["text"].lower()
        matches = [keyword for keyword in keywords if keyword in text]
        if matches:
            print(f"Page {page['page']}: Found {matches}")
    print("End of PDF extraction debug\n")

    if not pages:
        return 0

    document_id = hashlib.sha256(pdf_bytes).hexdigest()[:16]
    ids = []
    documents = []
    metadatas = []

    for page in pages:
        chunks = split_text(page["text"])
        for chunk_number, chunk in enumerate(chunks):
            ids.append(f"{document_id}-p{page['page']}-c{chunk_number}")
            documents.append(chunk)
            metadatas.append({
                "document_id": document_id,
                "page": page["page"],
            })

    embeddings = ollama.embed(
        model=EMBED_MODEL,
        input=["search_document: " + text for text in documents],
        options={"num_gpu": 0},
    )["embeddings"]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(documents)


def ask_insurance_question(question):
    """Retrieve relevant policy text and generate an answer."""
    total_chunks = collection.count()
    if total_chunks == 0:
        return "Please upload an insurance PDF first."

    question_lower = question.lower()
    coverage_keywords = [
        "coverage amount",
        "sum insured",
        "total coverage",
        "base coverage",
        "family floater",
        "limit",
        "benefit",
        "amount",
    ]

    high_signal_terms = [
        "policy schedule",
        "certificate",
        "base sum insured",
        "total sum insured",
        "sum insured",
        "family floater",
        "booster+",
        "safeguard+",
    ]

    # Expand query when the user asks about coverage/sum insured
    if any(keyword in question_lower for keyword in coverage_keywords):
        search_query = (
            f"{question} Insurance Certificate Policy Schedule "
            "Base Sum Insured Family Floater Booster+ Safeguard+"
        )
    else:
        search_query = question

    # Use 'search_query:' prefix for nomic-embed-text queries
    query_embedding = ollama.embed(
        model=EMBED_MODEL,
        input="search_query: " + search_query,
        options={"num_gpu": 0},
    )["embeddings"][0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(5, total_chunks),
        include=["documents", "metadatas"],
    )

    semantic_docs = list(zip(results["documents"][0], results["metadatas"][0]))

    # Score and rank all indexed chunks by high-signal coverage terms
    scored_keyword_docs = []
    if any(keyword in question_lower for keyword in coverage_keywords):
        all_records = collection.get(include=["documents", "metadatas"])
        for text, metadata in zip(all_records["documents"], all_records["metadatas"]):
            text_lower = text.lower()
            score = sum(2 for term in high_signal_terms if term in text_lower)
            score += sum(1 for kw in coverage_keywords if kw in text_lower)
            if score >= 2:
                scored_keyword_docs.append((score, text, metadata))

    scored_keyword_docs.sort(key=lambda item: item[0], reverse=True)
    keyword_docs = [(text, metadata) for _, text, metadata in scored_keyword_docs]

    # Combine prioritizing highest-scoring keyword matches, then deduplicate
    combined_docs = keyword_docs + semantic_docs
    unique_docs = []
    seen = set()
    for text, metadata in combined_docs:
        key = (metadata.get("document_id"), metadata.get("page"), text)
        if key not in seen:
            seen.add(key)
            unique_docs.append((text, metadata))

    # Top 3 chunks keeps llama3.2:3b focused on the Policy Schedule
    unique_docs = unique_docs[:3]

    # Surface lines mentioning sum insured / floater at the top of the context
    highlighted_lines = []
    for text, metadata in unique_docs:
        for line in text.splitlines():
            line_lower = line.lower()
            if any(term in line_lower for term in ["sum insured", "floater", "booster+", "safeguard+", "m-iracle"]):
                highlighted_lines.append(f"[Page {metadata['page']}] {line.strip()}")

    highlights_block = ""
    if highlighted_lines:
        highlights_block = "Key Coverage Lines:\n" + "\n".join(highlighted_lines[:15]) + "\n\n"

    context = highlights_block + "\n\n".join(
        f"Page {metadata['page']}:\n{text}" for text, metadata in unique_docs
    )

    print("\n=== CONTEXT SENT TO LLM ===")
    print(context)
    print("===========================\n")

    system_prompt = """You are an insurance policy assistant. Answer the question directly using the Policy context.

Rules:
1. State the Base Sum Insured (e.g., INR 10,00,000) and the Plan Opted (e.g., Family Floater).
2. If additional accumulated amounts are listed in the Cover Details table (such as Safeguard+ or Booster+), list each component and the combined Total Sum Insured (e.g., Base + Safeguard+ + Booster+ = INR 20,56,600), plus any separate benefits like M-iracle.
3. For a Family Floater policy, clarify that the sum insured is shared across all insured members (do not multiply by the number of members).
4. Always cite the Page number (e.g., Page 3).
5. Use only numbers explicitly written in the Policy context."""

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Policy context:\n{context}\n\nQuestion: {question}",
            },
        ],
        options={
            "temperature": 0,
            "num_gpu": 0,
        },
    )
    return response.message.content

def answer_structured_policy_question(question: str) -> str:
    """Answer schedule/numerical policy questions from validated Pydantic schema, falling back to RAG."""
    policy = load_structured_policy()
    if policy is None:
        return ask_insurance_question(question)

    q = question.lower()
    if any(k in q for k in ["sum insured", "coverage", "floater", "booster", "safeguard"]):
        addon_text = (
            ", ".join(f"{a.name} ₹{a.amount:,.0f}" for a in policy.addons)
            if policy.addons
            else "None"
        )
        plan_label = policy.plan_type or "Standard"
        if policy.insured_member_count > 1 and "floater" in plan_label.lower():
            member_note = f"shared across {policy.insured_member_count} members"
        else:
            member_note = f"{policy.insured_member_count} member(s)"

        return (
            f"- **Plan Type:** {plan_label} ({member_note})\n"
            f"- **Base Sum Insured:** ₹{policy.base_sum_insured:,.0f}\n"
            f"- **Add-ons & Bonus:** {addon_text}\n"
            f"- **Validated Total Coverage:** ₹{policy.total_sum_insured:,.0f} (Page {policy.source_page})"
        )


    if any(k in q for k in ["expiry", "expire", "valid", "renewal", "start date", "period"]):
        return (
            f"- **Policy Period:** {policy.policy_start_date or 'N/A'} to **{policy.policy_expiry_date or 'N/A'}** "
            f"(Page {policy.source_page})"
        )

    if "premium" in q and policy.gross_premium is not None:
        return f"- **Gross Premium Paid:** ₹{policy.gross_premium:,.2f} (Page {policy.source_page})"

    # For open-ended policy wording (exclusions, waiting periods, diseases), use ChromaDB RAG
    return ask_insurance_question(question)