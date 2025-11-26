import io
import faiss
import numpy as np
import requests
from bs4 import BeautifulSoup
from PyPDF2 import PdfReader
from openai import OpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter

# ---------------------- PDF Ingestion ----------------------
# Tue. 11/18/25: Sean:
# def ingest_pdfs(uploaded_files, api_key):
#     client = OpenAI(api_key=api_key)
#     texts = []

#     for file in uploaded_files:
#         pdf = PdfReader(io.BytesIO(file.read()))
#         content = ""
#         for page in pdf.pages:
#             content += page.extract_text() or ""
#         texts.append(content)

#     return _create_vectorstore(texts, client)
#     Sun. 11/23/25: Sean:
#     return create_vector_database(texts, client)


# ---------------------- URL Ingestion ----------------------
def ingest_url(url, api_key):
    client = OpenAI(api_key=api_key)
    try:
        response = requests.get(url)
        soup = BeautifulSoup(response.text, "html.parser")
        for script in soup(["script", "style"]):
            script.extract()
        text = soup.get_text(separator="\n")
    except Exception as e:
        raise ValueError(f"Error fetching URL: {e}")

    # return _create_vectorstore([text], client)
    # Sun. 11/23/25: Sean:
    return _create_vector_database([text], client)


# ---------------------- Vector Database Creation ----------------------
# def _create_vectorstore(texts, client):
# Sun. 11/23/25: Sean:
def _create_vector_database(texts, client):
    combined_text = "\n".join(texts)

    # Split the combined_text into overlapping chunks for better retrieval.
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(combined_text)

    # Embed data chunks into a vector database
    embeddings = np.array([
        client.embeddings.create(input=c, model="text-embedding-3-small").data[0].embedding
        for c in chunks
    ], dtype="float32")

    # Use Facebook AI Similarity Search (FAISS) 
    # to index the embedded data vectors in the vector database
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    return {"chunks": chunks, "embeddings": embeddings, "index": index}


# ---------------------- Query Answering ----------------------
def answer_query(db, query, api_key):
    """
    Given a FAISS-backed text index, retrieve top data chunks 
    and generate an answer using OpenAI's LLM model.
    """
    client = OpenAI(api_key=api_key)

    # Embed a query
    query_emb = np.array([
        client.embeddings.create(input=query, model="text-embedding-3-small").data[0].embedding
    ], dtype="float32")

    # Retrieve top 3 data chunks relevant to the query
    D, I = db["index"].search(query_emb, k=3)
    retrieved_chunks = [db["chunks"][i] for i in I[0]]

    context = "\n\n".join(retrieved_chunks)

    # Compose a prompt
    prompt = f"""
    You are an AI assistant that answers questions based on the following context:

    Context:
    {context}

    Question: {query}

    Provide a concise, helpful, and accurate answer.
    """

    # Generate a response
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            # {"role": "system", "content": "You are a helpful assistant for document/URL Q&A."},
            # Tue. 11/18/25: Sean:
            {"role": "system", "content": "You are a helpful assistant for website URL Q&A."},
            {"role": "user", "content": prompt}
        ],
        # Sat. 11/22/25: Sean:
        max_tokens=500
    )

    return response.choices[0].message.content.strip()
