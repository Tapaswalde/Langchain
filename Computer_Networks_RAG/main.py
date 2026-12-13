import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model
import gradio as gr

load_dotenv()

persist_dir = "./chroma_langchain_db"

# Initialize embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

# Initialize ChromaDB
vector_store = Chroma(
    collection_name="cn_collection",
    embedding_function=embedding_model,
    persist_directory=persist_dir
)

# Only ingest the PDF if the collection is currently empty
if vector_store._collection.count() == 0:
    file_path = "./CN_KB.pdf"
    loader = PyPDFLoader(file_path)
    doc = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    all_splits = text_splitter.split_documents(doc)
    vector_store.add_documents(documents=all_splits)
    print(f"Added {len(all_splits)} chunks to ChromaDB.")

# Retrieving part
def retrieve_context(query: str, k: int = 2):
    retrieved_docs = vector_store.similarity_search(query, k=k)

    docs_content = ""
    for doc in retrieved_docs:
        docs_content += f"Source: {doc.metadata}\n"
        docs_content += f"Content: {doc.page_content}\n\n"

    return docs_content, retrieved_docs

# Print the retrieved text to verify it works
content, _ = retrieve_context("What is Computer Network ? ")
print(content)

# Initialize the LLM

api_key = os.getenv('GOOGLE_API_KEY')
model = init_chat_model(
    "google_genai:gemini-3.5-flash-lite",
    api_key=api_key
)

# 6. RAG Chat Function
def docu_chat(user_query: str):
    context, source_docs = retrieve_context(user_query, k=2)

    system_message = f"""You are a helpful chatbot.
Use only the following pieces of context to answer the question. 
If the answer is not in the context, say you don't know. Don't make up any new information.

Context:
{context}"""

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_query}
    ]

    response = model.invoke(messages)
    
    # Safely extract plain text even if response.content is a list of blocks
    if isinstance(response.content, list):
        answer_text = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in response.content
        )
    else:
        answer_text = str(response.content)

    return {
        "answer": answer_text,
        "source_documents": source_docs,
        "context_used": context
    }


# 7. Gradio Adapter Function
def gradio_qa_handler(message: str):
    result = docu_chat(message)
    answer = result["answer"]
    sources = result["source_documents"]

    # Format retrieved PDF pages into a clean collapsible dropdown
    sources_md = "\n\n<details><summary>📚 View Retrieved Sources</summary>\n\n"
    for i, doc in enumerate(sources, 1):
        page = doc.metadata.get("page", "Unknown")
        snippet = doc.page_content.strip().replace("\n", " ")
        sources_md += f"**Source {i} (Page {page}):**\n> {snippet[:300]}...\n\n"
    sources_md += "</details>"

    return answer + sources_md

# 8. Build and Launch Stateless Gradio UI
demo = gr.Interface(
    fn=gradio_qa_handler,
    inputs=gr.Textbox(label="Your Question", placeholder="Ask something about Computer Networks..."),
    outputs=gr.Markdown(label="Answer"),
    title="📘 Computer Networks RAG Assistant",
    description="Ask questions grounded in `CN_KB.pdf`.",
    examples=[
        "What is a Computer Network?",
        "Explain the OSI model layers.",
        "What is the difference between TCP and UDP?"
    ],
)

if __name__ == "__main__":
    demo.launch()