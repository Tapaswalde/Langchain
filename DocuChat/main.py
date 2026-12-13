from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model
import os
from dotenv import load_dotenv

load_dotenv()


# data ingestion
file_path = "./attention-is-all-you-need-Paper.pdf"
loader = PyPDFLoader(file_path)
doc = loader.load()

# print(doc[0].metadata)


# data splitting

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

all_splits = text_splitter.split_documents(doc)

# print(all_splits)
# print(f"Paper split into {len(all_splits)} sub-documents.")
# print(f"Metadata: {all_splits[0].metadata}")

# Now perform Embedding

embedding_model=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

# Initializing chromaDB

vector_store=Chroma(
    collection_name="research_collection",
    embedding_function=embedding_model,
    persist_directory="./chroma_langchain_db"
)

document_ids = vector_store.add_documents(documents=all_splits)

sample = vector_store.get(limit=1,include=["embeddings","documents"])


# Building retrieval Function
# it uses cosine similarity , similarity search method.
# k=2 two words having similar semantics
def retrieve_context(query:str,k:int=2):
    retrieved_docs = vector_store.similarity_search(query,k=k)

    docs_content = ""
    for doc in retrieved_docs:
        docs_content += f"Source: {doc.metadata}\n"
        docs_content += f"Content: {doc.page_content}\n\n"
    return docs_content, retrieved_docs


# Calling it via LLM

api_key = os.getenv('GEMINI_API_KEY')
model = init_chat_model(
    "google_genai:gemini-3.5-flash-lite",
    api_key=api_key
)


def docu_chat(user_query):
    context,source_docs=retrieve_context(user_query,k=2)

    system_message = f"""You are a helpful chatbot.
                     Use only the following pieces of context to answer the 
                     question. Don't makeup any new information: {context} """

    messages = [
    {"role": "system", "content": system_message},
    {"role": "user", "content": user_query}
    ]

    response = model.invoke(messages)
    return {
        "answer": response.content,
        "source_documents": source_docs,
        "context_used": context
    }

result = docu_chat("Explain what is the use of decoders in transformers ?")
print(result)
print(result["answer"])

    