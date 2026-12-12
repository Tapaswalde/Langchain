from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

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

print(all_splits)
print(f"Paper split into {len(all_splits)} sub-documents.")
print(f"Metadata: {all_splits[0].metadata}")