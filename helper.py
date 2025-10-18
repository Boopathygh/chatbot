from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load local text file
def load_text_file(path):
    loader = TextLoader(path)
    documents = loader.load()
    return documents

# Split the text into small chunks
def text_split(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    text_chunks = splitter.split_documents(documents)
    return text_chunks

# Download embeddings model
def get_embeddings():
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    return embeddings

# Create FAISS vector store locally (no Pinecone)
def create_local_vectorstore(text_chunks, embeddings):
    vectorstore = FAISS.from_documents(text_chunks, embeddings)
    return vectorstore