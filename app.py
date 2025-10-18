from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from helper import load_text_file, text_split, get_embeddings, create_local_vectorstore
from prompt import system_prompt
import os

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("❌ GOOGLE_API_KEY not found in .env file")

# Load and split text data
print("📘 Loading and preparing documents...")
documents = load_text_file("Medical_book.txt")
text_chunks = text_split(documents)

# Create local embeddings and vector store
print("🔍 Creating embeddings and vector store...")
embeddings = get_embeddings()
vectorstore = create_local_vectorstore(text_chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Initialize Gemini model
llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", api_key=GOOGLE_API_KEY)

# Create prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# Build RAG chain
qa_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, qa_chain)

print("🤖 Chatbot ready! Type 'exit' or 'quit' to stop.\n")

# Terminal chat loop
while True:
    msg = input("You: ")
    if msg.lower() in ["exit", "quit"]:
        print("👋 Goodbye!")
        break

    try:
        response = rag_chain.invoke({"input": msg})
        print("Bot:", response["answer"])
    except Exception as e:
        print("⚠️ Error:", e)
