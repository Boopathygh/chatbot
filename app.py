from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain_core.messages import HumanMessage, AIMessage
import os
from pathlib import Path

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("❌ GOOGLE_API_KEY not found in .env file")

# Configuration
DOCUMENT_PATH = "Medical_book.txt"
VECTORSTORE_PATH = "vectorstore_cache"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K_RESULTS = 3

# System prompt with context awareness
SYSTEM_PROMPT = """You are a helpful medical assistant. Use the following context to answer the user's question.
You can see the conversation history, so you can reference previous questions and answers.
If you don't know the answer based on the context, say so - don't make up information.

Context: {context}"""

# Prompt for reformulating questions based on chat history
CONTEXTUALIZE_PROMPT = """Given a chat history and the latest user question which might reference context in the chat history,
formulate a standalone question which can be understood without the chat history.
Do NOT answer the question, just reformulate it if needed and otherwise return it as is."""


def load_text_file(path):
    """Load local text file"""
    if not Path(path).exists():
        raise FileNotFoundError(f"❌ File not found: {path}")
    loader = TextLoader(path)
    return loader.load()


def text_split(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Split text into chunks"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    return splitter.split_documents(documents)


def get_embeddings():
    """Get HuggingFace embeddings model"""
    return HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')


def load_or_create_vectorstore(text_chunks, embeddings, cache_path=VECTORSTORE_PATH):
    """Load cached vectorstore or create new one"""
    if Path(cache_path).exists():
        print("📦 Loading cached vector store...")
        return FAISS.load_local(cache_path, embeddings, allow_dangerous_deserialization=True)
    else:
        print("🔨 Creating new vector store...")
        vectorstore = FAISS.from_documents(text_chunks, embeddings)
        vectorstore.save_local(cache_path)
        print(f"💾 Vector store saved to {cache_path}")
        return vectorstore


def initialize_rag_chain():
    """Initialize the RAG chain with memory"""
    # Load and prepare documents
    print("📘 Loading documents...")
    documents = load_text_file(DOCUMENT_PATH)
    text_chunks = text_split(documents)
    print(f"✂️  Split into {len(text_chunks)} chunks")

    # Create embeddings and vector store
    print("🔍 Setting up embeddings...")
    embeddings = get_embeddings()
    vectorstore = load_or_create_vectorstore(text_chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K_RESULTS})

    # Initialize LLM
    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        api_key=GOOGLE_API_KEY,
        temperature=0.3
    )

    # Create history-aware retriever
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", CONTEXTUALIZE_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    # Create QA prompt with memory
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    # Build chain
    qa_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)

    return rag_chain


def main():
    """Main chat loop with conversation memory"""
    try:
        rag_chain = initialize_rag_chain()
        chat_history = []  # Store conversation history
        
        print("\n🤖 Chatbot ready with memory! Type 'exit', 'quit', or 'q' to stop.")
        print("💡 I can remember our conversation, so feel free to ask follow-up questions!")
        print("=" * 60 + "\n")

        while True:
            try:
                msg = input("You: ").strip()
                
                if not msg:
                    continue
                    
                if msg.lower() in ["exit", "quit", "q"]:
                    print("\n👋 Goodbye!")
                    break

                # Invoke chain with chat history
                response = rag_chain.invoke({
                    "input": msg,
                    "chat_history": chat_history
                })
                
                bot_answer = response['answer']
                print(f"\nBot: {bot_answer}\n")
                
                # Update chat history
                chat_history.append(HumanMessage(content=msg))
                chat_history.append(AIMessage(content=bot_answer))
                
                # Optional: Limit history to last 10 exchanges (20 messages)
                if len(chat_history) > 20:
                    chat_history = chat_history[-20:]
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"⚠️  Error processing query: {e}\n")

    except FileNotFoundError as e:
        print(e)
    except Exception as e:
        print(f"❌ Initialization error: {e}")


if __name__ == "__main__":
    main()