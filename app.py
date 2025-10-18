from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.memory import ConversationBufferMemory
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from helper import load_text_file, text_split, get_embeddings, create_local_vectorstore
from prompt import system_prompt
import os

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("❌ GOOGLE_API_KEY not found in .env file")

# Step 1: Load and prepare documents
print("📘 Loading and preparing documents...")
documents = load_text_file("Medical_book.txt")
text_chunks = text_split(documents)

# Step 2: Create local embeddings and FAISS vector store
print("🔍 Creating embeddings and vector store...")
embeddings = get_embeddings()
vectorstore = create_local_vectorstore(text_chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Step 3: Initialize Gemini model
llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", api_key=GOOGLE_API_KEY)

# Step 4: Add memory (conversation history)
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# Step 5: Define the prompt (including memory placeholder)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
])

# Step 6: Create RAG chain for retrieval
qa_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, qa_chain)

# Step 7: Combine RAG + Memory using new Runnable API
chain = (
    RunnablePassthrough.assign(context=lambda x: rag_chain.invoke({"input": x["input"]}))
    | (lambda x: {"input": f"Context: {x['context']['answer']}\nUser Query: {x['input']}"})
    | prompt
    | llm
    | StrOutputParser()
)

print("🤖 Chatbot with memory (latest LangChain) ready! Type 'exit' or 'quit' to stop.\n")

# Step 8: Terminal chat loop
chat_history = []

while True:
    msg = input("You: ")
    if msg.lower() in ["exit", "quit"]:
        print("👋 Goodbye!")
        break

    try:
        # Add to memory
        memory.chat_memory.add_user_message(msg)

        # Generate response with memory + retrieval
        response = chain.invoke({"input": msg, "chat_history": chat_history})

        print("Bot:", response)

        # Save bot reply to memory
        memory.chat_memory.add_ai_message(response)
        chat_history = memory.chat_memory.messages

    except Exception as e:
        print("⚠️ Error:", e)
