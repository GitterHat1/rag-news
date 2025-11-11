import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="News Summarizer + Q&A", layout="wide")
st.title("📰 News Article Summarizer + Q&A System")

# File upload
uploaded_files = st.file_uploader("Upload multiple news text files", type=["txt"], accept_multiple_files=True)

if uploaded_files:
    st.info("Processing your articles...")

    # Load embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Combine all text
    all_texts = []
    for file in uploaded_files:
        text = file.read().decode("utf-8")
        all_texts.append(text)

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = splitter.create_documents(all_texts)

    # Create FAISS vector store
    db = FAISS.from_documents(docs, embeddings)
    retriever = db.as_retriever(search_kwargs={"k": 5})

    # Create LLM
    llm = ChatGroq(model_name="llama-3.1-8b-instant", groq_api_key=GROQ_API_KEY)

    # Prompt template
    prompt = ChatPromptTemplate.from_template("""
    You are an assistant that summarizes and answers questions about news articles.

    Context: {context}

    Question: {question}

    Give short, fact-based, clear answers.
    """)

    # RAG chain
    rag_chain = (
        {"context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)),
         "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    st.success("✅ Articles processed! Ask your question below:")

    user_input = st.text_input("Ask a question about the news articles:")

    if user_input:
        with st.spinner("Thinking..."):
            answer = rag_chain.invoke(user_input)
            st.write("### 🧠 Answer:")
            st.write(answer)

