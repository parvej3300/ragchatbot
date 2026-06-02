import io
import os
import pdfplumber
import streamlit as st

from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="PDF Chatbot")

@st.cache_data(show_spinner=False)
def extract_pdf_text(file_bytes: bytes) -> str:
    text = ""
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

@st.cache_data(show_spinner=False)
def split_pdf_text(text: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_text(text)

@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

@st.cache_resource(show_spinner=False)
def create_vector_store(chunks):
    return FAISS.from_texts(
        list(chunks),
        get_embeddings()
    )

st.header("📄 PDF Chatbot (Groq + Free Embeddings)")


with st.sidebar:
    st.title("Upload PDF")
    uploaded_file = st.file_uploader(
        "Upload a PDF file",
        type="pdf"
    )

st.write("👆 Upload a PDF file from the sidebar to get started!")

if uploaded_file:

    file_bytes = uploaded_file.read()

    with st.spinner("Extracting text from PDF..."):
        text = extract_pdf_text(file_bytes)

    with st.spinner("Splitting text into chunks..."):
        chunks = split_pdf_text(text)

    with st.spinner("Building vector store..."):
        vector_store = create_vector_store(tuple(chunks))

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    # Groq LLM
    llm = ChatGroq(
        model_name="llama-3.3-70b-versatile",
        temperature=0.3,
        groq_api_key=GROQ_API_KEY
    )

    prompt = ChatPromptTemplate.from_template(
        """
You are a helpful assistant.

Answer only from the provided PDF context.

If the answer is not present in the context,
say:
"I could not find that information in the PDF."

Context:
{context}

Question:
{question}
"""
    )

    def format_docs(docs):
        return "\n\n".join(
            doc.page_content
            for doc in docs
        )

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    question = st.text_input(
        "Ask a question about your PDF"
    )

    if question:

        with st.spinner("Thinking..."):

            answer = chain.invoke(question)

        st.write(answer)