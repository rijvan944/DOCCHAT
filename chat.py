import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

import os
from dotenv import load_dotenv
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7
)

loader = PyMuPDFLoader("C:\\DocChatProject\\Prompt Engineering.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=30
)

split_docs = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(
    documents=split_docs,
    embedding=embeddings
)

retriever = vectorstore.as_retriever(search_type="similarity")

st.title("Chat with PDF")

query = st.chat_input("Pass your prompt here")

system_output = (
    "You are my personal assistant to talk with PDF.\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_output),
    ("human", "{input}")
])

if query:
    qa_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, qa_chain)

    response = rag_chain.invoke({"input": query})

    st.write("User Query:", query)
    st.write("Chatbot Response:", response["answer"])
