import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

#Api configuaration
import os 
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(model = 'gemini-2.5-flash',
                             temperature = 0.7)

loader = PyMuPDFLoader("C:\\DocChatProject\\Prompt Engineering.pdf")
doc = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size = 500,
                                          chunk_overlap =30)

split_doc = splitter.split_documents(doc)

google_embd = GoogleGenerativeAIEmbeddings(model = "gemini-embedding-001")

vectorstore = FAISS.from_documents(documents=split_doc,
                                   embedding= google_embd)

retriever = vectorstore.as_retriever(search_type = 'similarity')

st.title("Chat with PDF")

query = st.chat_input("pass your prompt here")

system_output = (
    "You are my personal assistant to talk with PDF.\n"
    "{context}"
)


prompt = ChatPromptTemplate.from_messages(
    [('system',system_output),
     ('human',"{input}")]
)

if query:
    question_answer_chain = create_stuff_documents_chain(llm, prompt)

    rag_chain = create_retrieval_chain(retriever,question_answer_chain)

    response = rag_chain.invoke({'input': query})


    st.write("user Query :",query)

    st.write("chatbot response :",response['answer'])