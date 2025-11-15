import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA

DATA_DIR = "data"
VSTORE_DIR = "vstore"
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def load_documents():
    loader = DirectoryLoader(DATA_DIR, glob="**/*.{txt,md}")
    docs = loader.load()
    return docs

def build_index():
    docs = load_documents()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    emb = SentenceTransformerEmbeddings(model_name=EMB_MODEL)
    store = FAISS.from_documents(chunks, emb)
    os.makedirs(VSTORE_DIR, exist_ok=True)
    store.save_local(VSTORE_DIR)
    return store

def load_index():
    emb = SentenceTransformerEmbeddings(model_name=EMB_MODEL)
    return FAISS.load_local(VSTORE_DIR, emb)

def answer_query(query):
    store = load_index()
    retriever = store.as_retriever(search_kwargs={"k": 4})
    llm = ChatGroq(model="mixtral-8x7b-32768")
    qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True)
    return qa({"query": query})
