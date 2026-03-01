import os
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import PINECONE_API_KEY, EMBED_MODEL, PINECONE_INDEX_NAME

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

# initialize pinecone client
pc = Pinecone(api_key = PINECONE_API_KEY)

embeddings = HuggingFaceEmbeddings(model_name =EMBED_MODEL)

# Retriever function
def get_retriever():
    """ Initilazes and return the Pinecone vectorstore retriever"""
    #Ensure the index exists, or create if not
    if PINECONE_INDEX_NAME not in pc.list_indexes().names():
        print("Creating new index")
        pc.create_index(
            name = PINECONE_INDEX_NAME,
            dimension = 384,
            metrics = "cosine",
            spec = ServerlessSpec(cloud='aws', region="us-east-1")
        )
        print("Created Pinecone index")
        
    vectorstore = PineconeVectorStore(index_name = PINECONE_INDEX_NAME, embedding=embeddings)
    
    return vectorstore.as_retriever()
    


# upload document to vectorstore
def add_document_to_vectorstore(text_content: str):
    """ 
    Adds a single text document to the Pinecone vector store.
    Splits the text into chunks before embedding and upserting
    """
    if not text_content:
        raise ValueError("Document content cannot be empty.")
    
    text_splitter = RecursiveCharacterTextSplitter(
         chunk_size = 1000,
         chunk_overlap=200,
         add_start_index=True
    )
    
    documents = text_splitter.create_documents([text_content])
    
    print("Splitting document into chunk for indexing...")
    
    # Get vectorStore instance to add document.
    vectostore = PineconeVectorStore(index_name= PINECONE_INDEX_NAME, embedding=embeddings)
    
    vectostore.add_documents(documents)
    print("Successfully added chunks to pinecone vectorStore.")
    