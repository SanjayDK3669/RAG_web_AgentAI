import os
from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY= os.getenv("PINECONE_API_KEY")
PINECONE_ENVIRONMENT="us-east-1"
PINECONE_INDEX_NAME="rag-agent-index"

GROQ_API_KEY=os.getenv("GROQ_API_KEY")

TAVILY_API_KEY=os.getenv("TAVILY_API_KEY")

DOC_SOURCE_DIR="data"
EMBED_MODEL="sentence-transformers/all-MiniLM-L6-v2"