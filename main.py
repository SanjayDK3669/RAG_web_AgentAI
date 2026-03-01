from fastapi import FastAPI

app = FastAPI(name = "langgraph-ai-agent")

@app.get("/")
async def root():
    return {"message": "APi key running"}

@app.get("/health")
async def health_check():
    return {"status": "ok"}


def main():
    print("Hello from rag-agent!")


if __name__ == "__main__":
    main()
