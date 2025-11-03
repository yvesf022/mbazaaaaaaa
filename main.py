from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def root():
    return {"message": "Mbaza AI minimal backend is running."}
