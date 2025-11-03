from fastapi import FastAPI, Query
from transformers import MarianMTModel, MarianTokenizer, pipeline
import torch

app = FastAPI()

# Load MarianMT for Kinyarwanda → English translation
translation_model_name = "Helsinki-NLP/opus-mt-rw-en"
translation_tokenizer = MarianTokenizer.from_pretrained(translation_model_name)
translation_model = MarianMTModel.from_pretrained(translation_model_name)

# Load distilgpt2 for reasoning
reasoning_pipeline = pipeline("text-generation", model="distilgpt2", device=0 if torch.cuda.is_available() else -1)

@app.get("/")
def root():
    return {"message": "Mbaza AI backend is running."}

@app.get("/translate")
def translate(text: str = Query(..., description="Kinyarwanda text to translate")):
    inputs = translation_tokenizer(text, return_tensors="pt", truncation=True)
    translated = translation_model.generate(**inputs)
    output = translation_tokenizer.decode(translated[0], skip_special_tokens=True)
    return {"translated": output}

@app.get("/reason")
def reason(text: str = Query(..., description="Prompt for reasoning")):
    result = reasoning_pipeline(text, max_length=100, num_return_sequences=1)[0]["generated_text"]
    return {"response": result}
