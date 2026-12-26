import os
from dotenv import load_dotenv

load_dotenv()

print("NEO4J_URI:", os.getenv("NEO4J_URI"))
print("OLLAMA_URL:", os.getenv("http://localhost:11434"))