from groq import Groq
from src.config import GROQ_API_KEY, GROQ_MODEL

client = Groq(api_key=GROQ_API_KEY)

response = client.chat.completions.create(
    model=GROQ_MODEL,
    messages=[
        {
            "role": "user",
            "content": 'Return JSON containing {"status": "success"}'
        }
    ],
    response_format={"type": "json_object"}
)

print(response.choices[0].message.content)