from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()  # reads GEMINI_API_KEY
r = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Say hello in one sentence.",
)
print(r.text)
print(r.usage_metadata.prompt_token_count, r.usage_metadata.candidates_token_count)
    