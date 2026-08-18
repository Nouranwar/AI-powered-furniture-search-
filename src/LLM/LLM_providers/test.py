from src.LLM.LLM_providers.gemini_provider import GeminiProvider

gemy = GeminiProvider(api_key="AQ.Ab8RN6LVg_7qj2QWif-JlRclmmnV6x9EODm7N9yLn402CQylqw")
response = gemy.generateText("Hello I am aya")

print(response)