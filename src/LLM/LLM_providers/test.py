from src.LLM.LLM_providers.gemini_provider import GeminiProvider

gemy = GeminiProvider()

response = gemy.generateText("My name is Aya")
response2 = gemy.embed("aya")
print(response)
print("------------------------")
print(response2)
