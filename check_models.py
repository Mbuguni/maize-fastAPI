import google.generativeai as genai

genai.configure(api_key="AIzaSyAiV-bYDA7rWLgbvcuxe1L8NuLguCk-5Mc")
for m in genai.list_models():
    print(m.name)