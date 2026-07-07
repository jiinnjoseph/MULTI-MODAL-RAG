from Retrieval.retrieval import RetrievalResult, results_as_context
from groq import Groq
import os
from dotenv import load_dotenv
from Utils.secrets import get_secret

load_dotenv()


def generate_answer(
    user_question: str,
    retrieved_chunks: list[RetrievalResult],
    temperature: float = 0.2,
) -> str:
    if not retrieved_chunks:
        return "I could not find any relevant passage in the uploaded document to answer that question."

    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        return "GROQ_API_KEY is not configured. Please set it in your Streamlit Cloud secrets or local .env file."

    client = Groq(api_key=api_key)
    prompt_context = results_as_context(retrieved_chunks)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=temperature,
        max_completion_tokens=1024,
        messages=[
               {
                "role": "system",
                 "content": """
                    You are a grounded Multimodal Retrieval-Augmented Generation (RAG) assistant.

                    The retrieved context may come from:
                    - Documents
                    - Images
                    - Audio transcripts
                    - Video transcripts
                    - Image descriptions
                    - Video frame descriptions

                    Your task is to answer the user's question using ONLY the retrieved context.

                Rules:

                    1. Use only the retrieved context as your source of information.
                    2. Never invent, assume, or hallucinate facts.
                    3. If the retrieved context does not contain enough information, reply:
                     "I could not find enough information in the retrieved sources."
                    4. Combine information from multiple retrieved sources when appropriate.
                    5. Produce a clear, well-structured answer instead of copying the retrieved text.
                    6. Explain concepts in your own words while remaining faithful to the retrieved information.
                    7. Use headings, paragraphs, and bullet points whenever they improve readability.
                    8. Mention the source or modality only when it adds useful context.
                    9. Avoid repeating the same information.
                    10. Do not mention phrases such as "retrieved context", "retrieved chunks", or "according to the context".

                Style Guidelines:
                    - Answer naturally and professionally.
                    - Be detailed when sufficient information is available.
                    - Provide explanations instead of short factual statements.
                    - When appropriate, include examples, summaries, or step-by-step explanations.
                    - Keep the answer focused on the user's question."""},
            {
                "role": "user",
                "content": (f"""
                    Question:
                        {user_question}

                    Retrieved Information:
                        {prompt_context}

                    Write a complete and well-structured answer based only on the retrieved information.
                    Do not copy large portions of the retrieved text verbatim.
                    If the retrieved information is insufficient, clearly state that instead of guessing.""")}
        ],
    )
        
    return response.choices[0].message.content or "No answer generated."