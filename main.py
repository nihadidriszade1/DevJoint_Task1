import os
import json
import logging
import streamlit as st
from dotenv import load_dotenv
from groq import Groq, GroqError, RateLimitError, APIConnectionError
from pydantic import BaseModel, Field, ValidationError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# .env faylından açarın oxunması (Checkpoint 1)
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("⚠️ GROQ_API_KEY tapılmadı! Zəhmət olmasa `.env` faylını yoxlayın.")
    st.stop()

client = Groq(api_key=api_key)

# Pydantic ilə JSON Doğrulanması (Checkpoint 5)
class SupportAnalysis(BaseModel):
    category: str = Field(description="Category: Technical, Billing, General, or Refund")
    sentiment: str = Field(description="Sentiment: Positive, Neutral, or Negative")
    urgency_score: int = Field(description="Urgency scale 1 to 5")
    suggested_response: str = Field(description="Helpful and polite answer for the customer")


SYSTEM_PROMPT = """
You are a human-like, helpful, and empathetic customer support agent.
Analyze the customer's request and respond naturally in the SAME language they used (e.g. Azerbaijani, English, Turkish).

Response Guidelines for `suggested_response`:
1. Sound empathetic, direct, and helpful — avoid cold, repetitive robotic phrases like "Salam, üzgünük ki...".
2. Provide practical, clear troubleshooting steps right away (e.g. check Spam/Junk folder, verify email spelling, wait 5 minutes, or contact tech team).
3. Keep the tone warm, professional, and concise.

You MUST output ONLY a valid JSON object matching this schema:
{
  "category": "Technical" | "Billing" | "General" | "Refund",
  "sentiment": "Positive" | "Neutral" | "Negative",
  "urgency_score": 1-5,
  "suggested_response": "Natural, helpful, step-by-step response to user"
}

Examples:
User: "Salam, tətbiqinizə daxil ola bilmirəm. Parolu sıfırlamaq istəyəndə e-poçt gəlmir."
JSON: {
  "category": "Technical",
  "sentiment": "Negative",
  "urgency_score": 4,
  "suggested_response": "Salam! Bəzən sıfırlama məktubları \"Spam\" və ya \"Junk\" qovluğuna düşə bilir, xahiş edirəm ilk növbədə oraya baxasınız. Əgər kod yenə də gəlmirsə, daxil etdiyiniz e-poçt ünvanının düzgünlüyündən əmin olun və 2-3 dəqiqə gözləyib yenidən cəhd edin. Problem davam edərsə, hesabınıza bağlı e-poçtu bura yazın, texniki komandamız dərhal yoxlasın."
}
"""

# Retry Mexanizmi (Checkpoint 4)
@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError))
)
def call_groq_stream(messages_payload):
    try:
        return client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages_payload,
            temperature=0.2,
            stream=True,
            response_format={"type": "json_object"}
        )
    except GroqError as e:
        logger.error(f"Groq API Error: {e}")
        raise e


# --- STREAMLIT UI ---
st.set_page_config(page_title="AI Dəstək Çatbotu", page_icon="🤖", layout="wide")

st.title("🤖 Müştəri Dəstək AI Çatbotu")
st.caption("Llama 3.3 (Groq API) vasitəsilə işləyən real-vaxt analitikalı çatbot")

# Yan Paneldə Analitika və Metrikalar
st.sidebar.header("📊 Analitika və Metrikalar")
sidebar_placeholder = st.sidebar.empty()

# Çat Tarixçəsinin Yaddaşda Saxlanması (Session State)
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Salam! Sizə necə kömək edə bilərəm?"}
    ]

# Əvvəlki mesajların göstərilməsi
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# İstifadəçi Mesaj Yazdıqda
if user_input := st.chat_input("Mesajınızı bura yazın..."):
    # 1. İstifadəçi mesajını ekrana çıxarırıq
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # 2. LLM üçün sorğunun hazırlanması
    payload = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Customer input: {user_input}"}
    ]

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_raw_response = ""

        try:
            # Streaming rejimində cavabın alınması (Checkpoint 3)
            stream = call_groq_stream(payload)
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    full_raw_response += content
                    # Hələlik ekranda xammal gələn mətni streaming kimi göstəririk
                    response_placeholder.markdown(full_raw_response + "▌")

            # 3. Validation və JSON Təmizlənməsi (Checkpoint 5)
            cleaned_text = full_raw_response.strip()
            if "```json" in cleaned_text:
                cleaned_text = cleaned_text.split("```json")[1].split("```")[0].strip()
            elif "```" in cleaned_text:
                cleaned_text = cleaned_text.split("```")[1].strip()

            parsed_json = json.loads(cleaned_text)
            validated_data = SupportAnalysis(**parsed_json)

            # Çatbot cavabını JSON içindəki "suggested_response" ilə yeniləyirik
            bot_reply = validated_data.suggested_response
            response_placeholder.markdown(bot_reply)
            st.session_state.messages.append({"role": "assistant", "content": bot_reply})

            # 4. Token və Xərc Analizinin Yan Paneldə Göstərilməsi (Checkpoint 6)
            approx_input_tokens = len(SYSTEM_PROMPT + user_input) // 4
            approx_output_tokens = len(full_raw_response) // 4
            total_tokens = approx_input_tokens + approx_output_tokens

            sidebar_placeholder.markdown(f"""
            ### 🔍 Son Sorğunun Analizi

            - **Kateqoriya:** `{validated_data.category}`
            - **Hiss/Sentiment:** `{validated_data.sentiment}`
            - **Təcililik (1-5):** `{validated_data.urgency_score}`

            ---
            ### 📈 Token İstifadəsi (Təxmini)
            - **Input Tokens:** `{approx_input_tokens}`
            - **Output Tokens:** `{approx_output_tokens}`
            - **Ümumi Token:** `{total_tokens}`
            - **Təxmini Xərc:** `$0.00 (Groq Free Tier)`
            """)

        except json.JSONDecodeError:
            st.error("❌ Xəta: Model cavabı düzgün JSON formatında qaytarmadı.")
        except ValidationError as e:
            st.error(f"❌ Xəta: JSON Pydantic sxeminə uyğun gəlmədi: {e}")
        except Exception as e:
            st.error(f"❌ Nəzərdə tutulmayan xəta: {e}")