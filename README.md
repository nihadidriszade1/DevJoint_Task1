# LLM Customer Support Request Analyzer

A Python app built with OpenAI API that analyzes customer support queries in real-time.

## Features
- **Structured Prompting**: Uses few-shot prompt engineering.
- **Streaming Response**: Real-time streaming chunks from OpenAI API.
- **Error Handling & Retries**: Implements exponential backoff retry via `tenacity`.
- **Output Validation**: Validates JSON responses using `Pydantic`.
- **Cost Awareness**: Tracks token consumption and estimates request costs.

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/nihadidriszade1/DevJoint_Task1.git
   cd llm-support-analyzer

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Create a .env file:**
   ```bash
   touch .env
   ```
   Add your Groq API key to the .env file:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   ```
4. **Run the application:**
   ```bash
   streamlit run main.py
   ```

**Sample Output Logs:**

--- Sorğu Analiz Edilir: 'Salam, tətbiqinizə daxil ola bilmirəm...' ---
Streaming Cavab: {"category": "Technical", "sentiment": "Negative", "urgency_score": 4, "suggested_response": "..."}

✅ Uğurla doğrulandı (Parsed Output):
{
  "category": "Technical",
  "sentiment": "Negative",
  "urgency_score": 4,
  "suggested_response": "Hörmətli müştəri, narahatlığa görə üzr istəyirik..."
}

📊 Token/Xərc Analizi:
 - Prompt Tokens: 142
 - Completion Tokens: 53
 - Total Tokens: 195
 - Təxmini Xərc: $0.000053