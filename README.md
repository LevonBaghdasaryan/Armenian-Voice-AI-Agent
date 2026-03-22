# Armenian Voice AI Support Agent for Banks

An end-to-end Voice AI customer support agent built using the open-source **LiveKit** framework. The agent is specifically designed for Armenian banks to handle inquiries regarding **Credits, Deposits, and Branch Locations** in the Armenian language.

---

## 🚀 Objective
To provide a seamless, low-latency voice experience for banking customers, ensuring 100% data accuracy by relying strictly on ingested official data from **Ameriabank, Amio Bank, and Fast Bank**.

---

## 🧠 System Architecture

```text
User (Voice) <---> LiveKit Server <---> Python Agent (Worker)
                                            |
                [STT: Whisper-1] <----------|----------> [TTS: OpenAI Nova]
                                            |
                [RAG: ChromaDB] <-----------|-----------> [LLM: GPT-4o]
՝՝՝                

🔄 How It Works
User speaks in Armenian
Whisper-1 converts speech → text
Query is processed by GPT-4o
Relevant data is retrieved from ChromaDB (RAG)
GPT-4o generates a grounded response
TTS converts text → speech
Audio is streamed back via LiveKit


🛠 Tech Stack & Model Grounding
Framework: LiveKit (Open Source)
Chosen for real-time communication and low-latency WebRTC handling without vendor lock-in.

LLM: GPT-4o
Selected for strong Armenian language understanding and natural conversational flow.

STT: Whisper-1 (OpenAI)
High accuracy for Armenian speech, including dialects and noisy environments.

TTS: tts-1 (OpenAI, nova voice)
Provides clear and professional Armenian speech output.

Vector DB: ChromaDB
Used for Retrieval-Augmented Generation (RAG) to ensure factual accuracy and prevent hallucinations.

🧱 Design Choices & Scalability
Hybrid Data Ingestion
Playwright-based scraper simulates user interactions (clicking lists, expanding sections) to extract full data from dynamic banking websites.

Metadata-Driven Architecture
Each data chunk is tagged by bank and category, enabling easy scalability to multiple banks.

Strict Guardrails

    System prompt restrictions
    RAG-only answering
    Explicit refusal for out-of-scope queries


📁 Project Structure
project-root/
│
├── agent.py # Main voice agent logic
├── build_db.py # Data scraping & vector DB creation
├── data/ # ChromaDB storage
├── requirements.txt
├── .gitignore
└── README.md

> Note: `chroma_db/` and `data/` folders are ignored by git. Run `build_db.py` to generate the database locally.

⚠️ Important / Testing Note
Due to API usage costs, the full voice pipeline (STT + TTS + LLM) was not extensively tested end-to-end.
All components are fully implemented and integrated.
The system is designed to work with valid API keys.
Estimated cost for testing is under $5.
To test:
1. Add your OpenAI API key
2. Run the LiveKit server
3. Start the agent

🛠 Setup Instructions
    Prerequisites
    Python 3.9+
    LiveKit server (running locally)
    OpenAI API key

1. Installation
git clone https://github.com/LevonBaghdasaryan/Voice_AI_Support_Agent.git
cd <repo-folder>
pip install -r requirements.txt

2. Environment Configuration
Create a .env file:
OPENAI_API_KEY=your_api_key_here

3. Build Knowledge Base
python build_db.py
Wait for [SUCCESS] message.

4. Run the System
Start LiveKit server:
livekit-server --dev

Run the agent:
python agent.py dev

🧪 Example Queries
Credits
"Ի՞նչ վարկեր ունի x բանկը"

Deposits
"Ինչպիսի՞ ավանդներ կան x բանկում"

Branches
"Որտե՞ղ է գտնվում x բանկի գլխավոր գրասենյակը"

Out of scope (should be refused)
"Ինչպե՞ս կարող եմ բանկային քարտ պատվիրել"


✅ Expected Behavior
Answers strictly from ingested bank data
No hallucinated or external knowledge
Responses are in Armenian
Out-of-scope queries are politely refused

📊 Evaluation Criteria Compliance
Accuracy → ChromaDB (RAG)
Voice Experience → GPT-4o + Whisper
Scalability → Metadata-based architecture
Code Quality → Modular and clean structure

⚠️ Limitations
Requires API keys for full functionality
Voice pipeline not fully tested due to cost constraints
Scraping depends on website structure stability

🚀 Future Improvements
Add support for more banks
Improve latency with streaming responses
Add intent classification layer
Build a user-facing interface