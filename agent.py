import asyncio
import logging
from dotenv import load_dotenv

from livekit.agents import AutoSubscribe, JobContext, WorkerOptions, cli, llm
from livekit.agents.voice_assistant import VoiceAssistant
from livekit.plugins import openai, silero
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

# Load environment variables (API Keys)
load_dotenv()

# Configure logging for professional observability in terminal
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("Voice-AI-Agent")

# --- Initialize RAG (Vector Database) ---
try:
    # We use the same embedding model used in build_db.py for compatibility
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
    logger.info("[SUCCESS] ChromaDB Vector database connected successfully.")
except Exception as e:
    logger.error(f"[ERROR] Failed to load vector database: {e}")
    vector_db = None

def retrieve_bank_data(query: str) -> str:
    """
    Queries the local Vector DB to find relevant context for the user's question.
    """
    if vector_db is None:
        return "Տվյալների բազան այս պահին անհասանելի է:"
    
    # Retrieve top 3 most relevant document chunks based on user speech
    docs = vector_db.similarity_search(query, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])
    return context

async def entrypoint(ctx: JobContext):
    """
    Main entry point for the LiveKit Voice Agent.
    Handles connection, AI setup, and event routing.
    """
    logger.info(f"Agent joining room: {ctx.room.name}")

    # --- Step 1: Strict System Prompts (Guardrails) ---
    # Written in Armenian to ensure native-level processing by the LLM
    system_prompt = (
        "Դուք հանդիսանում եք պրոֆեսիոնալ Ձայնային ԱԲ աջակցման ագենտ հայկական բանկերի համար "
        "(Ամերիաբանկ, Ամիօ Բանկ, Ֆասթ Բանկ)։\n\n"
        "ԽՍՏԱԳՈՒՅՆ ԿԱՆՈՆՆԵՐ.\n"
        "1. ԼԵԶՈՒ. Խոսեք բացառապես հայերեն:\n"
        "2. ՇՐՋԱՆԱԿ. Պատասխանեք միայն վարկերին, ավանդներին և մասնաճյուղերի տեղակայմանը վերաբերող հարցերին:\n"
        "3. ՄԵՐԺՈՒՄ. Եթե օգտատերը հարցնում է այլ բան (քարտեր, փոխարժեք, կլիմա և այլն), "
        "քաղաքավարի մերժեք և հիշեցրեք, որ սպասարկում եք միայն վարկերը, ավանդները և մասնաճյուղերը:\n"
        "4. ՏՎՅԱԼՆԵՐԻ ԱՂԲՅՈՒՐ. Պատասխանեք ՄԻԱՅՆ տրամադրված տեղեկատվության (Context) հիման վրա: "
        "Եթե տեղեկությունը չկա, մի հորինեք, պարզապես ասեք, որ չեք տիրապետում այդ տվյալին:\n"
        "5. ՈՃ. Եղեք հակիրճ (պատասխանները պահեք կարճ ձայնային խոսակցության համար), պարզ և բարեհամբույր:"
    )

    initial_ctx = llm.ChatContext().append(role="system", text=system_prompt)

    # --- Step 2: Connect to Room (Audio Only) ---
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    # --- Step 3: Initialize AI Models ---
    # We use best-in-class OpenAI models for low latency and high accuracy in Armenian
    assistant = VoiceAssistant(
        vad=silero.VAD.load(),               # Voice Activity Detection
        stt=openai.STT(model="whisper-1"),   # Speech-to-Text (Highly accurate for Armenian)
        llm=openai.LLM(model="gpt-4o"),      # Language Model (Best reasoning and Armenian generation)
        tts=openai.TTS(model="tts-1", voice="nova"), # Text-to-Speech ('nova' sounds very professional)
        chat_context=initial_ctx,
    )

    # --- Step 4: Intercept Speech for Real-Time RAG ---
    @assistant.on("user_speech_committed")
    def on_user_speech(msg: llm.ChatMessage):
        """
        Triggered the moment the user finishes speaking.
        We fetch the relevant RAG data and inject it before the LLM generates a response.
        """
        user_text = msg.content
        logger.info(f"[USER] {user_text}")

        # Retrieve relevant data from Vector DB
        context_data = retrieve_bank_data(user_text)
        logger.info(f"[RAG] Injected {len(context_data)} characters of context.")

        # Dynamically append the retrieved context as a system message
        assistant.chat_context.append(
            role="system",
            text=(
                f"ՕԳՏԱԳՈՐԾԵՔ ԱՅՍ ՏՎՅԱԼՆԵՐԸ ՊԱՏԱՍԽԱՆԵԼՈՒ ՀԱՄԱՐ:\n"
                f"----------------------------------------\n"
                f"{context_data}\n"
                f"----------------------------------------\n"
                f"Հիշեք ձեր սահմանափակումները: Պատասխանեք միայն վերևում նշված տվյալներով:"
            )
        )

    # --- Step 5: Start Assistant and Greet ---
    assistant.start(ctx.room)
    
    await asyncio.sleep(1) # Small buffer to ensure audio connection
    await assistant.say(
        "Բարև ձեզ։ Ես հայկական բանկերի աջակցման կենտրոնի ձայնային օգնականն եմ։ "
        "Ինչո՞վ կարող եմ ձեզ օգնել վարկերի, ավանդների կամ մասնաճյուղերի վերաբերյալ։", 
        allow_interruptions=True
    )

if __name__ == "__main__":
    # Run the LiveKit worker node
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))