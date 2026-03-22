import os
import asyncio
import nest_asyncio
from bs4 import BeautifulSoup
from playwright.async_api import async_playwright
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

# Apply nest_asyncio to allow Playwright to run within existing event loops
nest_asyncio.apply()

# Load environment variables (API Keys)
load_dotenv()

# Configuration Constants
DATA_PATH = "data"
CHROMA_PATH = "chroma_db"

# Target Data Sources (Banks and Categories) - Strictly limited to Loans, Deposits, and Branches
WEB_SOURCES =[
    # Fast Bank Sources
    {"url": "https://fastbank.am/hy/individual/loans", "bank": "Fast Bank", "category": "Loans"},
    {"url": "https://fastbank.am/hy/individual/deposits", "bank": "Fast Bank", "category": "Deposits"},
    {"url": "https://fastbank.am/hy/branches", "bank": "Fast Bank", "category": "Branches"},
    
    # Amio Bank Sources
    {"url": "https://amiobank.am/loans/consumer-loans", "bank": "Amio Bank", "category": "Loans"},
    {"url": "https://amiobank.am/loans/mortgage-loans", "bank": "Amio Bank", "category": "Loans"},
    {"url": "https://amiobank.am/loans/car-loans", "bank": "Amio Bank", "category": "Loans"},
    {"url": "https://amiobank.am/loans/refinancing", "bank": "Amio Bank", "category": "Loans"},
    {"url": "https://amiobank.am/offices", "bank": "Amio Bank", "category": "Branches"},
    
    # Ameriabank Sources
    {"url": "https://ameriabank.am/loans/consumer-loans", "bank": "Ameriabank", "category": "Loans"},
    {"url": "https://ameriabank.am/loans/secured-loans", "bank": "Ameriabank", "category": "Loans"},
    {"url": "https://ameriabank.am/personal/loans/mortgage-loans", "bank": "Ameriabank", "category": "Loans"},
    {"url": "https://ameriabank.am/personal/loans/car-loans", "bank": "Ameriabank", "category": "Loans"},
    {"url": "https://ameriabank.am/personal/saving/deposits/see-all", "bank": "Ameriabank", "category": "Deposits"},
    {"url": "https://ameriabank.am/service-network", "bank": "Ameriabank", "category": "Branches"}
]

async def block_heavy_resources(route):
    """
    Blocks images, media, and fonts from loading to significantly speed up scraping.
    """
    if route.request.resource_type in ("image", "media", "font"):
        await route.abort()
    else:
        await route.continue_()

async def fast_auto_scroll(page):
    """
    Rapidly scrolls the page to trigger any lazy-loaded dynamic content.
    """
    await page.evaluate("""
        await new Promise((resolve) => {
            let totalHeight = 0;
            let distance = 800; // Large steps for fast scrolling
            let timer = setInterval(() => {
                let scrollHeight = document.body.scrollHeight;
                window.scrollBy(0, distance);
                totalHeight += distance;
                if(totalHeight >= scrollHeight){
                    clearInterval(timer);
                    resolve();
                }
            }, 50); // Short intervals
        });
    """)

async def process_single_page(context, source):
    """
    Handles the scraping logic for a single page asynchronously.
    Executes specific JS interactions for dynamic branch locations.
    """
    url = source['url']
    page = await context.new_page()
    
    # Intercept network requests to block heavy resources
    await page.route("**/*", block_heavy_resources)
    
    try:
        # wait_until="domcontentloaded" is much faster than "networkidle"
        await page.goto(url, wait_until="domcontentloaded", timeout=45000)

        # --- Custom Interaction: Fast Bank Branches ---
        if "fastbank.am" in url and "branches" in url:
            await page.evaluate("""
                document.querySelectorAll('.Branch_item__cIUIg').forEach(btn => {
                    if(!btn.classList.contains('Branch_opened__Tvchu')) btn.click();
                });
            """)
            await page.wait_for_timeout(1000) # Wait for UI to expand

        # --- Custom Interaction: Ameriabank Branches ---
        elif "ameriabank.am" in url and "service-network" in url:
            try:
                list_btn = page.locator("text=Ցուցակ").first
                await list_btn.click(timeout=2000)
                await page.wait_for_timeout(1000) # Wait for list rendering
            except:
                pass # Button might not exist or already be active

        # Trigger lazy loading
        await fast_auto_scroll(page)

        # Remove irrelevant HTML nodes (headers, footers, scripts, SVG icons)
        await page.evaluate("""
            document.querySelectorAll('header, footer, nav, .menu, .sidebar, script, style, noscript, img, svg').forEach(el => el.remove());
        """)

        # Extract and clean the remaining text using BeautifulSoup
        html_content = await page.content()
        soup = BeautifulSoup(html_content, "html.parser")
        clean_text = soup.get_text(separator="\n", strip=True)

        doc = Document(
            page_content=clean_text,
            metadata={
                "source": url,
                "bank": source["bank"],
                "category": source["category"],
                "source_type": "Website"
            }
        )
        print(f"  [OK] Successfully processed: {source['bank']} - {source['category']}")
        await page.close()
        return doc

    except Exception as e:
        print(f"  [!] Failed to process {url}: {e}")
        await page.close()
        return None

async def custom_web_scraper_concurrent():
    """
    Concurrent web scraper using Playwright. 
    Processes all URLs simultaneously for maximum efficiency.
    """
    print("\n[*] Starting HIGH-SPEED Concurrent Web Scraping...")
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        
        # Dispatch all pages concurrently
        tasks =[process_single_page(context, source) for source in WEB_SOURCES]
        
        # Wait for all tasks to complete
        results = await asyncio.gather(*tasks)
        
        await browser.close()
        
        # Filter out failed scrapes (None values)
        scraped_documents = [doc for doc in results if doc is not None]
        return scraped_documents

def generate_data_store():
    """
    Main ingestion pipeline:
    1. Reads PDFs.
    2. Scrapes Web Sources concurrently.
    3. Chunks the documents.
    4. Builds the ChromaDB Vector Store.
    """
    all_documents =[]

    # --- Step 1: Processing Local PDF Files ---
    print(f"\n[*] Starting PDF ingestion from directory: '{DATA_PATH}'")
    if os.path.exists(DATA_PATH):
        for filename in os.listdir(DATA_PATH):
            if filename.endswith(".pdf"):
                try:
                    loader = PyPDFLoader(os.path.join(DATA_PATH, filename))
                    docs = loader.load()
                    for doc in docs:
                        # Append necessary metadata to track origin
                        doc.metadata.update({"bank": "Amio Bank", "category": "Deposits", "source_type": "PDF"})
                    all_documents.extend(docs)
                    print(f"  [+] Ingested PDF: {filename}")
                except Exception as e:
                    print(f"  [!] Error reading PDF {filename}: {e}")
    else:
        print(f"  [!] Directory '{DATA_PATH}' not found. Skipping local files.")

    # --- Step 2: High-Speed Web Scraping ---
    web_docs = asyncio.run(custom_web_scraper_concurrent())
    all_documents.extend(web_docs)

    print(f"\n[OK] Data collection complete. Total raw documents: {len(all_documents)}")

    # --- Step 3: Document Chunking ---
    print("[*] Splitting documents into manageable chunks for LLM Context...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = text_splitter.split_documents(all_documents)
    print(f"[OK] Total chunks generated: {len(chunks)}")
    
    # --- Step 4: Vector Database Construction (ChromaDB) ---
    print("[*] Building Vector Store (ChromaDB) with OpenAI Embeddings...")
    try:
        # Utilize text-embedding-3-small for optimal cost/performance ratio
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        Chroma.from_documents(
            documents=chunks, 
            embedding=embeddings, 
            persist_directory=CHROMA_PATH
        )
        print(f"\n[SUCCESS] Vector database successfully created at '{CHROMA_PATH}'.")
        print("[SUCCESS] The AI Agent is now ready to use this knowledge base.")
    except Exception as e:
        print(f"\n[ERROR] Failed to build vector database: {e}")

if __name__ == "__main__":
    generate_data_store()