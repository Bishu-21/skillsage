import os
import torch
import requests
import json
import re
from dotenv import load_dotenv
load_dotenv()
# --- AI & LANGCHAIN IMPORTS ---
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser # <--- NEW IMPORT

# Safe import for Ollama
try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama

DB_FAISS_PATH = "vectorstore/db_faiss"

class SkillSageBackend:
    def __init__(self):
        # 1. GPU SETUP
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🚀 SkillSage Backend Initialized on: {self.device}")

        # 2. EMBEDDINGS
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": self.device}
        )

        # 3. LLM (No Callbacks)
        self.llm = ChatOllama(
            model="gemma3:4b", 
            temperature=0.2
        )

        # 4. LOAD DATABASE
        self.vector_store = None
        if os.path.exists(DB_FAISS_PATH):
            try:
                self.vector_store = FAISS.load_local(
                    DB_FAISS_PATH,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                print("✅ Knowledge Base loaded from disk.")
            except Exception as e:
                print(f"⚠️ Could not load database: {e}")

    def ingest_pdf(self, pdf_path: str) -> str:
        """Reads a PDF and adds it to the vector database."""
        try:
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()

            if not documents:
                return "⚠️ No readable text found in PDF."

            if self.vector_store is None:
                self.vector_store = FAISS.from_documents(documents, self.embeddings)
            else:
                self.vector_store.add_documents(documents)
            
            self.vector_store.save_local(DB_FAISS_PATH)
            return f"✅ Successfully processed {len(documents)} pages from PDF."
        except Exception as e:
            return f"❌ Error processing PDF: {str(e)}"

    def ingest_job_market(self, target_role: str) -> str:
        """Scans Google for real-time job requirements."""
        print(f"🔎 Scanning Google for: {target_role}...")
        
        # --- PASTE YOUR KEYS HERE ---
        GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
        GOOGLE_CX = os.getenv("GOOGLE_CX")

        if not GOOGLE_API_KEY or not GOOGLE_CX:
            return "❌ Google API keys not found. Check .env file."
        # ----------------------------

        if "PASTE_YOUR" in GOOGLE_API_KEY:
            return "❌ Error: Update backend.py with your keys!"

        query = f"{target_role} required skills roadmap 2025"
        url = "https://www.googleapis.com/customsearch/v1"
        params = {'key': GOOGLE_API_KEY, 'cx': GOOGLE_CX, 'q': query, 'num': 5}

        try:
            response = requests.get(url, params=params, timeout=5)
            data = response.json()
            
            if 'error' in data:
                return f"❌ Google Error: {data['error']['message']}"
            if 'items' not in data:
                return "⚠️ No results found."

            results = data['items']
        except Exception as e:
            return f"❌ Connection Error: {e}"

        documents = []
        print(f"✅ Found {len(results)} results. Processing...")

        for item in results:
            snippet = item.get("snippet", "").strip()
            title = item.get("title", "").strip()
            link = item.get("link", "")
            if not snippet: continue

            content = f"SOURCE: Google Search\nROLE: {target_role}\nTITLE: {title}\nURL: {link}\nDETAILS:\n{snippet}"
            doc = Document(page_content=content, metadata={"source": "google_search", "role": target_role})
            documents.append(doc)

        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(documents, self.embeddings)
        else:
            self.vector_store.add_documents(documents)
        self.vector_store.save_local(DB_FAISS_PATH)

        return f"✅ Instantly analyzed {len(documents)} market trends for '{target_role}'."

    def analyze_resume_skills(self):
        """
        Extracts skills using a strict string parser to avoid List errors.
        """
        if not self.vector_store:
            return None

        retriever = self.vector_store.as_retriever(search_kwargs={"k": 5})
        docs = retriever.invoke("My technical skills, programming languages, tools, and proficiency level")
        context = "\n".join([d.page_content for d in docs])

        template = """
        You are a Data Extraction AI. 
        Analyze the context (User's Resume) and extract the TOP 5 Technical Skills.
        Estimate a proficiency score (1-10) for each skill based on the project depth.
        
        STRICT OUTPUT FORMAT (JSON ONLY):
        {{"Skill": ["Skill1", "Skill2", "Skill3", "Skill4", "Skill5"], "Score": [8, 6, 9, 7, 5]}}

        DO NOT add any markdown, explanation, or extra text. ONLY the JSON string.
        
        CONTEXT:
        {context}
        
        JSON OUTPUT:
        """
        prompt = PromptTemplate(template=template, input_variables=["context"])
        
        # --- THE FIX: ADD StrOutputParser() ---
        # This ensures 'response_msg' is ALWAYS a string, never a list.
        chain = prompt | self.llm | StrOutputParser()
        
        try:
            response_msg = chain.invoke({"context": context})
            
            # Now .replace() is safe because response_msg is guaranteed to be a string
            clean_json = response_msg.replace("```json", "").replace("```", "").strip()
            data = json.loads(clean_json)
            return data
        except Exception as e:
            print(f"Error parsing skill data: {e}")
            return {"Skill": ["Error Extracting"], "Score": [0]}

    def get_response(self, user_query: str, user_profile: str):
        """Generates the Chat Response (STREAMLIT SAFE)."""

        if not self.vector_store:
            yield "⚠️ Please upload a PDF or scan the market first."
            return

        # 1. Retrieve context
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})
        relevant_docs = retriever.invoke(user_query)
        context_text = "\n\n".join(doc.page_content for doc in relevant_docs)

        # 2. Prompt
        template = """
        You are SkillSage, an AI Career Mentor.

        CONTEXT:
        {context}

        USER PROFILE:
        {user_profile}

        QUESTION:
        {user_query}

        INSTRUCTIONS:
        - Answer strictly from context
        - Be realistic and encouraging
        - Give actionable steps
        - Keep it concise

        ANSWER:
        """

        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "user_profile", "user_query"]
        )

        # 🔥 THE KEY FIX:
        # Convert model output → pure string stream
        chain = prompt | self.llm | StrOutputParser()

        # 3. Stream strings (Streamlit-compatible)
        for chunk in chain.stream({
            "context": context_text,
            "user_profile": user_profile,
            "user_query": user_query
        }):
            yield chunk
