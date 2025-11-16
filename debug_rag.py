import sys
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM  # Correct import
from langchain_core.prompts import PromptTemplate

# Define the prompt template
prompt_template_str = """
Use the following context to answer the question.
If the answer is not in the context, say "I don't know".
Be Strict ,Don't go beyond the Context .
Context:
{context}

Question: {question}

Answer:
"""

# The list of test questions you provided
test_questions = [
    # --- Direct questions ---
    "What is the real remedy?",
    "What is the real enemy?",
    "What is the problem of caste?",
    
    # --- Specific detail questions ---
    "What is the work of social reform like?",
    "What does the gardener do?",
    "What must people stop believing in?",
    "What must one take a stand against?",
    
    # --- Inferential questions ---
    "Why can't people get rid of caste?",
    "How do you get rid of caste?",
    "What choice must be made about the shastras?",
    "What are the shastras considered?",
    
    # --- Analogy question ---
    "What is the problem with only pruning leaves and branches?",
    
    # --- Out-of-scope questions (to test retrieval failure) ---
    "Who wrote this speech?",
    "What is the date of this speech?",
    "What is the Captial of India?",
    "Who is DR Babasaheb Ambedkar ?What caste does he belong ?",
    "How LLM is trained?"
]

def run_test_harness():
    """
    Sets up the RAG pipeline once, then runs all test questions through it.
    """
    print("===== STARTING RAG TEST HARNESS =====")

    # --- 1. Setup Phase (Runs Once) ---
    print("\n[SETUP] Loading speech.txt...")
    try:
        loader = TextLoader("speech.txt")
        documents = loader.load()
    except FileNotFoundError:
        print("\n\nError: speech.txt not found.")
        print("Please make sure the 'speech.txt' file is in the same directory.")
        sys.exit(1)

    print("[SETUP] Splitting text into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    print(f"[SETUP] Created {len(chunks)} chunks.")

    print("[SETUP] Initializing HuggingFace embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("[SETUP] Creating Chroma vector store...")
    vectorstore = Chroma.from_documents(chunks, embeddings)

    print("[SETUP] Setting up retriever (default k=4)...")
    retriever = vectorstore.as_retriever()

    print("[SETUP] Setting up Ollama LLM with Mistral...")
    try:
        llm = OllamaLLM(model="mistral")
        # Do a quick test invoke to make sure Ollama is running
        llm.invoke("Hello")
    except Exception as e:
        print(f"\n\nError connecting to Ollama: {e}")
        print("Please ensure Ollama is running and you have pulled the 'mistral' model.")
        sys.exit(1)
        
    print("[SETUP] Creating prompt template...")
    prompt = PromptTemplate(
        template=prompt_template_str,
        input_variables=["context", "question"],
    )

    print("✅ RAG Pipeline Setup Complete.\n")
    print("==================================")
    print("       STARTING BATCH TEST")
    print("==================================")

    # --- 2. Test Phase (Loops through all questions) ---
    for i, question in enumerate(test_questions):
        print(f"\n\n--- TEST {i+1} / {len(test_questions)} ---")
        print(f"Question: {question}")

        # A. Retrieve context
        retrieved_chunks = retriever.invoke(question)
        context_string = "\n\n".join([chunk.page_content for chunk in retrieved_chunks])
        
        # B. Format the prompt
        prompt_with_context = prompt.format(
            context=context_string, 
            question=question
        )
        
        # C. Generate the answer
        print("...Thinking...")
        response = llm.invoke(prompt_with_context)
        
        print("\n>>> FINAL ANSWER:")
        print(response.strip())
        print("="*60)

    print("\n\n===== BATCH TEST COMPLETE =====")


if __name__ == "__main__":
    run_test_harness()