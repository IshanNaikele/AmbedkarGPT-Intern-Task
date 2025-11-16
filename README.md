# AmbedkarGPT-Intern-Task

A command-line Question & Answer system built with LangChain that uses Retrieval-Augmented Generation (RAG) to answer questions based on Dr. B.R. Ambedkar's "Annihilation of Caste" speech excerpt.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Technical Stack](#technical-stack)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Testing](#testing)
- [Example Questions](#example-questions)
- [Troubleshooting](#troubleshooting)
- [Assignment Requirements](#assignment-requirements)

## 🎯 Overview

This project implements a Retrieval-Augmented Generation (RAG) pipeline that:
1. Loads text from Dr. Ambedkar's speech
2. Splits it into semantic chunks
3. Creates embeddings using HuggingFace models
4. Stores embeddings in a local ChromaDB vector database
5. Retrieves relevant context based on user questions
6. Generates accurate answers using Ollama's Mistral 7B model

The system answers questions **strictly based on the provided context** and explicitly states "I don't know" when information is not available in the source text.

## ✨ Features

- ✅ **100% Local & Free**: No API keys, no cloud services, no costs
- ✅ **Context-Aware Answers**: Only answers from the provided speech text
- ✅ **Interactive CLI**: User-friendly command-line interface
- ✅ **Robust Error Handling**: Graceful handling of missing files and connection issues
- ✅ **Test Harness**: Includes batch testing script for comprehensive evaluation
- ✅ **Modern LangChain**: Uses LCEL (LangChain Expression Language) for pipeline construction

## 🛠 Technical Stack

| Component | Technology | Version/Model |
|-----------|-----------|---------------|
| **Language** | Python | 3.8+ |
| **Framework** | LangChain | Latest |
| **Vector Store** | ChromaDB | Latest |
| **Embeddings** | HuggingFace | sentence-transformers/all-MiniLM-L6-v2 |
| **LLM** | Ollama | Mistral 7B |
| **Text Splitting** | RecursiveCharacterTextSplitter | chunk_size=250 |

## 📦 Prerequisites

Before you begin, ensure you have the following installed:

### 1. Python 3.8 or Higher
```bash
python --version
# Should output: Python 3.8.x or higher
```

### 2. Ollama with Mistral Model
Ollama is required to run the Mistral 7B model locally.

**Install Ollama:**

**Linux/macOS:**
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

**Windows:**
Download from [https://ollama.ai/download](https://ollama.ai/download)

**Pull Mistral Model:**
```bash
ollama pull mistral
```

**Verify Installation:**
```bash
ollama run mistral "Hello"
# Should respond with a greeting
```

### 3. Git (for cloning)
```bash
git --version
```

## 🚀 Installation

### Step 1: Clone the Repository
```bash
git clone https://github.com/YOUR-USERNAME/AmbedkarGPT-Intern-Task.git
cd AmbedkarGPT-Intern-Task
```

### Step 2: Create a Virtual Environment
**Linux/macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note:** The first run will download the embedding model (~80MB). This is a one-time download.

### Step 4: Verify Ollama is Running
Make sure Ollama is running in the background:
```bash
ollama list
# Should show 'mistral' in the list
```

## 💻 Usage

### Interactive Q&A Mode

Run the main script:
```bash
python main.py
```

You'll see:
```
Loading speech.txt...
Splitting text into chunks...
Initializing HuggingFace embeddings...
Creating and populating Chroma vector store...
Setting up Ollama LLM with Mistral...
✅ RAG pipeline ready!

==============================================
     Ambedkar Q&A System (Intern Task)
==============================================
Type 'exit' to quit.

Your question: 
```

**Ask a question:**
```
Your question: What is the real remedy?
Thinking...

==================================================
The real remedy is to destroy the belief in the 
sanctity of the shastras.
==================================================
```

**To exit:**
```
Your question: exit
Goodbye!
```

## 📁 Project Structure

```
AmbedkarGPT-Intern-Task/
│
├── main.py                 # Main Q&A system (interactive CLI)
├── debug_rag.py           # Batch testing script
├── speech.txt             # Source text (Ambedkar's speech excerpt)
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── LICENSE                # License information
└── .gitignore            # Git ignore rules
```

## 🔍 How It Works

### RAG Pipeline Breakdown

1. **Document Loading**
   - Loads `speech.txt` using LangChain's `TextLoader`

2. **Text Chunking**
   - Splits text into 250-character chunks with 50-character overlap
   - Uses `RecursiveCharacterTextSplitter` for semantic boundary respect

3. **Embedding Generation**
   - Converts text chunks to vector embeddings
   - Uses `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional vectors)

4. **Vector Storage**
   - Stores embeddings in ChromaDB (local, in-memory database)
   - Enables fast similarity search

5. **Retrieval**
   - Takes user question and finds top 4 most relevant chunks
   - Uses cosine similarity for semantic matching

6. **Answer Generation**
   - Feeds retrieved context + question to Mistral 7B
   - Generates answer based solely on provided context
   - Returns "I don't know" if information not found

### Prompt Template

The system uses this strict prompt:
```
Use the following context to answer the question.
If the answer is not in the context, say "I don't know".
Be Strict and Don't go beyond the Context.

Context: {retrieved_context}
Question: {user_question}
Answer:
```

## 🧪 Testing

### Run Automated Test Suite

The project includes a comprehensive test harness:

```bash
python debug_rag.py
```

This runs 19 test questions covering:
- Direct factual questions
- Specific detail extraction
- Inferential reasoning
- Analogy comprehension
- Out-of-scope questions (to verify "I don't know" responses)

### Test Categories

**In-Scope Questions (should answer):**
- "What is the real remedy?"
- "What is the real enemy?"
- "Why can't people get rid of caste?"

**Out-of-Scope Questions (should say "I don't know"):**
- "Who wrote this speech?"
- "What is the capital of India?"
- "How is LLM trained?"

## 💡 Example Questions

Try these questions with the system:

### Direct Questions
```
What is the real remedy?
What is the real enemy?
What is the problem of caste?
```

### Contextual Questions
```
What must people stop believing in?
What does the gardener do?
How do you get rid of caste?
```

### Analytical Questions
```
Why can't people get rid of caste?
What choice must be made about the shastras?
What is the problem with only pruning leaves and branches?
```

### Expected "I don't know" Responses
```
Who wrote this speech?
When was this speech given?
What is the capital of India?
```

## 🐛 Troubleshooting

### Issue: "Error loading document: speech.txt not found"
**Solution:** Ensure `speech.txt` is in the same directory as `main.py`

### Issue: "Error connecting to Ollama"
**Solution:** 
1. Check if Ollama is running: `ollama list`
2. Restart Ollama service
3. Verify mistral model is pulled: `ollama pull mistral`

### Issue: "Module not found" errors
**Solution:**
1. Activate virtual environment: `source venv/bin/activate`
2. Reinstall dependencies: `pip install -r requirements.txt`

### Issue: Slow first run
**Solution:** First run downloads the embedding model (~80MB). Subsequent runs are faster.

### Issue: Embeddings taking long time
**Solution:** Normal on first run. The model is cached locally after first use.

## 📋 Assignment Requirements

This project fulfills all requirements of the Kalpit Pvt Ltd AI Intern Assignment:

| Requirement | Status | Implementation |
|-------------|--------|----------------|
| Load text file | ✅ | `TextLoader("speech.txt")` |
| Split into chunks | ✅ | `RecursiveCharacterTextSplitter` |
| Create embeddings | ✅ | `HuggingFaceEmbeddings` |
| Local vector store | ✅ | `ChromaDB` |
| Retrieve relevant chunks | ✅ | `retriever.invoke()` |
| Generate answer with LLM | ✅ | `OllamaLLM(model="mistral")` |
| Python 3.8+ | ✅ | Compatible |
| LangChain framework | ✅ | Core orchestration |
| No API keys needed | ✅ | 100% local |
| Public GitHub repo | ✅ | Ready to share |
| requirements.txt | ✅ | Included |
| README.md | ✅ | This file |
| Well-commented code | ✅ | Detailed comments |

## 📝 Dependencies

All dependencies are listed in `requirements.txt`:
- `langchain` - Core RAG framework
- `langchain-community` - Community integrations
- `langchain-huggingface` - HuggingFace embeddings
- `langchain-ollama` - Ollama LLM integration
- `chromadb` - Vector database
- `sentence-transformers` - Embedding models

## 🤝 Contributing

This is an assignment submission, but suggestions are welcome via issues.

## 📄 License

[Specify your license - MIT recommended for open source]

## 👤 Author

**Your Name**
- GitHub: [@YOUR-USERNAME](https://github.com/YOUR-USERNAME)
- Assignment for: Kalpit Pvt Ltd, UK - AI Intern Position

## 🙏 Acknowledgments

- Dr. B.R. Ambedkar for the profound speech excerpt
- Kalpit Pvt Ltd for the learning opportunity
- LangChain team for the excellent framework
- Ollama team for local LLM capabilities

---

**Built with ❤️ as part of the Kalpit Pvt Ltd AI Intern Assignment**