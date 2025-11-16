import sys
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

# Define the prompt template for the RAG chain
# This guides the LLM to use the provided context to answer the question.
prompt_template = """
Use the following context to answer the question.
If the answer is not in the context, say "I don't know".
Be Strict and Don't go beyond the Context .
Context:
{context}

Question: {question}

Answer:
"""

def setup_rag_pipeline():
    """
    Sets up the full RAG (Retrieval-Augmented Generation) pipeline.
    Follows all steps from the assignment: Load, Split, Embed, Store, Retrieve, Generate.
    """
    try:
        # 1. Load the provided text file (speech.txt) [cite: 8]
        print("Loading speech.txt...")
        loader = TextLoader("speech.txt")
        documents = loader.load()
    except FileNotFoundError:
        print("Error: speech.txt not found.")
        print("Please make sure the 'speech.txt' file is in the same directory.")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading document: {e}")
        sys.exit(1)

    # 2. Split the text into manageable chunks [cite: 9]
    print("Splitting text into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    # 3. Create Embeddings [cite: 17]
    print("Initializing HuggingFace embeddings...")
    # Using the specified model: sentence-transformers/all-MiniLM-L6-v2
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 4. Store embeddings in a local vector store (ChromaDB) [cite: 10, 16]
    print("Creating and populating Chroma vector store...")
    # This creates the vector store in memory from the document chunks
    vectorstore = Chroma.from_documents(chunks, embeddings)

    # 5. Set up the retriever [cite: 11]
    # This component will retrieve relevant chunks based on the user's question
    retriever = vectorstore.as_retriever()

    # 6. Set up the LLM (Ollama with Mistral) [cite: 18]
    print("Setting up Ollama LLM with Mistral...")
    # Assumes Ollama is running with 'mistral' model pulled
    llm = OllamaLLM(model="mistral") 

    # 7. Create the prompt template
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"],
    )

    # 8. Build the RAG chain using LCEL (LangChain Expression Language)
    # This chain ties all the components together.
    rag_chain = (
        {
            "context": retriever,          # Retrieve context
            "question": RunnablePassthrough(), # Pass through the original question
        }
        | prompt  # Feed context and question to the prompt
        | llm     # Feed the formatted prompt to the LLM
    )

    print("✅ RAG pipeline ready!")
    return rag_chain


def main():
    """
    Main function to run the command-line Q&A system.
    """
    # Initialize the RAG pipeline
    chain = setup_rag_pipeline()

    print("\n==============================================")
    print("     Ambedkar Q&A System (Intern Task)")
    print("==============================================")
    print("Type 'exit' to quit.\n")

    # Start the interactive Q&A loop
    while True:
        question = input("Your question: ")

        # Handle exit command
        if question.lower().strip() == "exit":
            print("Goodbye!")
            break

        # Handle empty input
        if question.strip() == "":
            continue

        # 5. Retrieve chunks and Generate answer [cite: 11, 12]
        print("Thinking...\n")
        try:
            # Invoke the RAG chain with the user's question
            response = chain.invoke(question)

            print("=" * 50)
            print(response.strip())
            print("=" * 50)
        
        except Exception as e:
            print(f"An error occurred while processing your question: {e}")
            print("Please ensure Ollama is running and the 'mistral' model is available.")


if __name__ == "__main__":
    main()