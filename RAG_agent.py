# Imports
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama.chat_models import ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain.retrievers.multi_query import MultiQueryRetriever
import os

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Set environment variable for protobuf
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

## 1. Load Documents from a Directory
def load_documents_from_directory(path):
    loader = DirectoryLoader(path, glob="**/*.txt", loader_cls=TextLoader, show_progress=True)
    documents = loader.load()
    if not documents:
        print("No text files found in the directory. Please check the path and file extensions.")
        return None
    print(f"Loaded {len(documents)} documents from {path}")
    return documents

## 2. Create Vector Store
def create_vector_store(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    print(f"Documents split into {len(chunks)} chunks.")
    
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=OllamaEmbeddings(model="nomic-embed-text"),
        collection_name="project-management-rag"
    )
    print("Vector database created successfully.")
    return vector_db

## NEW: Function to format documents with their source
def format_docs_with_sources(docs):
    """Formats the retrieved documents to include their source file."""
    formatted_docs = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown Source")
        formatted_doc = f"Source: {source}\nContent: {doc.page_content}"
        formatted_docs.append(formatted_doc)
    return "\n\n---\n\n".join(formatted_docs)

## Main Execution
if __name__ == '__main__':
    DATA_DIR = "project_data"
    
    if not os.path.exists(DATA_DIR):
        print(f"Error: The directory '{DATA_DIR}' does not exist. Please create it and add your text files.")
    else:
        documents = load_documents_from_directory(DATA_DIR)
        
        if documents:
            vector_db = create_vector_store(documents)
            
            local_model = "gemma3:4b"
            llm = ChatOllama(model=local_model)
            
            QUERY_PROMPT = PromptTemplate(
                input_variables=["question"],
                template="""You are a project management AI assistant... (same as before)""",
            )

            # UPDATED: Prompt template with instruction to cite sources
            template = """
            You are an expert project management assistant. Use ONLY the information provided in the following context to answer the question.
            If the context does not contain the answer, state that you don't have enough information. Do not make up facts.
            After providing the answer, you MUST cite the source file for the information you used on a new line. For example: "Source: project_data\\filename.txt"

            Context:
            {context}

            Question:
            {question}

            Answer:
            """
            prompt = ChatPromptTemplate.from_template(template)
            
            retriever = MultiQueryRetriever.from_llm(
                vector_db.as_retriever(),
                llm,
                prompt=QUERY_PROMPT
            )

            # UPDATED: Chain to use the new formatting function
            chain = (
                {"context": retriever | format_docs_with_sources, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )

            print("\n--- Project Management AI Agent Ready (with sources!) ---")
            print('Type "quit" or "exit" to end the conversation.')

            while True:
                query = input("\nYou: ")
                if query.lower() in ["quit", "exit"]:
                    print("Agent: Goodbye!")
                    break
                response = chain.invoke(query)
                print(f"\nAgent: {response}")