# import streamlit as st
# import os
# from langchain_groq import ChatGroq
# from langchain_community.embeddings import OllamaEmbeddings
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain.chains.combine_documents import create_stuff_documents_chain
# from langchain_core.prompts import ChatPromptTemplate
# from langchain.chains import create_retrieval_chain
# from langchain_community.vectorstores import FAISS
# from langchain_community.document_loaders import PyPDFDirectoryLoader

# from dotenv import load_dotenv
# load_dotenv()

# ## Load GROQ api key
# os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")

# groq_api_key=os.getenv("GROQ_API_KEY")

# llm=ChatGroq(groq_api_key=groq_api_key,model_name="Llama3-8b-8192")

# prompt=ChatPromptTemplate.from_template(
#     """
#     Answer the question base on the provided context only.
#     Please provide the most accurate response based on the question
#     <context>
#     {context}
#     Question:{input}
    
#     """
# )

# def create_vector_embedding():
#     if "vectors" not in  st.session_state:
#         st.session_state.embeddings=OllamaEmbeddings()
#         st.session_state.loader=PyPDFDirectoryLoader("research_paper")  ## INgestion step
#         st.session_state.docs=st.session_state.loader.load()  ## Document Loading
#         st.session_state.text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
#         st.session_state.final_documents=st.session_state.text_splitter.split_documents(st.session_state.docs[:50])
#         st.session_state.vectors=FAISS.from_documents(st.session_state.final_documents,st.session_state.embeddings)
        
        
# user_prompt =st.text_input("Enter your query form the research paper")

# if st.button("Document Embedding"):
#     create_vector_embedding()
#     st.write("Vector Database is ready")
    

# import time

# if user_prompt:
#     document_chain=create_stuff_documents_chain(llm,prompt)
#     retriever=st.session_state.vectors.as_retriever()
#     retrieval_chain=create_retrieval_chain(retriever,document_chain)
    
#     start=time.process_time()
#     response=retrieval_chain.invoke({'input':user_prompt})
#     print(f"Response Time :{time.process_time()-start}")
    
#     st.write(response['answer'])
    
#     ## With a streamlit expender
#     with st.expander("Document similarity Search"):
#         for i,doc in enumerate(response['context']):
#             st.write(doc.page_content)
#             st.write('---------------------')
            
import streamlit as st
import os
import time
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings # Corrected import
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from dotenv import load_dotenv

load_dotenv()

# Load the GROQ API key from environment variables
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("GROQ_API_KEY is not set. Please add it to your .env file.")
    st.stop()

st.title("📄 RAG Document Q&A with Groq & Llama3")

# Initialize the LLM
llm = ChatGroq(groq_api_key=groq_api_key, model_name="Llama3-8b-8192")

# Define the prompt template
prompt = ChatPromptTemplate.from_template(
    """
    Answer the question based on the provided context only.
    Please provide the most accurate response based on the question.
    <context>
    {context}
    </context>
    Question: {input}
    """
)

def create_vector_store():
    """
    Creates and caches the FAISS vector store from documents in the 'research_paper' directory.
    This function will only run once and the result will be stored in st.session_state.
    """
    if "vectors" not in st.session_state:
        st.info("Creating vector store for the first time. This may take a moment...")
        with st.spinner("Processing documents..."):
            # Use a reliable and serverless embedding model
            st.session_state.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            
            # Load documents from the specified directory
            st.session_state.loader = PyPDFDirectoryLoader("research_paper")
            st.session_state.docs = st.session_state.loader.load()
            
            if not st.session_state.docs:
                st.error("No PDF documents found in the 'research_paper' directory. Please add at least one PDF.")
                st.stop()
            
            # Split the documents into chunks
            st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.docs)
            
            # Create the FAISS vector store
            st.session_state.vectors = FAISS.from_documents(st.session_state.final_documents, st.session_state.embeddings)
        st.success("Vector store created successfully! You can now ask questions.")

# Call the function to create the vector store (it will only run if needed)
create_vector_store()

# Get user input from a text input field
user_prompt = st.text_input("Enter your query from the research paper")

if user_prompt and "vectors" in st.session_state:
    # Create the RAG chain
    document_chain = create_stuff_documents_chain(llm, prompt)
    retriever = st.session_state.vectors.as_retriever()
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    
    start_time = time.time()
    
    # Invoke the chain and show a spinner while processing
    with st.spinner("Searching for the answer..."):
        response = retrieval_chain.invoke({'input': user_prompt})
    
    end_time = time.time()
    response_time = end_time - start_time
    
    st.write(f"**Answer:**")
    st.write(response['answer'])
    st.info(f"Response time: {response_time:.2f} seconds")
    
    # With a Streamlit expander to show the source documents
    with st.expander("Show Relevant Document Chunks"):
        for i, doc in enumerate(response['context']):
            st.write(f"**Source Document {i+1}**")
            st.write(doc.page_content)
            st.write("---")