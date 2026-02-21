import os
import streamlit as st

from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Step 1: Create prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond clearly to the question asked."),
        ("user", "Question: {question}")
    ]
)

# Step 2: Streamlit App UI
st.title("Welcome: Langchain with Gemma (Ollama)")

# Text input box
input_text = st.text_input("Ask a question:")

# Step 3: Load Ollama model
llm = Ollama(model="gemma2:2b")

# Output parser
output_parser = StrOutputParser()

# Step 4: Create chain
chain = prompt | llm | output_parser

# Step 5: Run model
if input_text:
    response = chain.invoke({"question": input_text})
    st.write(response)