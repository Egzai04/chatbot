from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import streamlit as st
load_dotenv()
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    task="text-generation"   # ⭐ IMPORTANT CHANGE
)

model = ChatHuggingFace(llm=llm)
st.header('chatbot')
user_input=st.text_input('enter your text')
if st.button('generate'):
    result=model.invoke(user_input)
    st.write(result.content)
