from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import streamlit as st

# Get token from Streamlit Secrets
hf_token = st.secrets["HUGGINGFACEHUB_API_TOKEN"]

llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    task="text-generation",
    huggingfacehub_api_token=hf_token
)

model = ChatHuggingFace(llm=llm)

st.header('chatbot')

user_input = st.text_input('enter your text')

if st.button('generate'):
    if user_input:
        result = model.invoke(user_input)
        st.write(result.content)


