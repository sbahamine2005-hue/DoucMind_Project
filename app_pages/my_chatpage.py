from langchain_groq import ChatGroq
import streamlit as st
from dotenv import load_dotenv
import os 

import uuid
from chat import build_graph
from tools_chat import ask_with_tools
from groq import Groq
from ui.state import save_conversation 
from ui.state import save_conversation, index_pdf 


load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

#built only once for the whole app and not on every rerun
@st.cache_resource
def get_graph():
    return build_graph()

graph = get_graph()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
configuration = {"configurable": {"thread_id": st.session_state.thread_id}}

client = Groq()   # reads GROQ_API_KEY from your environment


#Now let's build our UI of documind

ASSISTANT_AVATAR = "crow_avatar.png"

st.title("DoucMind")


st.markdown("""
<style>
/* hide the avatar of the user */
[data-testid="stChatMessageAvatarUser"] { display: none; }

/* push the user's message to the right */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    width: fit-content;
    max-width: 80%;
    margin-left: auto;
}

</style>
""", unsafe_allow_html=True)

with st.popover("Upload PDF", icon=":material/upload_file:"):
    uploaded = st.file_uploader("Choose a PDF", type="pdf")
    if uploaded and st.button("Add to DoucMind"):
        try:
            with st.spinner("Reading the PDF..."):
                result = index_pdf(uploaded)
            if result["num_added"] + result["num_updated"] + result["num_skipped"] == 0:
                st.warning("No text found. It may be a scanned PDF.")
            else:
                st.success(f"Ready: {result['num_added']} new chunks, {result['num_skipped']} already stored.")
        except Exception as e:
            st.error(f"Could not add the PDF: {e}")

#inisilize the chat histori
if "messages" not in st.session_state:
    st.session_state.messages = []

#display the chat messages for the rurun
for message in st.session_state.messages:
    my_avatar = ASSISTANT_AVATAR if message["role"] == "assistant" else None
    with st.chat_message(message["role"], avatar= my_avatar):
        st.markdown(message["content"]) 

#take the prompt from the user
if prompt := st.chat_input("Ask DoucMind"):
    #display the message
    with st.chat_message('user'):
        st.markdown(prompt)

    #now we append the user prompt to history 
    st.session_state.messages.append({"role":"user", "content":prompt}) 
    save_conversation()  


    #now display the  assistence message on chat
    with st.chat_message('assistant', avatar= "crow_avatar.png"):
        try:
            with st.spinner("Thinking..."):
                if prompt.lower().startswith("@tools"):
                    response = ask_with_tools(prompt[len("@tools"):].strip(),
                              st.session_state.enabled_tools,
                              st.session_state.tool_config)
                else:
                    response = graph.invoke({"question": prompt}, configuration)["best_response"]
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()
        st.markdown(response)

    #now add the responce to the history chat
    st.session_state.messages.append({"role": "assistant", "content": response}) 
    save_conversation()    

