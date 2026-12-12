import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage

load_dotenv()

api_key=os.getenv('GOOGLE_API_KEY')

system_msg = SystemMessage("You are a helpful assistant.")
human_msg = HumanMessage("Hello, how are you ?")
messages = [system_msg, human_msg]

model = init_chat_model("google_genai:gemini-3.5-flash-lite",api_key=api_key)

# invoke accepts single and line of mssgs

response=model.invoke(messages)

print(response.content)
