from groq import Groq
import os
from dotenv import load_dotenv
import requests
from pprint import pprint
import json

load_dotenv()

client = Groq(
    api_key=os.getenv('GROQ_API_KEY')
)


def get_weather(location):
    api_key = os.getenv('WEATHER_API_KEY')
    url = f"http://api.openweathermap.org/data/2.5/weather?q={location}&units=metric&appid={api_key}"
    response = requests.get(url)
    data = response.json()

    if data["cod"] == 200:
        return {
            "location":location,
            "temperature":data["main"]["temp"],
            "description":data["weather"][0]["description"]
        }
    else:
        return {"Oops! Something went wrong."}

tools=[
    {
        "type":"function",
        "function":{
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type":"object",
                "properties":{
                    "location":{
                        "type": "string",
                        "description":"City name like Mumbai, London"
                    }
                },
            "required":["location"]
            }
        }
    }
]

llm_messages = [
  {
    "role": "system",
    "content": "You are a weather assistant. Use get_weather function when asked about weather."
  },
  {
    "role": "user",
    "content": "What's the weather in Mumbai?"
  }
]

response = client.chat.completions.create(
    model='openai/gpt-oss-120b',
    messages=llm_messages,
    tools=tools,
    tool_choice="auto"
)

# this method "mode_dump_json(indent =2)" improves readability of output.
# print(response.model_dump_json(indent=2))

response_message = response.choices[0].message

if response_message.tool_calls:
    tool_call = response_message.tool_calls[0]
    arguments = json.loads(tool_call.function.arguments)
    weather_data = get_weather(arguments['location'])

    #now we have the weather_data ,now lets send the request made to tool_call and weather data to LLM

    llm_messages.append(response_message)
    llm_messages.append({
        "role":"tool",
        "tool_call_id":tool_call.id,
        "content":str(weather_data)
    })

    # generate the final response

    final_response=client.chat.completions.create(
        model='openai/gpt-oss-120b',
        messages=llm_messages
    )

    print(final_response.choices[0].message.content)

