from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
import os
from langchain.agents import create_agent
from datetime import datetime
import random

load_dotenv(override=True)

from langchain_openai import AzureChatOpenAI

llm = AzureChatOpenAI(
    azure_deployment=os.environ.get("AZURE_OPENAI_DEPLOYMENT"),  # or your deployment
    api_version=os.environ.get("AZURE_OPENAI_VERSION"),  # or your api version
)

# response = llm.invoke("What is the capital of France?")
# print(response.content)

def get_current_time():
    """Returns the current time as a string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_secret_word():
    """Returns a random secret word from a predefined list."""
    words = ["apple", "banana", "cherry", "date", "elderberry"]
    return random.choice(words)

def get_addition(num1, num2):
    """Returns the sum of two numbers."""
    print('We are in the addition tool')
    return num1 + num2

agent = create_agent(llm, tools = [get_current_time, get_secret_word, get_addition])

response = agent.invoke({
    "messages": ["What is the addition of 10 and 30 and today's date?"  ]
})

print(response['messages'][-1].content) 