import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch

load_dotenv()

tavily_api_key = os.getenv("TAVILY_API_KEY")
if not tavily_api_key:
    raise RuntimeError("Missing TAVILY_API_KEY. Add it to your .env file.")

llm = ChatOllama(model="qwen3.5:9b", temperature=0)
tools = [TavilySearch(max_results=3, tavily_api_key=tavily_api_key)]
agent = create_agent(model=llm, tools=tools)

def main():
    print("Hello from sverma!")
    result = agent.invoke({"messages": [HumanMessage(content="find jobs for technical manager in gurugram india")]})
    print(f"Agent response: {result}")

if __name__ == "__main__":
    main()