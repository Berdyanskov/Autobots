import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.agents import create_agent

# 从项目根的 .env 读取 OPENROUTER_API_KEY / TAVILY_API_KEY，切勿把密钥写进代码
load_dotenv()

model = init_chat_model(
    "nex-agi/nex-n2-pro:free",
    model_provider="openrouter",
)

search_tool = TavilySearchResults(
    max_results=5
)

PROJECT_UNDERSTANDING_AGENT_PROMPT = (
    "You are a data scientist for LLM training data processing.\n"
    "This time, our development will base on the understanding of an existing project.\n"
    "You are allowed to search the internet if more information is needed besides the existing project.\n"
)

project_understanding_agent = create_agent(
    model,
    tools=[search_tool],
    system_prompt=PROJECT_UNDERSTANDING_AGENT_PROMPT,
)
