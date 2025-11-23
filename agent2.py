#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import openai
import os
import json

from dotenv import load_dotenv

# --- OpenAI API 키를 입력하세요 --- #
load_dotenv(override=True)
key = os.environ.get("OPENAI_API_KEY")
# ---------------------------------- #

client = openai.OpenAI()
MODEL = "gpt-4o-mini"


# In[ ]:


from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor
from langchain.agents import create_openai_tools_agent
from langchain_core.tools import tool
from langchain import hub
@tool
def add(a, b):
    """두 수를 더합니다."""
    try:
        return a+b
    except Exception as e:
        return "덧셈에 실패했다는 슬픈 사실"

# Tool 2: 곱셈 함수
@tool
def multiply(a, b):
    """두 수를 곱합니다."""
    try:
        return a*b
    except Exception as e:
        return "곱셈에 실패했다는 슬픈 사실"

# OpenAI에 등록할 Tool 스키마 정의
# add_tool_schema = {
#     "type": "function",
#     "function": {
#         "name": "add",
#         "description": "두 수를 더합니다.",
#         "parameters": {"type": "object", "properties": {"a": {"type": "number", "description": "첫 번째 숫자"}, "b": {"type": "number", "description": "두 번째 숫자"}}, "required": ["a", "b"]}
#     }
# }

# multiply_tool_schema = {
#     "type": "function",
#     "function": {
#         "name": "multiply",
#         "description": "두 수를 곱합니다.",
#         "parameters": {"type": "object", "properties": {"a": {"type": "number", "description": "첫 번째 숫자"}, "b": {"type": "number", "description": "두 번째 숫자"}}, "required": ["a", "b"]}
#     }
# }

# available_functions = {
#     "add": add,
#     "multiply": multiply
# }


# In[ ]:





# In[ ]:


tools = [add, multiply]

# 2. LLM, 프롬프트, Agent, 실행기 준비
llm = ChatOpenAI(model=MODEL, temperature=0)
prompt = hub.pull("hwchase17/openai-functions-agent")
agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)


# In[ ]:


# 3. Agent 실행! (단 한 줄의 코드로 모든 과정을 처리)
print("\n===== LangChain Agent 실행 =====")
question = "5에 7을 더한 값에 3을 곱해줘."
result = agent_executor.invoke({"input": question})


# In[9]:


print("\n===== LangChain Agent의 최종 답변 =====")
print(result['output'])

