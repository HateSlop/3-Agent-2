#!/usr/bin/env python
# coding: utf-8

# ## 📝 10주차 실습 과제
# 
# ### 🎯 목표
# 
# - LangChain AgentExecutor를 사용해 수학 문제 해결
# 
# ### 📌 과제 내용
# 
# > "5에 7을 더한 값에 3을 곱해줘"라는 질문을 처리하는 Agent를 만들기
# > 
# 
# ### 요구사항:
# 
# 1. Tool 정의:
#     - `add(a: int, b: int)` → 덧셈
#     - `multiply(a: int, b: int)` → 곱셈
# 2. LangChain Agent 구성
#     - 위 Tool 두 개를 자동 연결하는 Agent 구현
# 3. 실행 결과 생성
#     - 자연어로 질문 → Agent가 Tool 순서 결정 → 최종 숫자 출력

# In[9]:


#  기본 설정: 패키지 설치 및 API 키 설정
get_ipython().system('pip install openai langchain langchain_openai langchainhub python-dotenv -q')

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.tools import tool
from langchain import hub

load_dotenv(override=True)

MODEL = "gpt-4o-mini"


# In[10]:


@tool
def add(a: int, b: int) -> int:
    """두 정수를 더합니다."""
    if not isinstance(a, int) or not isinstance(b, int):
        raise ValueError("정수만 허용됩니다.")
    result = a + b
    print(f"[Tool 실행] add({a}, {b}) = {result}")
    return result

@tool
def multiply(a: int, b: int) -> int:
    """두 정수를 곱합니다."""
    if not isinstance(a, int) or not isinstance(b, int):
        raise ValueError("정수만 허용됩니다.")
    result = a * b
    print(f"[Tool 실행] multiply({a}, {b}) = {result}")
    return result


tools = [add,multiply]
llm = ChatOpenAI(model=MODEL, temperature=0)
prompt = hub.pull("hwchase17/openai-functions-agent")
agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True,handle_parsing_errors=True)


# In[14]:


result = agent_executor.invoke({
    "input": "5에 7을 더한 값에 3을 곱해줘"
})

print("최종 결과:", result['output'])

