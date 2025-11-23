#!/usr/bin/env python
# coding: utf-8

# # 📘 2주차 - Agent의 구조화된 실행과 LangChain 도입 (v2)
# 
# ### 🎯 수업 목표
# -  LangChain AgentExecutor를 사용해 수학 문제 해결
# 
# ### 📌 과제 내용
# - "5에 7을 더한 값에 3을 곱해줘"라는 질문을 처리하는 Agent를 만들기

# In[1]:


#  기본 설정: 패키지 설치 및 API 키 설정
get_ipython().system('pip install openai wikipedia langchain langchain_openai langchainhub python-dotenv -q')


# In[2]:


import openai
import os
import json
import wikipedia
from dotenv import load_dotenv

# --- OpenAI API 키를 입력하세요 --- #
load_dotenv(override=True)
key = os.environ.get("OPENAI_API_KEY")
# ---------------------------------- #

client = openai.OpenAI()
MODEL = "gpt-4o-mini"


# ---
# 
# ### ✨ 4. LangChain을 통한 해결
# 
# 이번에는 위에서 겪었던 모든 고통스러운 과정(**성공 시나리오의 복잡함, 실패 시나리오의 불안정성**)을 **LangChain의 `AgentExecutor`**가 어떻게 해결하는지 보겠습니다.

# In[3]:


from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.tools import tool
from langchain import hub


# In[8]:


# 1. LangChain이 사용할 Tool 정의 (기존 함수에 @tool 데코레이터만 붙이면 끝!)

@tool
def add(a: int, b:int) -> int:
    """두 정수 a와 b의 합을 계산합니다."""
    print(f"[Tool 실행] add(a={a}, b={b})")
    return a +b

@tool
def multiply(a:int, b:int) -> int:
    """두 정수 a와 b의 곱을 계산합니다."""
    print(f"[Tool 실행] multiply(a={a}, b={b})")
    return a * b

tools = [add, multiply]

# 2. LLM, 프롬프트, Agent, 실행기 준비
llm = ChatOpenAI(model=MODEL, temperature=0)
prompt = hub.pull("hwchase17/openai-functions-agent")
agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False)


# In[9]:


# 3. Agent 실행! (단 한 줄의 코드로 모든 과정을 처리)

print("\n===== LangChain Agent 실행 =====")
question = "5에 7을 더한 값에 3을 곱해줘."
result = agent_executor.invoke({"input": question})


# In[10]:


print("\n===== LangChain Agent의 최종 답변 =====")
print(result['output'])


# In[12]:


# 추가 테스트

test_questions = [
    "10에 2를 더하고 4를 곱하면 얼마야? 최종 정수 결과를 숫자로만 답해줘.",
    "3과 9의 합에 2를 곱해줘. 최종 정수 결과를 숫자로만 답해줘.",
    "7과 8를 곱한 값에 5를 더해줘. 최종 정수 결과를 숫자로만 답해줘."
]

for q in test_questions:
    print("\n----------------------------")
    print("질문: ", q)
    result = agent_executor.invoke({"input": q})
    print("결과: ", result["output"])


# In[ ]:




