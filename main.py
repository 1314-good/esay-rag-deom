import os 
from embed import text_embedding
from pathlib import Path
from openai import OpenAI


api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_API_KEY")


query_client = OpenAI(
            api_key ="sk-ws-H.XDEYYXD.65x5.MEQCIC45kUwvcXnbcCJ1BONbFDj2_9o55nnbReQMucnWPFSrAiBJPuui95EfiU9ZP4H9LObMlVE8_O4aCpA5NvoVV6i43w" ,
            base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
)
chat_model = 'qwen-plus-2025-04-28'


file = './测试题.txt'

INSTRUCTION = 'Given a web search query, retrieve relevant passages that answer the query.'
QUERY = '将合适的词填入横线上'

# QUERY = '牛顿做了什么之后受到天子赏识，从而掌管钦天监？'
# QUERY = None
if not QUERY:
    QUERY = input("你想知道些什么？：")

query_prompt = f"{INSTRUCTION}\n{QUERY}"
embed = text_embedding(file=file, model_config=embed_model_config)
print("======开始重新读取文档并建库=======")
embed.create_db()

search_results = embed.search_db(query_prompt)
print("======检测到相关内容=======")
print(search_results)

system_prompt = '''如果检索到文档中有相关内容，请尽量根据这些内容进行推理与回答，不要直接说没有相关信息。
    检索文档将在<documents><\documents>中，用户的提问在<query><\query>中。
'''
prompt_template = '''
    <documents>
    {documents}
    <\documents>
    <query>
    {query}
    <\query>
'''

prompt = prompt_template.format(documents='\n'.join(search_results), query=QUERY)
completion = query_client.chat.completions.create(
    model = chat_model,
    messages=[
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': prompt}
    ]
)

print(f"用户提问：{QUERY}")
print("--------------------")
print("Answer:\n")
print(completion.choices[0].message.content)





