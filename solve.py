import os
from openai import OpenAI
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)

# 1. 配置你的 API 信息 (使用你图里的配置)
api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
chat_model = 'qwen-plus-2025-04-28'

query_client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

# 2. 读取题目文件
file_path = './测试题.txt'

if not os.path.exists(file_path):
    print(f"错误：找不到文件 {file_path}")
    exit()

with open(file_path, 'r', encoding='utf-8') as f:
    question_text = f.read()

# 3. 构造 Prompt (告诉模型它的任务是什么)
prompt = f"""
你是一个专业的英语考试助手。请帮我解答以下英语选词填空（Banked Cloze）题目。

要求：
1. 每个选项（A-O）只能使用一次。
2. 根据上下文的语法（词性、时态）和逻辑关系进行推理。
3. 请按照以下格式输出答案：
   (1) 选项字母) 对应的单词
   (2) 选项字母) 对应的单词
   ...
   并在最后附上简短的中文解析。

题目内容如下：
{question_text}
"""

print("====== 正在请求大模型解题，请稍候 ======")

# 4. 调用大模型
try:
    response = query_client.chat.completions.create(
        model=chat_model,
        messages=[
            {"role": "system", "content": "你是一个精通英语语言学与测试的AI助手。"},
            {"role": "user", "content": prompt}
        ],
        temperature=0.1  # 降低随机性，保证输出稳定
    )

    # 5. 打印结果
    print("\n====== 答案与解析 ======\n")
    print(response.choices[0].message.content)

except Exception as e:
    print(f"请求失败，错误信息：{e}")