import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# 1. 基础配置
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)
api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")

if not api_key:
    print("❌ 错误：未读取到 API Key！")
    exit()

client = OpenAI(api_key=api_key, base_url=base_url)

# 2. 交互式获取信息
print("=" * 40)
file_name = input("📄 请输入题目所在的文件名 (直接回车默认用 测试题.txt): ").strip()
if not file_name:
    file_name = "测试题.txt"

task_type = input("🤖 请问这是什么类型的题？(直接回车默认用 英语选词填空): ").strip()
if not task_type:
    task_type = "英语选词填空"

# 3. 读取题目
file_path = Path(__file__).parent / file_name
try:
    with open(file_path, 'r', encoding='utf-8') as f:
        question_text = f.read()
except FileNotFoundError:
    print(f"❌ 错误：找不到文件 {file_path}，请检查文件名！")
    exit()

# 4. 动态构造 Prompt
prompt = f"""
你是一个专业的老师。请帮我解答以下【{task_type}】题目。
要求：给出答案，并给出解决此题的最快方法。

题目内容如下：
{question_text}
"""

print(f"\n====== 正在解答【{task_type}】，请稍候 ======\n")

# 5. 请求与输出
try:
    response = client.chat.completions.create(
        model="qwen-plus",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )
    print("====== 答案与解析 ======\n")
    print(response.choices[0].message.content)
except Exception as e:
    print(f"❌ 请求失败，错误信息：{e}")