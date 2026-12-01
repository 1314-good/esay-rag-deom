import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# 1. 强制定位到当前脚本所在目录下的 .env 文件（避免路径找不到）
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)

# 2. 读取 Key 和 URL
api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")

# --- 诊断打印（非常重要，请看终端输出） ---
print("=" * 30)
if api_key:
    print(f"✅ 成功读取到 Key，开头是: {api_key[:5]}...")
else:
    print("❌ 读取 Key 失败！请检查 .env 文件")
    print(f"   程序尝试读取的路径是: {env_path}")
    print("   请确保该路径下存在 .env 文件，且里面写的是 OPENAI_API_KEY=sk-xxx")
print("=" * 30)

# 如果没读到，直接停止运行
if not api_key or not base_url:
    exit(1)

# 3. 初始化客户端
client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

# 4. 读取题目文件（同样使用绝对路径定位，防止找不到 txt）
file_path = Path(__file__).parent / "测试题.txt"
try:
    with open(file_path, 'r', encoding='utf-8') as f:
        question_text = f.read()
except FileNotFoundError:
    print(f"❌ 错误：找不到题目文件 {file_path}")
    exit(1)

# 5. 构造提示词
prompt = f"""
你是一个专业的英语考试助手。请帮我解答以下英语选词填空（Banked Cloze）题目。
要求：
1. 每个选项（A-O）只能使用一次。
2. 根据语法和上下文逻辑推理。
3. 按以下格式输出答案并附带简短中文解析：
(1) 选项字母) 对应的单词
(2) 选项字母) 对应的单词
...

题目内容如下：
{question_text}
"""

print("====== 正在请求大模型解题，请稍候 ======\n")

# 6. 发送请求
try:
    response = client.chat.completions.create(
        model="qwen-plus", # 阿里云百炼的模型名
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )
    print("====== 答案与解析 ======\n")
    print(response.choices[0].message.content)
except Exception as e:
    print(f"❌ API 请求失败，错误信息：{e}")