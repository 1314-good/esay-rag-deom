import streamlit as st
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from embed import text_embedding

# 1. 基础配置（直接写死绝对路径，解决之前的路径报错）
st.set_page_config(page_title="我的 AI 专属助手", page_icon="🤖")
env_path = r"C:\Users\qq202\easy-rag\.env"
load_dotenv(dotenv_path=env_path)

api_key = os.getenv("OPENAI_API_KEY")  # 如果你的 .env 里叫 OPENAI_API_KEY，这里请改成 OPENAI_API_KEY
base_url = os.getenv("OPENAI_BASE_URL")

if not api_key:
    st.error(f"未检测到 API Key！路径：{env_path}")
    st.stop()

client = OpenAI(api_key=api_key, base_url=base_url)

embed_model_config = {
    'api_key': api_key,
    'base_url': base_url,
    'model': 'text-embedding-v3',  # 如果你之前用的是 v4，请改回 v4
}
# 把实例化过程缓存起来，避免重复连接数据库导致文件被占用
@st.cache_resource(show_spinner=False)
def get_embed_instance(file_path, model_config):
    return text_embedding(file=file_path, model_config=model_config)
# 2. 侧边栏设置
with st.sidebar:
    st.header("⚙️ 知识库设置")
    uploaded_file = st.file_uploader("上传你的知识库文件", type=["txt", "md"])

    if uploaded_file is not None:
        with open("test_novel.md", "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success("文件已载入！请点击下方按钮构建索引。")

    if st.button("🔄 重新构建知识库"):
        with st.spinner("正在切分文档并存入向量库..."):
            # 1. 清理 Streamlit 的缓存，释放旧的数据库连接
            get_embed_instance.clear()

            # 2. 删除旧数据库文件夹（配合下面的重试机制防止报错）
            import shutil, time

            if Path("./chroma.db").exists():
                for _ in range(3):
                    try:
                        shutil.rmtree("./chroma.db")
                        break
                    except PermissionError:
                        time.sleep(1)  # 等1秒再试，防止 Windows 文件占用

            # 3. 通过缓存函数获取实例并建库
            embed = get_embed_instance("./test_novel.md", embed_model_config)
            embed.create_db()
        st.success("知识库构建完成！")

# 3. 主页面：聊天界面
st.title("🤖 我的 AI 专属助手")
st.caption("基于大模型的本地 RAG 问答系统")

# 初始化聊天记录
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示历史聊天
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 底部输入框与响应逻辑
if prompt := st.chat_input("基于我上传的文档，问我任何问题..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("正在查阅资料..."):
            try:
                # 1. 正确调用缓存函数获取实例（不要写 file_path: 这个提示符）
                embed_instance = get_embed_instance("./test_novel.md", embed_model_config)

                # 2. 检索相关内容（这行只写一次即可）
                search_results = embed_instance.search_db(prompt)
                context = "\n".join(search_results)

                # 3. 拼接 Prompt 调大模型
                system_prompt = f"你是一个专业的文档助手。请根据以下文档内容回答用户问题。如果文档中没有，请直接回答不知道。\n\n文档内容：\n{context}"

                # ... 后面的 response = client.chat... 保持不变 ...



                # 检索相关内容
                search_results = embed_instance.search_db(prompt)
                context = "\n".join(search_results)

                # 拼接 Prompt 调大模型
                system_prompt = f"你是一个专业的文档助手。请根据以下文档内容回答用户问题。如果文档中没有，请直接回答不知道。\n\n文档内容：\n{context}"

                response = client.chat.completions.create(
                    model="qwen-plus",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ]
                )
                answer = response.choices[0].message.content
            except Exception as e:
                answer = f"发生错误：{str(e)}"

            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})