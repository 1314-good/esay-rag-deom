import streamlit as st
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from embed import text_embedding

# 👇 直接写死你电脑上的绝对路径（注意中间有个 \ 分开）
env_path = r"C:\Users\qq202\easy-rag\.env"
load_dotenv(dotenv_path=env_path)

api_key = os.getenv("OPENAI_API_KEY") # 如果你 .env 里叫 OPENAI_API_KEY，这里记得也改
base_url = os.getenv("OPENAI_BASE_URL")

if not api_key:
    st.error(f"未检测到 API Key！当前寻找的路径是：{env_path}")
    st.stop()

# 初始化 OpenAI 客户端
client = OpenAI(api_key=api_key, base_url=base_url)

# 配置向量模型（和 main.py 里保持一致）
embed_model_config = {
    'api_key': api_key,
    'base_url': base_url,
    'model': 'text-embedding-v4', # 如果 v4 有额度也可改回 v4
}
# 设置网页标题（浏览器标签页上的名字）
st.set_page_config(page_title="我的 AI 专属助手", page_icon="🤖")

# 侧边栏
with st.sidebar:
    st.header("⚙️ 知识库设置")
    # 文件上传组件
    uploaded_file = st.file_uploader("上传你的知识库文件", type=["txt", "md"])

    if uploaded_file is not None:
        # 把用户上传的文件保存到本地，覆盖 test_novel.md
        with open("test_novel.md", "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success("文件上传成功！")

    # 一个按钮，点击后重新构建数据库
    if st.button("🔄 重新构建知识库"):
        with st.spinner("正在读取文档并建立索引..."):
            # 删除旧的数据库，强制重建
            if Path("./chroma.db").exists():
                import shutil

                shutil.rmtree("./chroma.db")

            # 实例化你的 embed 类并建库
            embed = text_embedding(file="./test_novel.md", model_config=embed_model_config)
            embed.create_db()
        st.success("知识库构建完成！")
        st.title("🤖 我的 AI 专属助手")
        st.caption("基于大模型的本地 RAG 问答系统")

        # 1. 初始化聊天记录（存在 session_state 里，刷新网页不会丢）
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # 2. 把历史聊天记录展示在网页上
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # 3. 底部输入框
        if prompt := st.chat_input("基于我上传的文档，问我任何问题..."):

            # 3.1 把用户的问题显示在网页上
            with st.chat_message("user"):
                st.markdown(prompt)
            # 把用户问题存入历史记录
            st.session_state.messages.append({"role": "user", "content": prompt})

            # 3.2 调用 RAG 逻辑生成回答
            with st.chat_message("assistant"):
                with st.spinner("正在翻书查阅..."):
                    try:
                        # 这里是你 main.py 里的核心检索逻辑
                        embed_instance = text_embedding(file="./test_novel.md", model_config=embed_model_config)

                        # 检索
                        search_results = embed_instance.search_db(prompt)
                        context = "\n".join(search_results)

                        # 拼接 Prompt 并调用大模型
                        system_prompt = f"你是一个专业的助手。请根据以下文档内容回答用户问题。如果文档中没有，请说不知道。\n\n文档内容：\n{context}"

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

                    # 把 AI 的回答显示在网页上
                    st.markdown(answer)

            # 把 AI 回答存入历史记录
            st.session_state.messages.append({"role": "assistant", "content": answer})
