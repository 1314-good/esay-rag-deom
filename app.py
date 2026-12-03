import streamlit as st

st.title("我的第一个 AI 应用")
st.write("你好！这是一个用 Streamlit 搭建的网页。")

x = st.slider("选择一个数字", 0, 100, 25)
st.write(f"你选择的数字是：{x}，它的平方是：{x * x}")