"""Streamlit UI for the RAG system."""

from __future__ import annotations

import asyncio

import streamlit as st
import httpx

API_BASE = "http://localhost:8000"


def main():
    st.set_page_config(
        page_title="Advanced RAG",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🔍 Advanced RAG 知识问答系统")
    st.caption("Knowledge Graph + FAISS + Hybrid Search + Reranking")

    # ── Sidebar: Ingestion ──────────────────────────────────
    with st.sidebar:
        st.header("📥 数据导入")

        tab_url, tab_crawl = st.tabs(["URL导入", "网站爬取"])

        with tab_url:
            urls_text = st.text_area(
                "输入URL（每行一个）",
                placeholder="https://example.com/article1\nhttps://example.com/article2",
                height=150,
            )
            if st.button("导入URL", type="primary", use_container_width=True):
                if urls_text.strip():
                    urls = [u.strip() for u in urls_text.strip().split("\n") if u.strip()]
                    with st.spinner(f"正在导入 {len(urls)} 个URL..."):
                        try:
                            resp = httpx.post(
                                f"{API_BASE}/ingest/urls",
                                json={"urls": urls},
                                timeout=120,
                            )
                            if resp.status_code == 200:
                                data = resp.json()
                                st.success(f"✅ {data['message']}")
                            else:
                                st.error(f"❌ 错误: {resp.text}")
                        except Exception as e:
                            st.error(f"❌ 连接失败: {e}")
                else:
                    st.warning("请输入至少一个URL")

        with tab_crawl:
            seed_urls = st.text_area(
                "种子URL（每行一个）",
                placeholder="https://example.com",
                height=100,
            )
            max_pages = st.number_input("最大爬取页面数", 1, 500, 20)
            if st.button("开始爬取", type="primary", use_container_width=True):
                if seed_urls.strip():
                    seeds = [u.strip() for u in seed_urls.strip().split("\n") if u.strip()]
                    with st.spinner(f"正在爬取（最多 {max_pages} 页）..."):
                        try:
                            resp = httpx.post(
                                f"{API_BASE}/ingest/crawl",
                                json={"seed_urls": seeds, "max_pages": max_pages},
                                timeout=600,
                            )
                            if resp.status_code == 200:
                                data = resp.json()
                                st.success(f"✅ {data['message']}")
                            else:
                                st.error(f"❌ 错误: {resp.text}")
                        except Exception as e:
                            st.error(f"❌ 连接失败: {e}")

        st.divider()

        # Stats
        st.header("📊 系统状态")
        if st.button("刷新状态", use_container_width=True):
            try:
                resp = httpx.get(f"{API_BASE}/stats", timeout=10)
                if resp.status_code == 200:
                    stats = resp.json()["stats"]
                    for k, v in stats.items():
                        st.metric(k.replace("_", " ").title(), v)
            except Exception as e:
                st.warning(f"无法获取状态: {e}")

        # Save
        if st.button("💾 保存索引", use_container_width=True):
            try:
                httpx.post(f"{API_BASE}/save", timeout=30)
                st.success("✅ 索引已保存")
            except Exception as e:
                st.error(f"❌ {e}")

    # ── Main: Query Interface ───────────────────────────────
    st.header("💬 知识问答")

    # Chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📚 参考来源"):
                    for i, src in enumerate(msg["sources"], 1):
                        st.markdown(f"**[{i}] {src.get('title', 'Untitled')}**")
                        if src.get("url"):
                            st.markdown(f"🔗 {src['url']}")
                        st.markdown(f"> {src.get('content', '')[:300]}...")
                        st.divider()

    # Input
    if question := st.chat_input("输入您的问题..."):
        # Show user message
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Query API
        with st.chat_message("assistant"):
            with st.spinner("正在检索和生成回答..."):
                try:
                    resp = httpx.post(
                        f"{API_BASE}/query",
                        json={"question": question, "top_k": 5},
                        timeout=120,
                    )

                    if resp.status_code == 200:
                        data = resp.json()
                        answer = data["answer"]
                        sources = data["sources"]
                        kg_context = data.get("kg_context", "")

                        st.markdown(answer)

                        if sources:
                            with st.expander("📚 参考来源"):
                                for i, src in enumerate(sources, 1):
                                    st.markdown(f"**[{i}] {src.get('title', 'Untitled')}**")
                                    if src.get("url"):
                                        st.markdown(f"🔗 {src['url']}")
                                    st.markdown(f"> {src.get('content', '')[:300]}...")
                                    st.divider()

                        if kg_context:
                            with st.expander("🕸️ 知识图谱上下文"):
                                st.markdown(kg_context)

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        })
                    else:
                        error_msg = f"查询失败: {resp.text}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "content": error_msg})

                except Exception as e:
                    error_msg = f"连接失败: {e}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})

    # ── Clear History ───────────────────────────────────────
    if st.session_state.messages:
        if st.sidebar.button("🗑️ 清除对话历史", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


if __name__ == "__main__":
    main()
