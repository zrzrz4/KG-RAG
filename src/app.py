"""
Advanced RAG 可视化问答系统
运行: streamlit run src/app.py
"""

import asyncio
import sys
import os
import time
from pathlib import Path

# 禁用 loguru 的 stderr 输出，避免 Streamlit 环境下 I/O 报错
from loguru import logger
logger.remove()

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

import streamlit as st
import numpy as np

st.set_page_config(page_title="Advanced RAG", page_icon="🧠", layout="wide")

# ── CSS ─────────────────────────────────────────────────────

st.markdown("""
<style>
.step-row {
    display: flex; align-items: center; gap: 12px;
    padding: 8px 12px; margin: 4px 0;
    background: #161b22; border-radius: 8px; border-left: 3px solid #667eea;
}
.step-num {
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white; border-radius: 50%; min-width: 26px; height: 26px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.75rem; font-weight: 700;
}
.step-name { color: #e6edf3; font-weight: 600; font-size: 0.85rem; min-width: 160px; }
.step-detail { color: #8b949e; font-size: 0.8rem; }
.src-card {
    background: #161b22; border: 1px solid #30363d; border-radius: 10px;
    padding: 16px; margin: 8px 0;
}
.src-card:hover { border-color: #667eea; }
.src-title { color: #e6edf3; font-weight: 600; font-size: 0.95rem; }
.src-meta { color: #8b949e; font-size: 0.75rem; margin: 4px 0; }
.src-badge {
    display: inline-block; background: linear-gradient(135deg, #667eea, #764ba2);
    color: white; padding: 2px 10px; border-radius: 12px; font-size: 0.7rem; font-weight: 600;
}
.src-text {
    color: #c9d1d9; font-size: 0.85rem; margin-top: 8px;
    padding: 10px; background: #0d1117; border-radius: 6px; line-height: 1.6;
}
.ans-box {
    color: #e6edf3 !important; font-size: 1rem; line-height: 1.8;
    padding: 16px; background: #161b22; border-radius: 10px; border: 1px solid #30363d;
}
.ans-box strong { color: #ffffff; }
.ans-box h1,.ans-box h2,.ans-box h3,.ans-box p,.ans-box li { color: #e6edf3; }
[data-testid="stChatMessage"] p { color: #e6edf3 !important; }
[data-testid="stChatMessage"] li { color: #e6edf3 !important; }
[data-testid="stChatMessage"] strong { color: #fff !important; }
[data-testid="stChatMessage"] h1,[data-testid="stChatMessage"] h2,[data-testid="stChatMessage"] h3 { color: #e6edf3 !important; }
</style>
""", unsafe_allow_html=True)

# ── State ───────────────────────────────────────────────────

for k, v in {"messages": [], "pipeline": None, "ingested": False}.items():
    if k not in st.session_state:
        st.session_state[k] = v


def get_pipeline():
    if st.session_state.pipeline is None:
        from src.config import load_settings
        from src.rag_pipeline import RAGPipeline
        settings = load_settings()
        settings.knowledge_graph.enabled = False
        st.session_state.pipeline = RAGPipeline(settings)
    return st.session_state.pipeline


def run_async(coro):
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


def show_steps(steps):
    html = ""
    for s in steps:
        icon = "✅" if s["ok"] else "⏳"
        html += f'<div class="step-row"><div class="step-num">{s["n"]}</div><div class="step-name">{s["name"]}</div><span>{icon}</span><div class="step-detail">{s["txt"]}</div></div>'
    st.markdown(html, unsafe_allow_html=True)


def show_sources(sources):
    for i, s in enumerate(sources, 1):
        badge = f'<span class="src-badge">相关度 {s["score"]:.4f}</span>' if s.get("score") else ""
        link = f'<a href="{s["url"]}" target="_blank" style="color:#667eea;">🔗 原文</a>' if s.get("url") else ""
        st.markdown(f'<div class="src-card"><div class="src-title">[{i}] {s["title"]}</div><div class="src-meta">{link} {badge}</div><div class="src-text">{s["content"][:400]}...</div></div>', unsafe_allow_html=True)


# ── Sidebar ─────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📥 数据导入")

    PRESETS = {
        "RAG 原理 (菜鸟教程)": "https://www.runoob.com/ai-agent/retrieval-augmented-generation.html",
        "16种RAG方案 (博客园)": "https://www.cnblogs.com/yupi/p/19914426",
    }
    sel = st.multiselect("预设数据源", list(PRESETS.keys()), default=list(PRESETS.keys()))
    custom = st.text_area("自定义 URL（每行一个）", placeholder="https://...", height=80)

    if st.button("🚀 开始导入", type="primary", use_container_width=True):
        urls = [PRESETS[k] for k in sel]
        if custom.strip():
            urls.extend(u.strip() for u in custom.strip().split("\n") if u.strip())
        if urls:
            with st.spinner(f"正在导入 {len(urls)} 个页面..."):
                try:
                    count = run_async(get_pipeline().ingest_urls(urls))
                    st.session_state.ingested = True
                    st.success(f"✅ 索引了 {count} 个分块")
                except Exception as e:
                    st.error(f"❌ {e}")

    st.divider()
    st.markdown("## 📊 状态")
    if st.session_state.ingested:
        stats = get_pipeline().stats()
        c1, c2 = st.columns(2)
        c1.metric("向量数", stats.get("faiss_vectors", 0))
        c2.metric("BM25文档", stats.get("bm25_docs", 0))
        st.caption(f"Embedding: {stats.get('embedding_model', 'N/A')}")
        st.caption(f"LLM: {stats.get('llm_model', 'N/A')}")
    else:
        st.info("尚未导入数据")

    st.divider()
    if st.button("🗑️ 清除对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Main ────────────────────────────────────────────────────

st.markdown("## 🧠 Advanced RAG 知识问答")
st.caption("FAISS + BM25 混合检索 · BGE 向量化 · mimo-v2.5-pro 生成")

if not st.session_state.ingested:
    st.info("👈 请先在左侧导入数据源，然后开始提问")

# 历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🧠"):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            st.markdown(f'<div class="ans-box">{msg["content"]}</div>', unsafe_allow_html=True)
            if msg.get("steps"):
                with st.expander("⚙️ 检索过程"):
                    show_steps(msg["steps"])
            if msg.get("sources"):
                with st.expander(f"📚 来源 ({len(msg['sources'])} 篇)"):
                    show_sources(msg["sources"])

# 输入
if q := st.chat_input("输入你的问题...", disabled=not st.session_state.ingested):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(q)

    with st.chat_message("assistant", avatar="🧠"):
        pipe = get_pipeline()
        steps = []

        def add(n, name, txt):
            steps.append({"n": n, "name": name, "txt": txt, "ok": True})
            show_steps(steps)

        # 1. 向量化
        add(1, "向量化", f"问题 → {pipe.embedder.dimension} 维向量")

        # 2. Dense
        q_emb = pipe.embedder.embed_query(q)
        dr = pipe.faiss_store.search(q_emb, top_k=10)
        add(2, "Dense 检索", f"FAISS Top-{len(dr)}")

        # 3. Sparse
        sr = pipe.bm25.search(q, top_key=10) if False else pipe.bm25.search(q, top_k=10)
        add(3, "Sparse 检索", f"BM25 Top-{len(sr)}")

        # 4. RRF
        hr = pipe.hybrid.search(q_emb, q, top_k=5)
        add(4, "RRF 融合", f"Dense(0.7)+BM25(0.3) → Top-{len(hr)}")

        # 5. LLM
        add(5, "LLM 生成", "mimo-v2.5-pro 生成中...")

        # 调用 RAG
        t0 = time.time()
        result = run_async(pipe.query_async(q, top_k=5))
        dt = time.time() - t0

        steps[-1]["txt"] = f"完成，{dt:.1f}s"
        show_steps(steps)

        # 回答
        st.markdown(f'<div class="ans-box">{result.answer}</div>', unsafe_allow_html=True)
        st.caption(f"⏱️ {dt:.1f}s | {len(result.sources)} 篇文档")

        # 来源
        srcs = [{"title": c.title or c.source, "url": c.url, "content": c.content, "score": s}
                for c, s in zip(result.sources, result.scores)]
        if srcs:
            with st.expander(f"📚 来源 ({len(srcs)} 篇)"):
                show_sources(srcs)

        # 存历史
        st.session_state.messages.append({
            "role": "assistant", "content": result.answer,
            "sources": srcs, "steps": steps,
        })
