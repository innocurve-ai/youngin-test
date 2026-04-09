"""PDF 기반 멀티유저 멀티세션 RAG 챗봇.

- Supabase URL/Key는 Streamlit Cloud Secrets 또는 환경변수에서 읽습니다.
- OpenAI / Anthropic / Gemini API Key는 사용자별로 사이드바에서 직접 입력받습니다.
- SQL은 동일 폴더의 multi-users-ref.sql을 먼저 실행해야 합니다.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
import uuid
from datetime import datetime
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

try:
    from langchain_anthropic import ChatAnthropic
except Exception:
    ChatAnthropic = None

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except Exception:
    ChatGoogleGenerativeAI = None


def _repo_root() -> str:
    """현재 파일 기준 저장소 루트를 반환합니다."""
    here = os.path.abspath(__file__)
    return os.path.dirname(os.path.dirname(os.path.dirname(here)))


load_dotenv(os.path.join(_repo_root(), ".env"))


# ---------- logging ----------
os.makedirs("logs", exist_ok=True)
log_filename = os.path.join("logs", f"multi_users_rag_{datetime.now():%Y%m%d}.log")
logger = logging.getLogger("multi_users_rag")
logger.setLevel(logging.WARNING)
_fh = logging.FileHandler(log_filename, encoding="utf-8")
_fh.setLevel(logging.WARNING)
_fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s"))
if not logger.handlers:
    logger.addHandler(_fh)
for noisy in ("httpx", "httpcore", "urllib3", "openai", "langchain"):
    logging.getLogger(noisy).setLevel(logging.CRITICAL)


st.set_page_config(page_title="PDF 기반 멀티유저 멀티세션 RAG 챗봇", page_icon="💬", layout="wide")

st.markdown(
    """
    <style>
    h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
    h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
    h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
    .stChatMessage { border-radius: 12px; padding: 0.8rem; }
    .stButton > button {
        background-color: #ff69b4 !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
    }
    .stButton > button:hover { background-color: #ff85c1 !important; }
    .header-title {
        font-size: 2.4rem !important;
        font-weight: bold !important;
        text-align: center !important;
        line-height: 1.2 !important;
        margin: 0 !important;
        padding: 0.4rem 0 !important;
    }
    .header-title .blue { color: #1f77b4 !important; }
    .header-title .yellow { color: #ffd700 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="header-title"><span class="blue">PDF 기반 멀티유저</span> '
    '<span class="yellow">멀티세션 RAG 챗봇</span></div>',
    unsafe_allow_html=True,
)

ANSWER_FORMAT_INSTRUCTION = (
    "답변은 주제에 맞게 헤딩(# ## ###)으로 구조화해 주세요. "
    "한국어 존대말로 완전한 문장으로 서술하세요. "
    "구분선(---, ===, ___), 취소선(~~), 출처·참조 표시 문구는 사용하지 마세요."
)
SYSTEM_BASE = (
    "당신은 업로드된 문서와 대화 맥락을 바탕으로 정확하게 답하는 AI 비서입니다. "
    "근거가 없으면 모른다고 말하세요. "
)


def remove_separators(text: str) -> str:
    """취소선·구분선 제거 및 빈 줄 정리."""
    text = re.sub(r"~~(.*?)~~", r"\1", text)
    text = re.sub(r"^[-]{3,}\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^[=]{3,}\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^[_]{3,}\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def get_supabase() -> Client:
    """Supabase 클라이언트를 생성합니다."""
    url = os.getenv("SUPABASE_URL", "").strip()
    key = (
        os.getenv("SUPABASE_ANON_KEY", "").strip()
        or os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    )
    if not url or not key:
        raise RuntimeError("SUPABASE_URL/SUPABASE_ANON_KEY(또는 SERVICE_ROLE_KEY) 환경변수가 필요합니다.")
    return create_client(url, key)


def hash_password(raw_password: str, salt: str) -> str:
    """PBKDF2 기반 패스워드 해시를 생성합니다."""
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        raw_password.encode("utf-8"),
        salt.encode("utf-8"),
        120_000,
    )
    return digest.hex()


def sanitize_login_id(login_id: str) -> str:
    """로그인 ID를 정규화합니다."""
    return login_id.strip().lower()


def create_user(sb: Client, login_id: str, password: str, salt: str) -> tuple[bool, str]:
    """회원가입을 수행합니다."""
    normalized = sanitize_login_id(login_id)
    if not normalized or len(normalized) < 3:
        return False, "아이디는 3자 이상이어야 합니다."
    if len(password) < 6:
        return False, "비밀번호는 6자 이상이어야 합니다."

    exists = sb.table("app_users").select("id").eq("login_id", normalized).limit(1).execute()
    if exists.data:
        return False, "이미 존재하는 아이디입니다."

    sb.table("app_users").insert(
        {
            "id": str(uuid.uuid4()),
            "login_id": normalized,
            "password_hash": hash_password(password, salt),
        }
    ).execute()
    return True, "회원가입이 완료되었습니다."


def login_user(sb: Client, login_id: str, password: str, salt: str) -> tuple[bool, dict[str, str] | None]:
    """로그인을 수행합니다."""
    normalized = sanitize_login_id(login_id)
    row = sb.table("app_users").select("id,login_id,password_hash").eq("login_id", normalized).limit(1).execute()
    if not row.data:
        return False, None
    user = row.data[0]
    if user["password_hash"] != hash_password(password, salt):
        return False, None
    return True, {"id": user["id"], "login_id": user["login_id"]}


def get_embeddings(openai_key: str) -> OpenAIEmbeddings:
    """OpenAI 임베딩(1536차원)을 생성합니다."""
    return OpenAIEmbeddings(api_key=openai_key)


def build_chat_model(model_name: str, temperature: float, api_keys: dict[str, str]) -> Any:
    """선택한 모델명에 맞춰 LLM 인스턴스를 생성합니다."""
    if model_name.startswith("gpt-"):
        return ChatOpenAI(model=model_name, temperature=temperature, streaming=True, api_key=api_keys["openai"])
    if model_name.startswith("claude-"):
        if ChatAnthropic is None:
            raise RuntimeError("langchain-anthropic 패키지가 설치되지 않았습니다.")
        return ChatAnthropic(
            model=model_name,
            temperature=temperature,
            streaming=True,
            anthropic_api_key=api_keys["anthropic"],
        )
    if model_name.startswith("gemini-"):
        if ChatGoogleGenerativeAI is None:
            raise RuntimeError("langchain-google-genai 패키지가 설치되지 않았습니다.")
        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            google_api_key=api_keys["gemini"],
        )
    raise RuntimeError(f"지원하지 않는 모델입니다: {model_name}")


def ensure_draft_session_row(sb: Client, user_id: str, session_id: str) -> None:
    """현재 사용자 소유의 draft 세션을 생성합니다."""
    res = (
        sb.table("chat_sessions")
        .select("id")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    if res.data:
        return
    sb.table("chat_sessions").insert(
        {
            "id": session_id,
            "user_id": user_id,
            "title": "(미저장)",
            "is_saved": False,
        }
    ).execute()


def list_saved_sessions(sb: Client, user_id: str) -> list[dict[str, Any]]:
    """저장된 세션 목록을 사용자 단위로 조회합니다."""
    res = (
        sb.table("chat_sessions")
        .select("id,title,created_at")
        .eq("user_id", user_id)
        .eq("is_saved", True)
        .order("created_at", desc=True)
        .execute()
    )
    return list(res.data or [])


def load_messages_for_session(sb: Client, user_id: str, session_id: str) -> list[dict[str, str]]:
    """세션 메시지를 로드합니다."""
    session_row = (
        sb.table("chat_sessions")
        .select("id")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    if not session_row.data:
        raise RuntimeError("해당 세션에 접근 권한이 없습니다.")

    res = (
        sb.table("chat_messages")
        .select("role,content,msg_index")
        .eq("session_id", session_id)
        .order("msg_index")
        .execute()
    )
    return [{"role": row["role"], "content": row["content"]} for row in (res.data or [])]


def sync_messages_to_db(sb: Client, session_id: str, messages: list[dict[str, str]]) -> None:
    """메시지 스냅샷을 DB로 동기화합니다."""
    sb.table("chat_messages").delete().eq("session_id", session_id).execute()
    if not messages:
        return
    rows = [
        {"session_id": session_id, "role": m["role"], "content": m["content"], "msg_index": i}
        for i, m in enumerate(messages)
    ]
    sb.table("chat_messages").insert(rows).execute()


def delete_unsaved_session_if_any(sb: Client, user_id: str, session_id: str | None) -> None:
    """현재 사용자 소유 draft 세션만 삭제합니다."""
    if not session_id:
        return
    res = (
        sb.table("chat_sessions")
        .select("is_saved")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    if res.data and res.data[0]["is_saved"] is False:
        sb.table("chat_sessions").delete().eq("id", session_id).execute()


def retrieve_by_rpc(
    sb: Client,
    embeddings: OpenAIEmbeddings,
    query: str,
    user_id: str,
    session_id: str,
    k: int = 8,
) -> list[Document]:
    """사용자+세션 범위로 벡터 검색을 수행합니다."""
    qv = embeddings.embed_query(query)
    try:
        res = sb.rpc(
            "match_vector_documents",
            {
                "query_embedding": qv,
                "match_count": k,
                "filter_user_id": user_id,
                "filter_session_id": session_id,
            },
        ).execute()
    except Exception:
        res = sb.rpc(
            "match_vector_documents",
            {
                "query_embedding": "[" + ",".join(str(float(x)) for x in qv) + "]",
                "match_count": k,
                "filter_user_id": user_id,
                "filter_session_id": session_id,
            },
        ).execute()

    docs: list[Document] = []
    for row in res.data or []:
        meta = dict(row.get("metadata") or {})
        meta["file_name"] = row.get("file_name")
        docs.append(Document(page_content=row.get("content") or "", metadata=meta))
    return docs


def insert_vector_chunks(
    sb: Client,
    embeddings: OpenAIEmbeddings,
    user_id: str,
    session_id: str,
    chunks: list[Document],
    batch_size: int = 10,
) -> None:
    """문서 청크를 임베딩 후 vector_documents에 삽입합니다."""
    texts = [chunk.page_content for chunk in chunks]
    for i in range(0, len(texts), batch_size):
        part_chunks = chunks[i : i + batch_size]
        part_texts = texts[i : i + batch_size]
        part_embeddings = embeddings.embed_documents(part_texts)
        rows = []
        for doc, emb in zip(part_chunks, part_embeddings, strict=True):
            rows.append(
                {
                    "user_id": user_id,
                    "session_id": session_id,
                    "content": doc.page_content,
                    "file_name": str(doc.metadata.get("file_name", "uploaded.pdf")),
                    "metadata": {k: v for k, v in doc.metadata.items() if k != "file_name"},
                    "embedding": emb,
                }
            )
        try:
            sb.table("vector_documents").insert(rows).execute()
        except Exception:
            str_rows = []
            for row in rows:
                changed = dict(row)
                changed["embedding"] = "[" + ",".join(str(float(x)) for x in changed["embedding"]) + "]"
                str_rows.append(changed)
            sb.table("vector_documents").insert(str_rows).execute()


def process_pdfs_to_supabase(
    sb: Client,
    embeddings: OpenAIEmbeddings,
    user_id: str,
    session_id: str,
    uploaded_files: list[Any],
) -> None:
    """업로드 PDF를 청크/임베딩하여 DB에 저장합니다."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    all_docs: list[Document] = []

    for uploaded in uploaded_files:
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.getvalue())
                temp_path = tmp.name
            loader = PyPDFLoader(temp_path)
            pages = loader.load()
            chunks = splitter.split_documents(pages)
            file_name = getattr(uploaded, "name", "uploaded.pdf") or "uploaded.pdf"
            for chunk in chunks:
                chunk.metadata = dict(chunk.metadata)
                chunk.metadata["file_name"] = file_name
            all_docs.extend(chunks)
            os.unlink(temp_path)
        except Exception as exc:
            logger.error("PDF 처리 실패: %s", exc)
            st.error(f"파일 처리 실패: {exc}")

    if not all_docs:
        st.warning("처리된 문서가 없습니다.")
        return

    ensure_draft_session_row(sb, user_id, session_id)
    insert_vector_chunks(sb, embeddings, user_id, session_id, all_docs)
    st.session_state.processed_files = list(
        dict.fromkeys(st.session_state.get("processed_files", []) + [f.name for f in uploaded_files])
    )
    st.success("PDF 처리 및 벡터 저장이 완료되었습니다.")


def build_context_prompt(query: str, memory: list[dict[str, str]]) -> str:
    """최근 대화 맥락을 질의 앞에 결합합니다."""
    if not memory:
        return query
    lines = []
    for msg in memory[-10:]:
        label = "사용자" if msg["role"] == "user" else "AI"
        lines.append(f"{label}: {msg['content'][:220]}")
    return "이전 대화 맥락:\n" + "\n".join(lines) + f"\n\n현재 질문: {query}"


def reset_screen(sb: Client, user_id: str) -> None:
    """화면을 초기화하고 미저장 세션을 정리합니다."""
    delete_unsaved_session_if_any(sb, user_id, st.session_state.runtime_session_id)
    st.session_state.runtime_session_id = str(uuid.uuid4())
    st.session_state.chat_history = []
    st.session_state.processed_files = []
    st.session_state._session_select_prev = None


def generate_short_text(
    model_name: str,
    api_keys: dict[str, str],
    prompt: str,
    temperature: float = 0.4,
) -> str:
    """스트리밍이 아닌 짧은 텍스트 생성 유틸."""
    if model_name.startswith("gpt-"):
        model = ChatOpenAI(model=model_name, temperature=temperature, streaming=False, api_key=api_keys["openai"])
    elif model_name.startswith("claude-"):
        if ChatAnthropic is None:
            raise RuntimeError("langchain-anthropic 패키지가 필요합니다.")
        model = ChatAnthropic(
            model=model_name,
            temperature=temperature,
            streaming=False,
            anthropic_api_key=api_keys["anthropic"],
        )
    else:
        if ChatGoogleGenerativeAI is None:
            raise RuntimeError("langchain-google-genai 패키지가 필요합니다.")
        model = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            google_api_key=api_keys["gemini"],
        )
    resp = model.invoke(prompt)
    content = resp.content if hasattr(resp, "content") else str(resp)
    return remove_separators(str(content))


def copy_vectors_between_sessions(sb: Client, source_session_id: str, target_session_id: str) -> None:
    """세션 벡터 문서를 신규 세션으로 복제합니다."""
    rows = sb.table("vector_documents").select("*").eq("session_id", source_session_id).execute().data or []
    if not rows:
        return
    for i in range(0, len(rows), 10):
        part = rows[i : i + 10]
        to_insert = []
        for row in part:
            emb = row.get("embedding")
            if emb is not None and not isinstance(emb, (str, list)):
                emb = list(emb)
            to_insert.append(
                {
                    "user_id": row["user_id"],
                    "session_id": target_session_id,
                    "content": row["content"],
                    "file_name": row["file_name"],
                    "metadata": row.get("metadata") or {},
                    "embedding": emb,
                }
            )
        try:
            sb.table("vector_documents").insert(to_insert).execute()
        except Exception:
            fallback_rows = []
            for row in to_insert:
                changed = dict(row)
                if isinstance(changed.get("embedding"), list):
                    changed["embedding"] = "[" + ",".join(str(float(x)) for x in changed["embedding"]) + "]"
                fallback_rows.append(changed)
            sb.table("vector_documents").insert(fallback_rows).execute()


def insert_saved_session_snapshot(
    sb: Client,
    user_id: str,
    old_session_id: str,
    new_session_id: str,
    title: str,
    messages: list[dict[str, str]],
) -> None:
    """저장 완료 스냅샷 세션을 생성합니다."""
    prev = (
        sb.table("chat_sessions")
        .select("is_saved")
        .eq("id", old_session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    was_saved = bool(prev.data and prev.data[0]["is_saved"])
    sb.table("chat_sessions").insert(
        {
            "id": new_session_id,
            "user_id": user_id,
            "title": title,
            "is_saved": True,
        }
    ).execute()
    if messages:
        rows = [
            {
                "session_id": new_session_id,
                "role": msg["role"],
                "content": msg["content"],
                "msg_index": i,
            }
            for i, msg in enumerate(messages)
        ]
        sb.table("chat_messages").insert(rows).execute()
    copy_vectors_between_sessions(sb, old_session_id, new_session_id)
    if not was_saved:
        sb.table("chat_sessions").delete().eq("id", old_session_id).execute()


# ---------- state ----------
if "sb_client" not in st.session_state:
    st.session_state.sb_client = None

# 최초 실패 이후에도 매 실행마다 재연결을 시도하도록 처리
if st.session_state.sb_client is None:
    try:
        st.session_state.sb_client = get_supabase()
    except Exception as exc:
        st.session_state.sb_client = None
        st.error(str(exc))

if "runtime_session_id" not in st.session_state:
    st.session_state.runtime_session_id = str(uuid.uuid4())
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []
if "_session_select_prev" not in st.session_state:
    st.session_state._session_select_prev = None
if "current_user" not in st.session_state:
    st.session_state.current_user = None

sb: Client | None = st.session_state.sb_client
password_salt = os.getenv("APP_PASSWORD_SALT", "innocurve_default_salt_change_me")

with st.sidebar:
    st.markdown("### API Key 입력")
    api_openai = st.text_input("OpenAI API Key", type="password", key="openai_key_input")
    api_anthropic = st.text_input("Anthropic API Key", type="password", key="anthropic_key_input")
    api_gemini = st.text_input("Gemini API Key", type="password", key="gemini_key_input")

    api_keys = {
        "openai": api_openai.strip(),
        "anthropic": api_anthropic.strip(),
        "gemini": api_gemini.strip(),
    }
    if api_keys["openai"]:
        os.environ["OPENAI_API_KEY"] = api_keys["openai"]
    if api_keys["anthropic"]:
        os.environ["ANTHROPIC_API_KEY"] = api_keys["anthropic"]
    if api_keys["gemini"]:
        os.environ["GOOGLE_API_KEY"] = api_keys["gemini"]

    st.markdown("---")
    st.markdown("### 로그인 / 회원가입")
    login_id = st.text_input("Login ID", key="auth_login_id")
    login_pw = st.text_input("Password", type="password", key="auth_password")

    col_auth1, col_auth2 = st.columns(2)
    with col_auth1:
        if st.button("로그인"):
            if sb is None:
                st.error("Supabase 연결이 필요합니다.")
            else:
                ok, user_info = login_user(sb, login_id, login_pw, password_salt)
                if ok and user_info:
                    st.session_state.current_user = user_info
                    st.success(f"{user_info['login_id']} 님 로그인되었습니다.")
                    st.rerun()
                else:
                    st.error("아이디 또는 비밀번호가 올바르지 않습니다.")
    with col_auth2:
        if st.button("회원가입"):
            if sb is None:
                st.error("Supabase 연결이 필요합니다.")
            else:
                ok, msg = create_user(sb, login_id, login_pw, password_salt)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

    if st.session_state.current_user:
        st.caption(f"현재 사용자: {st.session_state.current_user['login_id']}")
        if st.button("로그아웃"):
            st.session_state.current_user = None
            st.session_state.runtime_session_id = str(uuid.uuid4())
            st.session_state.chat_history = []
            st.session_state.processed_files = []
            st.rerun()

if sb is None:
    st.stop()
if not st.session_state.current_user:
    st.info("사이드바에서 로그인 또는 회원가입 후 이용해 주세요.")
    st.stop()

user_id = st.session_state.current_user["id"]

with st.sidebar:
    st.markdown("---")
    st.markdown("### 세션 관리")

    session_options: dict[str, str] = {}
    try:
        for row in list_saved_sessions(sb, user_id):
            label = f"{row['title']} | {str(row['id'])[:8]}…"
            session_options[label] = row["id"]
    except Exception as exc:
        st.warning(f"세션 목록 로드 실패: {exc}")

    selected = st.selectbox("저장된 세션 선택", ["(선택 안 함)"] + list(session_options.keys()), key="sb_session_pick")
    if selected != st.session_state._session_select_prev:
        st.session_state._session_select_prev = selected
        if selected != "(선택 안 함)":
            session_id = session_options[selected]
            try:
                st.session_state.chat_history = load_messages_for_session(sb, user_id, session_id)
                st.session_state.runtime_session_id = session_id
                st.session_state.processed_files = []
                st.success("세션을 불러왔습니다.")
            except Exception as exc:
                st.error(f"세션 자동 로드 실패: {exc}")

    if st.button("세션로드"):
        if selected == "(선택 안 함)":
            st.warning("로드할 세션을 선택하세요.")
        else:
            session_id = session_options[selected]
            st.session_state.chat_history = load_messages_for_session(sb, user_id, session_id)
            st.session_state.runtime_session_id = session_id
            st.session_state.processed_files = []
            st.success("세션 로드 완료")

    if st.button("세션저장"):
        history = st.session_state.chat_history
        users = [m for m in history if m["role"] == "user"]
        assistants = [m for m in history if m["role"] == "assistant"]
        if not users or not assistants:
            st.warning("질문/답변이 최소 1회 이상 있어야 저장할 수 있습니다.")
        else:
            if not any(api_keys.values()):
                st.warning("세션 제목 생성을 위해 최소 1개 API Key가 필요합니다.")
            else:
                base_model = "gpt-4o-mini" if api_keys["openai"] else (
                    "claude-3-5-haiku-latest" if api_keys["anthropic"] else "gemini-2.0-flash"
                )
                prompt = (
                    f"사용자 첫 질문:\n{users[0]['content'][:1200]}\n\n"
                    f"첫 답변(일부):\n{assistants[0]['content'][:1200]}\n\n"
                    "위를 요약해 채팅 목록 제목을 한 줄로 출력하세요. 40자 이내 한국어."
                )
                try:
                    title = generate_short_text(base_model, api_keys, prompt, temperature=0.4)
                    title = title.split("\n")[0][:80] if title else "새 세션"
                    old_id = st.session_state.runtime_session_id
                    ensure_draft_session_row(sb, user_id, old_id)
                    sync_messages_to_db(sb, old_id, history)
                    new_id = str(uuid.uuid4())
                    insert_saved_session_snapshot(sb, user_id, old_id, new_id, title, history)
                    st.session_state.runtime_session_id = new_id
                    st.success(f"세션 저장 완료: {title}")
                    st.rerun()
                except Exception as exc:
                    st.error(f"세션 저장 실패: {exc}")

    if st.button("세션삭제"):
        if selected == "(선택 안 함)":
            st.warning("삭제할 세션을 선택하세요.")
        else:
            delete_id = session_options[selected]
            own = (
                sb.table("chat_sessions")
                .select("id")
                .eq("id", delete_id)
                .eq("user_id", user_id)
                .limit(1)
                .execute()
            )
            if not own.data:
                st.error("해당 세션을 삭제할 권한이 없습니다.")
            else:
                sb.table("chat_sessions").delete().eq("id", delete_id).execute()
                if st.session_state.runtime_session_id == delete_id:
                    st.session_state.runtime_session_id = str(uuid.uuid4())
                    st.session_state.chat_history = []
                    st.session_state.processed_files = []
                st.success("세션이 삭제되었습니다.")
                st.rerun()

    if st.button("화면초기화"):
        reset_screen(sb, user_id)
        st.success("화면 초기화 완료")
        st.rerun()

    if st.button("vectordb"):
        sid = st.session_state.runtime_session_id
        res = (
            sb.table("vector_documents")
            .select("file_name")
            .eq("user_id", user_id)
            .eq("session_id", sid)
            .execute()
        )
        names = sorted({row["file_name"] for row in (res.data or []) if row.get("file_name")})
        if names:
            st.caption("현재 세션 파일 목록")
            st.text("\n".join(names))
        else:
            st.info("현재 세션에 저장된 벡터 문서가 없습니다.")

    st.markdown("---")
    st.markdown("### PDF (RAG)")
    uploads = st.file_uploader("PDF 업로드", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed")
    if st.button("파일 처리하기"):
        if not uploads:
            st.warning("파일을 선택하세요.")
        elif not api_keys["openai"]:
            st.error("PDF 임베딩 저장에는 OpenAI API Key가 필요합니다.")
        else:
            with st.spinner("PDF 처리 및 임베딩 저장 중..."):
                embeddings = get_embeddings(api_keys["openai"])
                process_pdfs_to_supabase(sb, embeddings, user_id, st.session_state.runtime_session_id, list(uploads))

    st.markdown("---")
    st.markdown("### 모델 선택")
    available_models: list[str] = []
    if api_keys["openai"]:
        available_models.append("gpt-4o-mini")
    if api_keys["anthropic"]:
        available_models.append("claude-3-5-haiku-latest")
    if api_keys["gemini"]:
        available_models.append("gemini-2.0-flash")
    selected_model = st.selectbox(
        "LLM",
        available_models if available_models else ["(API Key를 입력하세요)"],
        index=0,
        key="selected_model",
    )

if not any([api_keys["openai"], api_keys["anthropic"], api_keys["gemini"]]):
    st.info("사이드바 상단에 OpenAI/Anthropic/Gemini 중 최소 1개 API Key를 입력해 주세요.")
    st.stop()

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"], unsafe_allow_html=True)

if user_input := st.chat_input("문서에 대해 질문해 보세요."):
    if selected_model == "(API Key를 입력하세요)":
        st.warning("먼저 API Key를 입력하세요.")
        st.stop()
    if not api_keys["openai"]:
        st.warning("현재 버전은 RAG 검색을 위해 OpenAI API Key가 필요합니다.")
        st.stop()

    ensure_draft_session_row(sb, user_id, st.session_state.runtime_session_id)
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    if len(st.session_state.chat_history) > 80:
        st.session_state.chat_history = st.session_state.chat_history[-80:]

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        answer = ""
        try:
            embeddings = get_embeddings(api_keys["openai"])
            docs = retrieve_by_rpc(
                sb,
                embeddings,
                user_input,
                user_id=user_id,
                session_id=st.session_state.runtime_session_id,
                k=8,
            )
            context = "\n\n".join(d.page_content for d in docs) if docs else ""
            context_query = build_context_prompt(user_input, st.session_state.chat_history[:-1])
            rag_prompt = (
                f"{SYSTEM_BASE}\n"
                "다음 문서 발췌를 우선 근거로 삼으세요(없으면 일반 지식으로 보완하되, 문서에 없으면 모른다고 하세요).\n\n"
                f"문서 발췌:\n{context}\n\n"
                f"{context_query}\n\n"
                f"{ANSWER_FORMAT_INSTRUCTION}"
            )

            llm = build_chat_model(selected_model, 0.7, api_keys)
            placeholder = st.empty()
            for chunk in llm.stream(rag_prompt):
                token = chunk.content if hasattr(chunk, "content") else str(chunk)
                answer += token
                placeholder.markdown(remove_separators(answer), unsafe_allow_html=True)
            answer = remove_separators(answer)
            placeholder.markdown(answer, unsafe_allow_html=True)

            if any(api_keys.values()):
                follow_prompt = (
                    f"사용자 질문: {user_input}\n\n답변 요약: {answer[:800]}\n\n"
                    "다음에 물어볼 수 있는 후속 질문을 정확히 3개만 만드세요. "
                    "각 줄은 '1. ', '2. ', '3. '로 시작하고 질문만 적으세요."
                )
                follow = generate_short_text(selected_model, api_keys, follow_prompt, temperature=0.9)
                extra = f"\n\n### 💡 다음에 물어볼 수 있는 질문들\n{follow}"
                answer = remove_separators(answer + extra)
                st.markdown(extra, unsafe_allow_html=True)

        except Exception as exc:
            logger.exception("답변 생성 실패")
            answer = f"오류가 발생했습니다: {exc}"
            st.error(answer)

        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        try:
            sync_messages_to_db(sb, st.session_state.runtime_session_id, st.session_state.chat_history)
        except Exception as exc:
            logger.warning("대화 저장 실패: %s", exc)
