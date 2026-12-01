"""Streamlit 화면: 사이드바 진행도 / 질문 탭 / 인물 행적 탭 (CLAUDE.md §5.4, §7 단계 6).

    streamlit run app.py

화면에 보내는 데이터는 모두 서버에서 cutoff(읽은 장의 마지막 문단 seq)로 거른다(불변 규칙 7).
화면용 데이터 가공은 `spoiler_rag/views.py`에 있다(Streamlit 없이 테스트).
"""

from __future__ import annotations

import streamlit as st

from spoiler_rag.answer import Answer, SpoilerSafeRAG
from spoiler_rag.config import (
    CHARACTERS_PATH,
    EXAMPLE_QUESTIONS_PATH,
    LOG_PATH,
    NOVEL_PATH,
    PATHS,
    PROGRESS_PATH,
    SUMMARIES_PATH,
    USAGE_LOG_PATH,
)
from spoiler_rag.index import DenseSource
from spoiler_rag.llm import DEFAULT_MODEL, try_create_claude
from spoiler_rag.models import CHANNEL_LABELS, Turn
from spoiler_rag.store import ProgressStore
from spoiler_rag.usage import UsageLogger
from spoiler_rag.views import (
    MENTION_LABELS,
    character_timeline,
    escape_markdown,
    examples_for,
    load_examples,
    option_label,
    reveal_notes,
    search_info,
)

USER_ID = "local"

st.set_page_config(page_title="Spoiler-safe 소설 도우미", page_icon="📖", layout="wide")


@st.cache_resource
def load_rag() -> SpoilerSafeRAG:
    generator, _ = load_generator()
    # 임베딩 인덱스(prepare --embed로 만든 Chroma)와 OPENAI_API_KEY가 있으면 신경망 임베딩을, 없으면 BM25만 쓴다.
    dense = DenseSource.openai(PATHS.chroma_dir, usage=UsageLogger(USAGE_LOG_PATH))
    return SpoilerSafeRAG.build(
        NOVEL_PATH,
        CHARACTERS_PATH,
        generator=generator,
        log_path=LOG_PATH,
        summaries_path=SUMMARIES_PATH,
        dense=dense,
    )


@st.cache_resource
def load_generator():
    return try_create_claude(DEFAULT_MODEL, usage=UsageLogger(USAGE_LOG_PATH))


@st.cache_data
def load_example_questions():
    return load_examples(EXAMPLE_QUESTIONS_PATH)


rag = load_rag()
generator, generator_reason = load_generator()
store = ProgressStore(PROGRESS_PATH)
corpus = rag.corpus
characters = rag.characters

ss = st.session_state
ss.setdefault("history", [])  # list[dict]: {"turn": Turn, "answer": Answer}
ss.setdefault("pending", None)
ss.setdefault("timeline_char", None)

first = corpus.chapters[0]
saved = store.get(USER_ID, corpus.series_id)
try:
    # 원문이 바뀌었을 수 있으므로 저장된 위치의 sequence를 현재 코퍼스 기준으로 다시 계산한다.
    saved = rag.progress_for(saved.book_number, saved.chapter_number, USER_ID) if saved else None
except KeyError:
    saved = None
saved = saved or rag.progress_for(first.book_number, first.chapter_number, USER_ID)


def is_read(book: int, chapter: int) -> bool:
    """이미 읽은 장인지. 읽지 않은 장의 제목은 스포일러가 될 수 있어 숨긴다."""
    return (book, chapter) <= (saved.book_number, saved.chapter_number)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("📖 읽은 위치")
    st.caption(corpus.series_title)

    book_titles = dict(corpus.books())
    book_numbers = list(book_titles)
    book = st.selectbox(
        "권",
        book_numbers,
        index=book_numbers.index(saved.book_number),
        format_func=lambda b: f"{b}권 · {book_titles[b]}" if b <= saved.book_number and book_titles[b] else f"{b}권",
    )
    chapters = corpus.chapters_of(book)
    chapter_numbers = [c.chapter_number for c in chapters]
    chapter_titles = {c.chapter_number: c.chapter_title for c in chapters}
    default_ch = saved.chapter_number if book == saved.book_number else chapter_numbers[0]
    chapter = st.selectbox(
        "장 (이 장까지 읽음)",
        chapter_numbers,
        index=chapter_numbers.index(default_ch) if default_ch in chapter_numbers else 0,
        format_func=lambda n: f"{n}장 · {chapter_titles[n]}" if is_read(book, n) and chapter_titles[n] else f"{n}장",
    )

    progress = rag.progress_for(book, chapter, USER_ID)
    if (progress.book_number, progress.chapter_number) != (saved.book_number, saved.chapter_number):
        store.set(progress)
        if progress.current_sequence < saved.current_sequence:
            # 진행도를 뒤로 돌리면 이후 범위에서 생성된 대화를 제거한다 (메모리 스포일러 방지).
            before = len(ss.history)
            ss.history = [h for h in ss.history if h["turn"].cutoff <= progress.current_sequence]
            removed = before - len(ss.history)
            if removed:
                st.toast(f"읽은 위치가 앞당겨져 이후 범위에서 나눈 대화 {removed}건을 숨겼어요.")
        st.rerun()

    st.progress(
        progress.current_sequence / corpus.max_sequence,
        text=f"허용 범위: 문단 1–{progress.current_sequence} / 전체 {corpus.max_sequence}",
    )

    # 읽은 위치까지 등장한 인물 수만 보여 준다(전체 인물 수도 이후 전개의 단서가 될 수 있다).
    options = characters.character_options(progress.current_sequence)
    if characters:
        source = "지정한 사전" if PATHS.manual_characters else "소설에서 자동 추출"
        st.caption(f"인물 사전: {source} · 지금까지 등장한 인물 {len(options)}명")
    else:
        st.warning(
            "인물 사전이 아직 없어 인물 인식 기능이 꺼져 있어요. 검색·요약은 그대로 동작합니다.",
            icon="ℹ️",
        )

    channels = " + ".join(CHANNEL_LABELS[c] for c in rag.retriever.available_channels)
    st.caption(f"검색 방식: {channels}")
    if rag.retriever.dense is None:
        st.caption(f"신경망 임베딩 꺼짐: {rag.retriever.dense_note}")

    st.divider()
    use_llm = st.toggle(
        "Claude로 답변 생성",
        value=generator is not None,
        disabled=generator is None,
        help=f"모델: {DEFAULT_MODEL}",
    )
    if generator is None:
        st.caption(f"{generator_reason} 검색된 근거 문단만 표시합니다.")

    if st.button("대화 지우기", width="stretch"):
        ss.history = []
        st.rerun()


# --------------------------------------------------------------- 질문 탭
def render_search_info(answer: Answer) -> None:
    """답변 아래 "검색 정보": 유형·의도, 인식한 인물, 채널별 근거 수, 근거마다 위치·채널·mention type."""
    # 앱 시작 때부터 꺼진 채널은 사이드바에 이미 적혀 있으므로, 질문 중에 실패한 경우만 사유를 보인다.
    info = search_info(answer, characters, retrieval_note=rag.retriever.dense is not None)
    st.caption(
        f"유형: **{info.query_type}** · {info.mode} · 근거 {len(info.rows)}개"
        + (f" · 검색: {info.channels}" if info.channels else "")
    )
    for note in info.notes:
        st.caption(f"⚠️ {note}")
    if not (info.rows or info.intent):
        return
    with st.expander("검색 정보"):
        lines = []
        if info.intent:
            lines.append(f"- 질문 의도: {info.intent}")
        if info.characters:
            lines.append(f"- 인식한 인물: {', '.join(info.characters)}")
        if info.unknown:
            lines.append(f"- 모르는 이름: {info.unknown}")
        if info.searched_question:
            lines.append(f"- 검색에 쓴 질문: “{escape_markdown(info.searched_question)}”")
        if info.channel_counts:
            lines.append("- 채널별 근거 수: " + ", ".join(f"{k} {n}" for k, n in info.channel_counts))
        if info.kind_counts:
            lines.append("- 근거 종류: " + ", ".join(f"{k} {n}" for k, n in info.kind_counts))
        st.markdown("\n".join(lines))
        if info.neighbors:
            st.caption("가까운 의도 예시: " + " / ".join(info.neighbors))
        if info.rows:
            st.dataframe(
                [
                    {"근거": r.chunk_id, "위치": r.location, "종류": r.kind, "채널": r.channels, "인물 표기": r.mention_types}
                    for r in info.rows
                ],
                hide_index=True,
                width="stretch",
            )
    if answer.evidence:
        with st.expander("근거 원문"):
            for c in answer.evidence:
                st.markdown(f"**{c.location_label}** `{c.chunk_id}`")
                st.markdown(escape_markdown(c.text))


def render_answer(answer: Answer) -> None:
    st.markdown(answer.text)
    render_search_info(answer)


def question_tab(question: str | None) -> None:
    st.caption(f"**{progress.label}**까지 읽은 내용만 검색하고 답해요.")
    messages = st.container()
    with messages:
        for item in ss.history:
            with st.chat_message("user"):
                st.markdown(item["turn"].question)
            with st.chat_message("assistant"):
                render_answer(item["answer"])

    if not ss.history and not question:
        examples = examples_for(load_example_questions(), corpus.series_id, progress, characters)
        if examples:
            st.write("예시 질문")
            cols = st.columns(2)
            for i, example in enumerate(examples):
                if cols[i % 2].button(
                    example.question, key=f"example-{i}", width="stretch", help=example.scenario or None
                ):
                    ss.pending = example.question
                    st.rerun()

    if not question:
        return
    with messages:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("읽은 범위에서 찾는 중…"):
                answer = rag.ask(
                    question,
                    progress,
                    history=[h["turn"] for h in ss.history],
                    use_llm=use_llm,
                )
            render_answer(answer)
    ss.history.append(
        {
            "turn": Turn(question, answer.text, answer.cutoff, [c.chunk_id for c in answer.evidence]),
            "answer": answer,
        }
    )


# ------------------------------------------------------------ 인물 행적 탭
def timeline_tab() -> None:
    """선택한 인물의 장별 노트(시간순)와, 장마다 그 인물이 나온 문단 원문. LLM 호출 없음."""
    cutoff = progress.current_sequence
    if not options:
        st.info("아직 읽은 범위에 등장한 인물이 없거나, 인물 사전이 없어요.")
        return
    ids = [o.id for o in options]
    by_id = {o.id: o for o in options}
    # 읽은 위치가 바뀌어 목록이 달라지면 위젯이 새로 만들어지므로, 고른 인물을 직접 기억해 둔다.
    index = ids.index(ss.timeline_char) if ss.timeline_char in by_id else 0
    char_id = st.selectbox(
        "인물 (지금까지 등장한 인물, 많이 나온 순)",
        ids,
        index=index,
        format_func=lambda i: option_label(by_id[i]),
    )
    ss.timeline_char = char_id
    option = by_id[char_id]
    timeline = character_timeline(characters, corpus, char_id, cutoff)

    n_paragraphs = sum(len(t.paragraphs) for t in timeline)
    st.caption(
        f"{progress.label}까지 **{escape_markdown(option.name)}**이(가) 나온 장 {len(timeline)}개 · "
        f"문단 {n_paragraphs}개. 노트는 인물 사전을 만들 때 장마다 그 장까지의 본문만 보고 적은 것이에요."
    )
    for note in reveal_notes(characters, corpus, char_id, cutoff):
        st.caption(f"🔗 {note}")

    for item in timeline:
        st.markdown(f"**{escape_markdown(item.label)}**")
        if item.notes:
            st.markdown("\n".join(f"- {escape_markdown(n)}" for n in item.notes))
        else:
            st.caption("이 장의 노트 없음")
        if item.paragraphs:
            with st.expander(f"이 장에서 나온 문단 {len(item.paragraphs)}개"):
                for p in item.paragraphs:
                    kinds = ", ".join(MENTION_LABELS.get(t, t) for t in p.types)
                    st.caption(f"`{p.chunk_id}` · {kinds}")
                    st.markdown(p.markdown)


st.title("Spoiler-safe 소설 도우미")
# 입력창은 탭 밖(본문 최상위)에서 만들어 화면 아래에 고정한다. 탭 안에 두면 본문 속 입력창(inline)이 되는데,
# 첫 답변 뒤 다음 질문을 받지 못하는 문제가 있었다(2026-12-01 사용자 보고). 답변은 질문 탭에 쌓인다.
question = st.chat_input("읽은 부분에 대해 무엇이든 물어보세요")
if not question and ss.pending:
    question, ss.pending = ss.pending, None

tab_question, tab_timeline = st.tabs(["💬 질문", "👤 인물 행적"])
with tab_question:
    question_tab(question)
with tab_timeline:
    timeline_tab()
