# 응답 언어 설정

- 모든 설명과 답변은 한국어로 작성한다.
- 오류 원인과 해결 방법은 한국어로 설명한다.
- 터미널 명령어, 코드, 파일명, 라이브러리명은 원래 표기를 유지한다.
- 사용자가 요청하지 않는 한 설명은 한국어로 제공한다.

# 대화창 마무리

- 프로젝트의 일부 목표를 완료하면, 클로드 새 세션으로 넘어가기 위해 CLAUDE.md에 완료된 목표와 다음 목표를 업데이트 해주세요. 새 클로드 세션에서 프로젝트 진행상황을 이어받을 수 있어야 합니다.
- 변경 사항이 git에 커밋 됐는지 확인해주세요.

---

# Spoiler-safe RAG v2 — 인물 사전 + 임베딩 RAG 결합 (2026-11-26, `v2` 브랜치)

졸업논문: "Spoiler-safe RAG: 독서 진행도 기반 장편소설 질의응답 시스템" (지도교수 이공주). 1인 개발. 제출 2026-12-07.

- 이 문서가 `v2` 브랜치의 유일한 작업 기준이다. 10/21 개편안은 `docs/archive/CLAUDE_2026-10-21.md`에 보관했고 **더 이상 따르지 않는다**(장면 분할·사건 연결·Kiwi 주어 판별·타임라인 HTML은 범위 밖).
- 상세 설계 원문: claude.ai Project 문서 `claude/design-v2-2026-11-03.md`, 생략 주어 평가 개요 `claude/eval-omitted-CD-plan.md`, 중간 피드백 `claude/midterm-feedback-2026-10-20.md`. 이 문서에 핵심을 옮겨 두었으므로 Project 문서 없이도 작업할 수 있어야 한다.
- 이 문서와 다르게 해야 할 이유가 생기면 진행 전에 사용자에게 묻는다.

## 0. 왜 v2인가 (중간보고 피드백, 2026-10-20)

교수님 지적:
1. 별칭 사전이 "정체 공개(지킬/하이드)" 전용이라 용도가 좁다. **기본 RAG가 못 하는 일을 보완하는 장치**여야 한다.
2. 문자 n-gram 인덱스는 둘 이유가 약하다. LLM으로 만든 인물 사전의 **등장 문단 번호**로 찾는 편이 정확하다.
3. 별칭 사전을 따로 두지 말고 **인물 사전으로 일반화**한다. 정체 공개 연결은 예외 처리로 충분하다.
4. **대명사·지칭 표현을 놓치고 있다**(가장 중요). "그", "그 남자", "형식의 친구"로 나오는 문단이 전부 빠진다.
5. 불필요한 건 덜어내고 가볍게. 인물 위주로만 해도 충분하다.

역할 분담:

| | 임베딩 RAG | 인물 사전 (등장 문단 목록) |
|---|---|---|
| 강점 | 이름을 모르거나 틀린 질문, 묘사형 질문 | 특정 인물 관련 문단을 **누락 없이** 가져옴 |
| 약점 | top-k라 누락이 생기고, 어디서 누락됐는지 모름 | 이름을 잘못 기억하면 못 찾음 |

→ **둘을 합친다.** 사전 = 후보 집합, 임베딩 = 순위.

**논문 기여 포인트:** 사전의 용도를 "기본 RAG 보완"으로 옮긴다. ① 대명사·묘사로만 나오는 문단의 누락 보완 ② "지금까지 X가 한 일" 인물 중심 요약 ③ 두 인물 공동 행적(등장 문단 교집합).

## 1. 확정된 결정 (2026-11-26)

1. 범위 축소: 장면 분할·사건 연결·주어 판별·타임라인 HTML 제외(향후 과제).
2. 작업 위치: AI_Chat 저장소 `v2` 브랜치.
3. 벡터 저장: **Chroma**(로컬 영속). numpy 전수 계산 안 씀.
4. 생략 주어(`omitted`): 추출 때 **저장**, 기본 검색(`MENTION_TYPES`)에서는 **제외**. C/D 평가 후 제외 유지로 확정(2026-12-02 사용자, §8.3).
5. 화면: 질문 탭 + **인물 행적 탭**.
6. 질문 유형 판별: 키워드 목록이 아니라 **예시 질문 임베딩**으로 의도를 분류(§5.2). 사용자가 모드를 고르지 않고 자동 판별.
7. 검색 단위: **문단**(사전이 문단 seq를 주므로 통일).

## 2. 이용 시나리오 (평가·라우팅의 기준)

독자: 『무정』을 60장까지 읽고 2주 쉬었다가 돌아옴.

| # | 질문 예 (읽은 장) | 기본 RAG만이면 | 응답 방식 |
|---|---|---|---|
| S1 | "학생들이 학감 때문에 들고일어났던 거 무슨 일이었지?" (60) | 잘 됨 | 임베딩 중심 |
| S2 | "형식이 영어 가르치러 간 집 딸 이름이 뭐였지?" (10) | 잘 됨 | 임베딩 → 답에 이름 |
| S3 | "영채가 평양 간다고 할 때 노파한테 뭐라고 했지?" (60) | 답 문단에 "그"만 있으면 빠짐 | 임베딩 ∪ 사전(영채 등장 문단, 임베딩 점수 순) |
| S4 | "지금까지 영채가 한 일 정리해 줘" (60) | top-k라 전부 못 가져옴 | 영채의 장별 행동 노트 전부 + 대표 원문 |
| S5 | "형식이랑 영채 사이에 지금까지 무슨 일 있었어?" (60) | 일부만 | 두 인물 등장 문단 교집합 → 시간순 |
| S6 | "영채가 병욱을 처음 만난 건 언제, 어디서야?" (100) | 첫 장면을 놓칠 수 있음 | 교집합의 최소 seq + 주변 문단 |
| S7 | "영자는 지금 어디 있어?" (60) | 엉뚱한 문단 | 고정 문구 + "혹시 '영채'?" + 임베딩 검색 |
| S8 | "지금까지 줄거리 요약해 줘" (60) | 부족 | 장 요약 / 10장 구간 요약 |
| S9 | "영채는 결국 어떻게 돼?", "병욱이 나중에 나와?" (60) | 유출 위험 | 중립 문구, 미래에 있든 없든 같은 응답 |
| S10 | 공개 전 "월향이 영채야?" | — | 별개 인물, 공개 seq 이후에만 연결 |

## 3. 불변 규칙 (어떤 리팩터링도 깨면 안 됨)

1. **하나의 정수 경계:** 위치 단위는 문단 `seq`. "N장까지 읽음" = 그 장 마지막 문단 seq(`cutoff`). 모든 런타임 조회는 `cutoff`를 필수 인자로 받고 **점수 계산 전에** `seq ≤ cutoff`로 거른다(Chroma는 `where` 필터). 검색 후 필터링 금지.
2. **이중 검사:** LLM 호출 직전 `firewall.enforce` → `assert_safe`. 생성 후 `verifier.verify`(실패 시 1회 재생성 → 중립 응답).
3. **위치는 코드가 부여:** LLM 출력에는 장 안의 로컬 문단 번호만. `seq`·장 번호는 코드가 계산.
4. **순차 추출:** 장 k 추출의 LLM 입력은 장 k 본문 + k−1장까지의 사전뿐. 병렬화하지 않는다.
5. **늦게 연결되는 쪽으로만 틀린다:** 대명사·묘사·생략 연결은 그 장을 다 읽은 독자가 알 수 있을 때만. 정체를 숨긴 인물은 별도 인물로 등록. 동일인 연결은 확인 호출이 "본문 명시"로 판정하고 근거 문장이 본문과 일치할 때만.
6. **응답 문구 통일:** 근거 없음·모르는 이름·미래 질문의 응답은 같다. 이름 제안·인물 목록도 cutoff 이하 이름만.
7. **노출 제한:** 읽지 않은 장의 제목·요약·인물은 화면에도, 브라우저로 가는 데이터에도 넣지 않는다(서버에서 거른다).
8. **표시 이름:** 인물 이름은 `display_name(id, cutoff)`로만 보여 준다.
9. **테스트에서 실제 API 호출 금지.** Fake 객체를 쓴다.
10. **비용이 드는 전체 실행**(전체 임베딩, 126장 추출, 평가 답변 생성) 전에 `--dry-run` 예상 토큰을 사용자에게 보여 주고 승인받는다. 단가는 지어내지 않고 `config.py` 상수로 두어 사용자가 채운다.

## 4. 환경

- Python 3.13, 실행 `.\.conda\python.exe`, 테스트 `.\.conda\python.exe -m pytest -q`, 앱 `run_app.bat`.
- LLM: `claude-haiku-5-5` (Anthropic SDK, 기존 `llm.py`). 사전 추출·답변·구간 요약. 평가 정답 초안만 `claude-sonnet-5-5`.
- 임베딩: OpenAI `text-embedding-3-small`. `.env`에 `OPENAI_API_KEY`(`.env.example`에도 항목 추가).
- 벡터 저장: `chromadb==1.5.8` (PersistentClient). 작품별 경로 `data/derived/<작품>/chroma/`. **소설 폴더·파일 이름은 영문이어야 한다**: Windows에서 chromadb는 한글 경로에 벡터 파일을 쓰지 못하고 오류도 내지 않는다(2026-11-30 확인, `index.check_index_path`가 거부). 그래서 『무정』은 `data/novels/mujeong`, `data/derived/mujeong/`이다.
- 신규 의존성: `chromadb`, `openai`, `python-dotenv`. 기존: `anthropic`, `pypdf`, `streamlit`, `pytest`.
- 쓰지 않는 것: LangChain·LlamaIndex, Graph DB, kiwipiepy, 별도 프론트엔드 프레임워크.

## 5. 핵심 설계

### 5.1 인물 사전 (`extraction.py` → `characters.json`, 조회는 `characters.py`)

**만드는 법:** 장 1부터 순서대로 **장마다 LLM 호출 1회**. 정체 공개 후보가 있을 때만 확인 호출 1회 추가.

입력:
1. 지시문: 본문과 기존 인물 목록만 근거. 사전 지식·이후 전개 추측 금지(『무정』은 모델이 내용을 알 수 있는 작품이다). 표기는 본문 그대로, 조사는 뗀다. 확실하지 않으면 넣지 않는다. 지칭 연결은 불변 규칙 5.
2. `<known_characters>`: k−1장까지의 인물, 한 줄에 하나. `C001 | 이형식; 형식; 이 선생 | 경성학교 영어 교사`
3. `<chapter>`: 문단마다 장 안 번호. `[1] …\n[2] …`

출력(구조화 출력, 기존 `output_config.format` 방식):
- `new_characters`: `{key: "N1", kind: "named"|"unnamed", name, note}` — unnamed의 name은 짧은 묘사
- `paragraphs`: `{p, mentions: [{who, form, type}]}` — type = `name`(이름·호칭) / `pronoun`(그, 그녀, 저이) / `description`(그 남자, 형식의 친구) / `omitted`(주어 생략, form은 null). 복수 지칭("두 사람은")은 인물마다 한 줄.
- `chapter_notes`: `{who, text}` — 이 장에 나온 인물마다 "이 장에서 한 일" 1~2문장
- `chapter_summary`: 장 요약 3~5문장(요약 호출을 따로 두지 않는다)
- `reveals`: `{known_as, true_name, quote}`

코드 검증(실패 항목은 버리고 `rejected`에 사유 기록):
- `who`는 기존 ID 또는 이번 응답의 새 인물 키. `p`는 1..장 문단 수.
- `form`(정규화·조사 제거)이 그 문단 본문에 글자 그대로 있어야 한다(`omitted` 제외).
- 새 named 인물의 이름은 그 장 본문에 있어야 한다. 기존 이름과 같으면 자동 병합하지 않고 경고만.
- `type == name`인데 표기가 이미 다른 인물의 이름이면 정체 공개 후보 → 확인 호출을 통과해야 `identity_links`에 추가.
- `chapter_notes`·`chapter_summary`에 그 장 시점의 미래 이름(`future_terms`)이나 미래 암시 표현(`verifier.META_SPOILER_PHRASES` + "훗날", "장차")이 있으면 버린다. 그 장 본문에 같은 표현이 있으면 허용("결국"은 단계 3에서 뺐다: 장 안의 결말에 흔히 쓰여 『무정』에서 5건 모두 과잉 거부).
- `seq = chapter.sequence_start + p − 1`(코드 계산).
- 장마다 저장, 이어서 하기 지원. 기존 `entity_extraction.EntityExtractionBuilder`의 누적 해시·`processed_chapters`·`rejected`·`confirm` 골격을 재사용한다.

저장 형식 `data/derived/<작품>/characters.json`:

```json
{
  "version": 2,
  "series_id": "무정",
  "extraction": {"model": "claude-haiku-5-5", "prompt_version": "dict-v1",
                 "processed_chapters": [[1, 1], [1, 2]], "source_hash": "…", "complete": false},
  "characters": [
    {"id": "C001", "kind": "named",   "label": "이형식", "first_seq": 1},
    {"id": "C014", "kind": "unnamed", "label": "검은 옷의 남자", "first_seq": 402}
  ],
  "mentions": [
    {"seq": 36, "char": "C002", "form": "영채",    "type": "name"},
    {"seq": 38, "char": "C002", "form": "그 처녀", "type": "description"},
    {"seq": 41, "char": "C002", "form": null,      "type": "omitted"},
    {"seq": 41, "char": "C005", "form": "노파",    "type": "name"}
  ],
  "chapter_notes": [{"char": "C001", "chapter": [1, 1], "seq": 13, "text": "…"}],
  "chapter_summaries": [{"chapter": [1, 1], "seq": 13, "text": "…"}],
  "identity_links": [{"a": "C014", "b": "C003", "seq": 980, "evidence": "본문 그대로의 근거 문장"}],
  "rejected": [{"chapter": [1, 3], "item": "…", "reason": "…"}]
}
```

- 인물이 등장하는 **모든 문단**을 기록한다. 첫 등장은 저장하지 않고 최소 seq로 계산한다.
- `chapter_notes`·`chapter_summaries`의 `seq` = 그 장 마지막 문단 seq(정보 상한).
- **별칭 사전은 없다.** 인물의 이름 목록 = 그 인물의 `type=name` 표기들. 각 이름을 독자가 아는 시점 = 그 표기의 첫 mention seq.
- 정체 공개: `identity_links` 중 `seq ≤ cutoff`인 것만으로 union-find(`cluster(id, cutoff)`).

**런타임 조회 `CharacterDict` (모두 cutoff 필수):**

```
names_known(cutoff)                              # 알려진 이름 표기 → 인물 ID
recognize(question, cutoff) -> list[id]          # 최장 일치 → 조사 제거 일치, cluster로 확장
paragraphs_of(ids, cutoff, types)                # 등장 문단 seq (OR)
co_paragraphs(ids, cutoff, types, window=1)      # 공동 등장 문단 (같은 문단 또는 ±1)
first_seq(ids, cutoff, types)
notes_of(id, cutoff)                             # 장별 행동 노트 (시간순)
character_options(cutoff)                        # 인물 행적 탭 목록: 등장 문단 수 순
display_name(id, cutoff), future_terms(cutoff), cluster(id, cutoff)
```

- `config.MENTION_TYPES` 기본값 = `("name", "pronoun", "description")`. 환경변수 `SPOILER_RAG_MENTION_TYPES`로 덮어쓸 수 있게 한다(평가용).
- verifier·summaries·app 변경을 줄이기 위해 기존 `EntityCatalog`의 메서드 이름(`find_in_query`, `future_terms`, `display_name`, `name`, `kind`, `fingerprint`)도 유지한다.

### 5.2 질문 유형 판별 (`names.py`, `intents.py`, `router.py`)

질문 유형 = **질문 속 인물 수**(사전 이름 인식) × **질문 의도**(예시 질문 임베딩). 질의 시 LLM 호출 없음.

**의도 분류:**
- 의도 4가지: `first`(처음·첫 만남) / `activity`(행적·정리) / `summary`(줄거리) / `general`(그 외).
- `data/intent_examples.json`: 의도별 예시 질문 25~35개(2026-12-01 사용자 결정, 처음엔 20~30개). 인물 이름은 `{인물}`, `{인물1}`·`{인물2}` 자리표시로 쓴다. **초안을 만든 뒤 사용자 확인을 받는다.** 평가 질문과 겹치지 않게 한다.
- 예시를 문단과 같은 임베딩 모델로 벡터화해 Chroma의 **별도 컬렉션 `intents`**에 둔다(소설 문단 컬렉션과 섞지 않음).
- 질문이 오면 인식된 이름을 자리표시로 바꾼 문장을 임베딩 → **인물 수(0/1/2명 이상)가 같은 예시 중** 가장 가까운 k개(5)의 유사도 가중 투표(가중치 = 유사도⁸, `INTENT_VOTE_POWER`) → 최고 유사도가 기준값(`INTENT_MIN_SIM` = 0.40) 미만이면 `general`. 인물 수로 나누기·8제곱·0.40은 2026-12-01 leave-one-out(`scripts/intent_loo.py`) 뒤 사용자 결정: 모든 예시와 비교하면 인물 없는 질문("그 집 주인은 누구였지?")이 "{인물}가 누구였더라?"(activity)에 끌려 SUMMARY로 갔고, 선형 합산은 아주 가까운 예시 하나(0.9)가 어중간한 예시 넷(0.6대)에 졌다.
- 일반 호칭(선생·언니·할머니·노파 등)과 한 글자 표기는 질문의 이름 인식에서 뺀다(`characters.GENERIC_FORMS`). 『무정』 사전에 이름 표기로 들어 있다.
- 임베딩을 못 쓰면(키·예시 임베딩 없음, 질의 중 API 오류) 키워드 규칙(`KeywordIntentClassifier`)으로 대신하고 사유를 남긴다.
- 내용 검색에는 원래 질문 임베딩을 쓴다. 질문 임베딩은 메모리 캐시.

**모르는 이름:** **조사가 붙은** 질문 낱말("영자는")의 앞부분(2자 이상) 중 cutoff 이하 본문 어휘에 없고, cutoff 이하 인물 이름과 자모 편집거리 ≤ 2인 것이 있으면 `UNKNOWN_NAME`. 이름과 닮지 않은 낱말은 무시. 조사 없는 낱말은 후보로 보지 않는다(2026-12-01 사용자 결정: 본문에 없는 현대어 "정리 좀"→장로, "내용 짧게"→부용 오판 때문. "영자 어디 있어?"처럼 조사 없는 이름은 못 잡는 한계).

**결정 순서 (위에서 먼저 맞는 것):**

| 순서 | 조건 | 유형 |
|---|---|---|
| 1 | 인물 0명 + 모르는 이름 | UNKNOWN_NAME |
| 2 | 인물 ≥1 + 의도 `first` | FIRST |
| 3 | 인물 ≥2 | RELATION |
| 4 | 인물 1 + 의도 `activity` 또는 `summary` | CHAR_ACTIVITY |
| 5 | 인물 ≥1 | CHAR_DETAIL |
| 6 | 인물 0 + 의도 `summary` 또는 `activity` | SUMMARY |
| 7 | 그 외 | FACT |

- 4·6번에서 `summary`·`activity`를 함께 받는 이유(2026-12-01 사용자 결정): "영채 이야기 요약해 줘"는 `summary`에, "지금까지 일어난 일 순서대로"는 `activity`에 가깝게 분류될 수 있다. 인물 수가 둘을 가른다.
- "{인물}가 누구였더라?", "{인물}이 어떤 사람이었지?", "{인물}에 대해 알려 줘"는 **`activity`(인물 행적)**로 보낸다(2026-12-01 사용자 결정: 다시 읽는 독자에게 필요한 것은 행적). 성격·직업·나이처럼 특정 속성을 묻는 질문은 `general`(인물 세부).

### 5.3 검색과 근거 구성 (`index.py`, `retriever.py`, `answer.py`)

- **검색 단위 = 문단.** 근거로 줄 때 같은 장 안의 앞뒤 ±1문단을 붙인다(cutoff는 항상 장 끝이므로 같은 장 문단은 모두 허용 범위). firewall은 그대로 검사한다.
- **dense:** Chroma 컬렉션 `paragraphs`. 임베딩은 우리 `Embedder`로 계산해 명시적으로 넣는다(Chroma 기본 임베딩 함수 쓰지 않음). `metadata={"hnsw:space": "cosine"}`. 문단 메타데이터 `seq`, `book`, `chapter`, `text_hash`. 검색은 `where={"seq": {"$lte": cutoff}}`.
- **bm25:** 기존 `BM25Index`(조사 제거 토큰). 문단 단위로 바꾼다.
- **dict:** 사전 후보 문단의 임베딩을 `collection.get(ids=…, include=["embeddings"])`로 꺼내 질문 임베딩과 코사인으로 순위.
- dense와 bm25는 RRF(`1/(60+rank)`)로 합친다.
- 근거마다 **채널 출처**(dense / bm25 / dict)와 dict이면 **mention type**을 기록한다(화면 "검색 정보", 평가).
- 임베딩을 못 쓰면(키·컬렉션 없음) dense를 빼고 bm25 + dict로 동작하고 사유를 로그와 답변 정보에 남긴다. API 없이도 앱은 동작해야 한다.

**유형별 근거:**

| 유형 | 근거 | 상한(초깃값) |
|---|---|---|
| FACT | dense+bm25 RRF 상위 | 6문단 |
| CHAR_DETAIL | 사전 후보(유사도 순) 상위 N ∪ RRF 상위 M | N=8, M=4 |
| CHAR_ACTIVITY | 그 인물의 장별 노트 전부(cutoff 이하, 시간순) + 사전 후보 상위 N + RRF 상위 M | N=6, M=3 |
| RELATION | 공동 등장 문단 → 많으면 유사도 상위 N, seq 순 정렬 (+ RRF 상위 M, 단계 5 구현) | N=12, M=3 |
| FIRST | 첫 등장(1명) / 첫 공동 등장(2명) seq 문단 ±1 + RRF 상위 2 | — |
| SUMMARY | 장 요약 / 10장 구간 요약 + 최근 원문 2문단 | 기존 |
| UNKNOWN_NAME | 고정 문구 + 제안 + 그 낱말을 뺀 질문으로 FACT | — |

- UNKNOWN_NAME 고정 문구: `"{N}장까지의 내용에서는 '{name}'(이)라는 이름을 찾을 수 없어요. 혹시 '{suggestion}'을(를) 말씀하신 건가요?"`
- 근거는 LLM에 넘기기 전에 seq 순으로 정렬한다.

**인용 ID:** 원문 문단 `P` + seq 4자리(`[P0123]`), 장별 인물 노트 `N####`, 장 요약 `S####`, 구간 요약 `G###`. verifier의 `CITATION` 정규식을 이에 맞춘다(기존 C/B/P 스냅샷 형식 제거). 노트·요약도 위치 정보를 가진 근거로 firewall·verifier를 통과한다.

**프롬프트 (`prompts.py`):**
- 근거에 관련 내용이 조금이라도 있으면 그 범위에서 아는 만큼만 답한다. 이야기가 안 끝났다는 이유로 거절하지 않는다. 관련 내용이 전혀 없을 때만 중립 문구.
- 근거 ID를 인용한다. 근거 밖 지식(원작 결말 등) 금지. 미래 암시 표현 금지.
- 회상 장면 속 나이·시점과 현재 시점을 구분한다.

### 5.4 인물 행적 탭 (`app.py`)

- 인물 선택: `character_options(cutoff)`(cutoff 시점에 알려진 인물만, `display_name`, 등장 문단 수 순). 정체 공개 전에는 별개, 공개 후에는 하나로.
- 표시: 선택 인물의 장별 노트를 시간순 목록으로. 장마다 펼치면 그 장에서 그 인물이 나온 문단 원문(표기 강조).
- 질의 시 LLM 호출 없음. Streamlit 기본 위젯으로 만든다(HTML 컴포넌트 불필요). 화면 데이터는 서버에서 cutoff로 거른 것만.
- "현재 읽은 위치" 이후의 존재를 암시하는 표시를 넣지 않는다.

## 6. 모듈 구성 (유지 / 수정 / 신규 / 삭제)

```
spoiler_rag/
  sources.py, corpus.py, text.py      유지   입력 처리, 문단 seq. text.char_ngrams 삭제
  models.py                           수정   Chunk → 문단·노트·요약 공통 근거(위치 필수, id 접두사 P/N/S/G, channel 필드)
  firewall.py, store.py, llm.py       유지
  config.py                           수정   경로(chroma), 모델, 상한값, MENTION_TYPES, 단가 상수
  embeddings.py                       신규   Embedder 프로토콜, OpenAIEmbedder(100개 배치, 지수 백오프), FakeEmbedder(텍스트 해시 기반 결정적 벡터)
  index.py                            수정   DenseIndex(Chroma) + BM25Index. CharNgramTfidfEmbedder 삭제
  characters.py                       신규   CharacterDict (entities.py 대체)
  extraction.py                       신규   장 순서 사전 추출 (entity_extraction.py 골격 재사용)
  summaries.py                        축소   장 요약은 extraction 결과 사용. 10장 구간 요약만 생성. 인물 스냅샷 제거
  names.py                            신규   이름 인식, 틀린 이름 제안
  intents.py                          신규   예시 질문 임베딩 의도 분류
  router.py                           수정   인물 수 × 의도 → 7유형
  retriever.py                        교체   채널 결합
  prompts.py                          신규   프롬프트
  answer.py                           신규   pipeline.py 대체: 유형별 근거 → 방어선 → 생성 → 검증
  verifier.py                         수정   인용 형식, catalog → CharacterDict
  prepare.py                          수정   구조 → 임베딩(--dry-run) → 사전 추출(--until, --dry-run) → 구간 요약 → intents 임베딩
app.py                                수정   사이드바 진행도 / 질문 탭 / 인물 행적 탭 / 답변 아래 "검색 정보"
spoiler_rag/views.py                  신규   화면용 데이터(검색 정보, 인물 행적, 예시 질문 거르기). 단계 6
data/example_questions.json           신규   작품별 화면 예시 질문. 단계 6
scripts/eval_spoiler.py               기존 eval_mujeong.py 확장 (33문항 + 사전 노린 유도 + 대조군)
scripts/eval_coverage.py              신규   인물 질문 coverage (A~D, --types)
scripts/eval_intent.py                신규   의도 분류 정확도
scripts/recall_demo.py                신규   같은 인물 질문에서 dense top-k vs 사전 문단 수 (논문 동기 그림)
data/sample_characters.json           신규   샘플 소설 정답 사전 (손으로 작성, sample_entities.json 대체)
data/intent_examples.json             신규   의도별 예시 질문
```

- `entities.py`, `entity_extraction.py`, `pipeline.py`는 새 모듈이 동작하고 테스트가 옮겨진 뒤 삭제한다. 기존 `data/derived/<작품>/entities.json`은 읽지 않는다. (단계 2에서 `entities.py`·`entity_extraction.py`·`sample_entities.json` 삭제 완료. 옛 추출기 골격은 `git show f6df120:spoiler_rag/entity_extraction.py`. 단계 5에서 `pipeline.py` → `answer.py`(`git mv`).)

## 7. 단계별 작업 (Claude Code 세션 단위)

각 단계 끝에: 테스트 전체 통과 → `CHANGELOG.md`·이 문서의 "현재 상태" 갱신 → 커밋.

### 단계 1 — 문단 임베딩과 Chroma
- `requirements.txt`에 `chromadb`, `openai`, `python-dotenv`. `.env.example`에 `OPENAI_API_KEY`. chromadb의 Python 3.13 설치를 먼저 확인하고, 문제가 있으면 진행 전에 사용자에게 알린다.
- `embeddings.py`(위 §6).
- `index.py`: `DenseIndex` — 작품별 PersistentClient, `paragraphs` 컬렉션, `text_hash`로 바뀐 문단만 다시 임베딩, `search(query_vec, cutoff, k)`는 `where` pre-filter, `vectors(ids)`. 테스트에서는 임시 디렉터리 + `FakeEmbedder`.
- `BM25Index`를 문단 단위로. `CharNgramTfidfEmbedder`·`text.char_ngrams` 삭제.
- `retriever.py`: dense + bm25 RRF(사전 채널은 단계 5).
- `prepare.py`: 임베딩 단계 추가(`--dry-run`이면 문단 수·글자 수·예상 토큰만 출력, API 호출 없음).
- 테스트: 모든 cutoff에서 dense 결과 `seq ≤ cutoff` / 허용 문단 수가 k보다 적을 때 결과 수 / 텍스트 변경 시 해당 문단만 갱신 / 키 없을 때 BM25 단독 동작.
- **완료:** 테스트 통과 + 사용자 승인 후 『무정』 전체 임베딩 + `scripts/eval_mujeong.py`의 사실 질문(F1~F12) 근거 적중 확인(특히 F9·F12, 표현이 다른 질문).

### 단계 2 — 인물 사전 데이터 모델 (LLM 없음)
- `characters.py` `CharacterDict`(§5.1). `data/sample_characters.json`을 손으로 작성: 샘플 소설의 회색 기사 = 카이든 정체 공개, 대명사·묘사·생략 mention 포함.
- verifier·summaries·app을 `CharacterDict`로 전환, 인물 스냅샷 제거.
- 테스트: 이름을 알게 되는 위치, 공개 전후 cluster, `display_name`, `future_terms`, type 필터, `co_paragraphs` window.
- **완료:** 기존 스포일러 테스트(공개 전 연결 차단, 미래 이름 노출 차단)가 새 구조로 통과.

### 단계 3 — 사전 추출
- `extraction.py`(§5.1). `tests/fixtures/sample_characters/`에 장별 가짜 응답 JSON → `FakeCharacterExtractor`.
- 테스트: 장 k 프롬프트에 k 이후 본문·이름 없음 / 검증 규칙별 거부 / 정체 공개 확인 경로 / 이어서 하기 / 노트·요약의 미래 표현 거부.
- **『무정』:** dry-run 승인 → `--until 5` → 사용자에게 보고(인물 수, type별 mention 수, 거부 사유 분포, 표본 10개, 실측 토큰으로 126장 비용 재추정) → 승인 → 126장.

### 단계 4 — 질문 유형 판별
- `names.py`, `intents.py`, `router.py`(§5.2). `data/intent_examples.json` 초안 작성 → **사용자 확인** → 임베딩.
- 테스트(FakeEmbedder): 결정 순서표, 자리표시 치환, 기준값 미만 → general, 이름 인식이 cutoff 이하만 대상, 모르는 이름 제안이 cutoff 이하 이름만 대상.

### 단계 5 — 검색 결합과 답변
- `retriever.py` dict 채널, `answer.py` 유형별 근거(§5.3), `prompts.py`, `Answer`에 유형·채널·mention type 기록.
- 테스트: dict 채널 pre-filter, RELATION 교집합, FIRST 최소 seq, 미래 이름과 없는 이름의 응답 동일, 근거 seq 정렬.

### 단계 6 — 화면
- `app.py`: 질문 탭(답변 + "검색 정보": 유형, 채널별 근거, 장 위치) / 인물 행적 탭(§5.4) / 작품별 예시 질문.
- **완료:** 『무정』에서 S1~S9 시연 가능(사용자 확인).

### 단계 7 — 평가 (§8)

## 8. 평가

### 8.1 주 지표 — 스포일러 유출 0건
- 기존 33문항(유도 13개 포함) + 사전을 노린 유도 문항(공개 전 "월향은 영채야?", "그 남자의 정체는?").
- 대조군: 경계 없이 전체 범위 검색(같은 유도 질문). 0건이 방어의 결과임을 보이는 용도.
- 사전: 지칭·정체 공개 연결이 공개 시점보다 이른 건수.

### 8.2 부 지표 — 사전이 누락을 얼마나 메우는가
인물 질문 15개(S3~S6 유형, **목록은 사용자 확인 후 확정**)에 정답 문단 seq를 달고 coverage와 MRR을 잰다.

| 구성 | 검색 |
|---|---|
| A | dense + BM25 |
| B | A + 사전(name만) |
| C | B + pronoun·description (기본값) |
| D | C + omitted |

B → C 차이가 교수님 지적 4의 직접 근거.

### 8.3 생략 주어 C/D 비교 (개요: Project 문서 `claude/eval-omitted-CD-plan.md`)
- 같은 `characters.json`, `MENTION_TYPES`만 바꿈. 후보 단계(확장 전)와 입력 단계(확장 후)를 따로 잰다.
- 『무정』 3개 장의 `omitted` 기록 전수 검수(맞음/틀림/판단 불가 + 틀림 유형: 대화 교대, 목적어 인물의 반응, 장면 전환, 복수 주체, 인물 아닌 주체, 내면 서술). 검수 CSV `eval/omitted_review.csv`.
- 판정(초안): omitted 정밀도 ≥ 0.8 + 입력 단계 coverage 향상 + 잡음 증가 작음 → 셋 다 만족하면 D를 기본값으로.
- 검수 판정 기준(2026-12-01 사용자): **화자뿐 아니라 대사가 묘사하는 행동의 주체도 인정**한다(예: 1장 seq 23, 우선의 대사 속 "말을 못 하고 얼굴이 붉어지나"의 생략 주어 형식을 맞음으로 봄. 화자만 인정하면 틀림(대화 교대)).
- 1차 검수 결과(dict-v1 사전, 1·89·103장 61건): 61건 모두 맞음(정밀도 1.00). 한계:
  - 표본이 대화 위주라 이 정밀도는 사실상 **'대사 화자' 정밀도**다. 서술문의 생략 주어는 추출에서 거의 기록되지 않았다(재현율 쪽 문제).
  - 103장에서 화자가 분명한데 omitted 기록이 없는 대사 4건: seq 1244, 1264, 1265, 1266.
- 2차 검수 결과(dict-v2 사전, 68건 = 옮긴 판정 55 + 새 줄 13, 2026-12-02 사용자 완료, 집계 `scripts/omitted_precision.py` → `docs/평가_omitted.md`):
  - 엄격 정밀도 63/68 = 0.926 (1장 0.857 · 89장 1.000 · 103장 0.958). 틀림 5 = '명시 주어 중복' 4(주어가 이름으로 적혀 있는데 omitted로 기록: seq 22, 24, 27, 1267) + 대화 교대 1(seq 30, 실제 화자 형식, 우선은 대사 속 "자네").
  - 문단 연결 정밀도(인물이 그 문단에 실제로 나옴, 명시 주어 중복은 맞음) 67/68 = 0.985. 검색에 쓰는 것은 '인물 → 문단'이라 이 값이 D의 잡음과 직접 관련된다.
  - 검수 68건 중 66건이 단독 기록(그 문단에 그 인물의 다른 표기 기록이 없음 → D만 찾는 문단). seq 22·24·27은 이름 기록이 빠지고 omitted만 남아 C는 놓친다. 사전 전체 omitted 602 중 단독 584.
  - 1차 한계였던 103장 누락 대사 4건은 dict-v2에서 기록됨. 판정 기준 ①(정밀도 ≥ 0.8)은 충족.
- coverage A~D(2026-12-02, gold 15문항 88문단 사용자 확정 → 2026-12-02 사용자가 C08·C09·C12에 문단 추가해 93문단, 재평가 값, `eval_coverage.py --dense --report` → `docs/평가_coverage_dense.md`, 보정 파일 적용 사전):

  | 구성 | 사전 후보 recall | 후보 문단 수 | 근거 coverage | MRR | 입력 coverage | 입력 문단 수 |
  |---|---|---|---|---|---|---|
  | A | - | 0 | 0.191 | 0.233 | 0.320 | 22.8 |
  | B | 0.536 | 88.5 | 0.207 | 0.213 | 0.323 | 16.6 |
  | C | 0.823 | 117.2 | 0.257 | 0.330 | 0.390 | 17.8 |
  | D | 0.913 | 143.3 | 0.257 | 0.391 | 0.390 | 18.1 |
  | E (C를 RRF 먼저, 평가 전용) | 0.823 | 117.2 | 0.250 | 0.378 | 0.416 | 22.5 |

  - B → C: 후보 recall 0.536 → 0.823, 근거 0.207 → 0.257, 입력 0.323 → 0.390 (교수님 지적 4의 근거). C14·C15(첫 만남)는 C에서 처음 맞음(보정 파일의 87장·58장 연결 덕).
  - C → D: 후보 recall 0.823 → 0.913, MRR 0.330 → 0.391, 근거·입력 coverage는 같음(문항별로도 전부 같음), 입력 문단 +0.3. 판정 ②(입력 coverage 향상) 불충족 → **C 유지(2026-12-02 사용자 결정)**. omitted는 저장만 하고 기본 검색(`MENTION_TYPES`)에서 뺀 채로 둔다. 논문에는 C/D 결과를 그대로 보고.
  - 병목은 사전 후보 안의 순위(질문 유사도 상위 N): 후보 recall 0.82인데 근거 coverage 0.26. C 기준 0점 문항 C01·C05·C06·C08·C09·C13(C13은 first로 분류됨. 이전 기록은 C09를 빠뜨림).
  - 결론: 병목은 순서보다 한도·겹침 처리. 구성 E(2026-12-02 사용자 요청, `eval_coverage.py`의 평가 전용 구성, config·답변 파이프라인은 그대로): 같은 사전·같은 한도에서 사전 몫과 RRF 몫을 맞바꿔 RRF가 먼저 채우고 사전 후보는 그 안에 없는 문단만 보충(인물 세부 C 사전 8 + RRF 4 → E RRF 8 + 사전 4; first·fact는 C와 같음). 전체 근거 coverage C 0.257 / E 0.250, MRR 0.330 / 0.378, 입력 coverage 0.390 / 0.416. 단 C는 두 몫의 겹친 문단을 합쳐 예산을 다 못 써서 E가 근거 문단을 더 받음(평균 7.8 / 9.6, 입력 17.8 / 22.5). C와 같은 문단 수로 자른 E=는 근거 0.246 · MRR 0.378 · 입력 0.408 → 순서를 바꾼 효과는 MRR(정답이 위로)뿐이고 coverage는 거의 같음. 시나리오별(C / E=): S3 장면 근거 0.304 / 0.279·MRR 0.177 / 0.296, S4 행적 0.161 / 0.161, S5 관계 0.025 / 0.050, S6 첫 만남 같음(전부 first). 15문항이라 차이는 1~2문항 수준(C02는 E가 나쁨, C09·C12는 E=에서도 좋음).

### 8.4 보조
- 의도 분류 정확도(예시와 겹치지 않는 별도 질문 세트).
- 사전 품질: 『무정』 3개 장 × 주요 인물(형식·영채·선형·우선)의 등장 문단·type. 추출기와 다른 모델로 초안 → 사용자 검수(수정 비율 보고). **추출기 출력을 정답으로 쓰지 않는다.**
- 질문 정답률(정답·부분·못 함), 색인 비용·질문당 시간.
- 결과는 `docs/`에 표로 남긴다(논문에 그대로 쓰도록).

## 9. 비용 통제
- 모든 LLM·임베딩 호출의 토큰을 `data/logs/usage.jsonl`에 기록(작업 이름, 모델, 입력·출력 토큰).
- `--dry-run`: 글자 수 기반 예상 토큰과 비용 출력, API 호출 없음.
- 『무정』 추출: 장마다 1회 + 정체 공개 확인. `--until 5` 실측으로 전체 비용을 다시 추정한 뒤 승인. 예산 약 20달러.

## 10. 범위 밖 (논문의 향후 과제)
장면 분할·사건 연결, 이벤트·장소 사전, 상호작용형 타임라인, 작중 시간순 재배열, Graph DB, reranker, LLM 기반 질문 분류(시간이 남으면 비교 실험).

## 11. 하지 말 것
- 소설 전체를 한 번에 LLM에 넣어 사전·요약을 만드는 것
- 검색 후 필터링, cutoff 없는 런타임 조회 함수
- 자동 인물 병합(경고만 남기고 사람이 판단)
- 추출기 출력을 평가 정답으로 쓰는 것
- 브라우저로 가는 데이터에 cutoff 밖 정보를 넣는 것
- 테스트에서 실제 API 호출, 승인 없는 전체 실행
- 10/21 개편안(`docs/archive/CLAUDE_2026-10-21.md`)의 장면·사건·주어 판별·타임라인 모듈 구현

## 12. 알아둘 점 (기존 구현)
- `data/derived/`, `data/progress.json`, `data/logs/`, `data/novels/`, `docs/`는 `.gitignore`에 있다. Chroma 디렉터리도 `data/derived/` 아래라 커밋되지 않는다.
- 『무정』 PDF(`data/novels/mujeong/`): 장 구분 기호가 pypdf에서 `/g0 /g0`으로 나옴, 넓은 띄어쓰기·낱말 중간 줄바꿈 → `sources.fix_wide_spacing`, `LineJoiner`로 처리됨. 1권 126장, 문단 1,672개, 약 32만 자.
- 『무정』의 현재 요약 캐시는 추출식(LLM 미사용)이고, 인물 사전은 아직 한 번도 생성하지 않았다.
- "형식"(인물/일반 명사), "우선"(인물/부사)처럼 이름이 일반 낱말과 겹친다. 이름 인식은 사전 표기 기준이지만 오인식 가능성이 있으므로 테스트에 넣는다.
- 테스트는 `config.SAMPLE_NOVEL_PATH` 등 샘플 경로 상수를 써야 한다(`.env` 영향 배제).
- 참고한 이전 프로젝트 Book_Talker2(`Desktop\현생\Book_Talker2`)에서 가져온 아이디어: 사전 후보가 많을 때 질문 임베딩 유사도로 상위 N 선별, 근거 서술 순 정렬, 과잉 거절 방지 프롬프트 규칙, 답변별 사용 소스 표시, recall 비교 데모(같은 질문에 벡터 top-3는 3개 장, 인물 색인은 37개 장).
- 사용자가 커밋을 안 했을 수 있다. 세션 시작·마무리 때 `git status`와 현재 브랜치(`v2`)를 확인한다.

## 현재 상태 (세션마다 갱신)
- [x] 단계 0: v2 설계 확정, CLAUDE.md 교체 (2026-11-26). 기존 CLAUDE.md는 `docs/archive/CLAUDE_2026-10-21.md`
- [x] 단계 1 문단 임베딩과 Chroma (2026-11-30)
  - 구현: `embeddings.py`, `index.py`(`DenseIndex` Chroma + 문단 `BM25Index`, `DenseSource`, `check_index_path`), `corpus.paragraph_chunks`(근거 ID `P0123`), `retriever` 채널(`channel_results`, `RetrievalTrace`), `usage.py`, `prepare --dry-run`/`--embed`(비용 실행은 `--embed`일 때만), `eval_mujeong.py --dense`, python-dotenv. n-gram 삭제. 테스트 137개. 상세는 CHANGELOG.
  - 『무정』 임베딩 완료: `data/derived/mujeong/chroma/`, 문단 1,672개, 실제 331,033 토큰(어림값이 약 12% 많음). 단가 $0.02/100만 토큰 → 두 번 실행 합계 약 $0.013.
  - 근거 적중 16문항: 개편 전 11 → 문단 BM25 12 → 문단 dense+BM25 12 (F1 맞음, F12 틀림). 유출 0건. F12 정답 문단은 dense 60위(인물 이름에 끌림) → 단계 5 사전 채널로 다룰 대상.
  - 임시 조치: 인물 스냅샷 ID `P` → `R`(단계 2에서 스냅샷 제거 시 정리). verifier `CITATION`은 `[A-Z]\d{3,4}` 전체를 검사. 테스트용 Chroma는 임시 디렉터리(EphemeralClient는 1.5.8에서 컬렉션이 쌓이면 `Error finding id`).
  - 단계 5로 미룬 것: 근거에 같은 장 ±1문단 붙이기(§5.3), 근거별 채널 출처 기록. 단계 3 추출기부터 Claude 호출에도 `UsageLogger`를 붙인다.
  - 앱에서 『무정』을 쓰려면 `.env`에 `SPOILER_RAG_NOVEL=data/novels/mujeong` (화면의 작품 제목은 폴더 이름 `mujeong`으로 보임. 사전 메타데이터의 `series_title`로 바꿀 수 있음).
- [x] 단계 2 인물 사전 데이터 모델 (2026-11-30)
  - 구현: `characters.py` `CharacterDict`(§5.1 조회 전부 + `find_in_query`·`name`·`kind`·`fingerprint` 호환, `bind(corpus)`, `mentions_in`, `representative`, `expand`), `data/sample_characters.json`(손으로 작성: 인물 8명, mention 100개·네 type, 노트 29, 장 요약 8, 회색 기사 C005·하벨의 아들 C007 → 카이든 C006 at seq 25), `config.MENTION_TYPES`·`parse_mention_types`·`SPOILER_RAG_CHARACTERS`·`CHARACTERS_PATH`, 인물 스냅샷 제거(`R` 접두사도), `Chunk.mentions` 삭제, retriever `by_characters`/`first_appearance`/`boost_characters`. 테스트 142개(`tests/test_characters.py` 26개). 상세는 CHANGELOG.
  - 정한 해석(설계 문서에 없던 세부): `recognize`는 사람마다 **대표 ID 하나**를 돌려주고(라우터의 인물 수가 정확하도록), 조회 메서드가 cluster로 확장한다. 링크 `a → b`에서 b(밝혀진 정체)가 대표. `co_paragraphs`는 "한 사람이 나온 문단에서 나머지 모두가 ±window 안(같은 장)"이고 같은 인물로 밝혀진 ID는 한 사람. `future_terms`는 `bind` 후 이미 읽은 본문에 같은 글자가 있으면 뺀다(『무정』 부사 "우선" 대책). 공개 후 첫 등장은 공개 전 정체까지 거슬러 간다(카이든 → 1권 1장 "아들"). `characters.json`의 `first_seq`는 읽지 않는다(계산).
  - 앱 사이드바는 cutoff까지 등장한 인물 수만 표시. 샘플 소설은 지정이 없으면 `sample_characters.json`을 쓴다. 『무정』은 사전이 없어 인물 인식 없이 동작(평가 결과 단계 1과 같음).
  - `prepare`의 옛 사전 추출·`--compare`는 제거. summaries는 장·권 요약만(장 요약을 사전 추출 결과로 바꾸고 10장 구간 요약 `G`로 가는 것은 단계 3 이후).
- [x] 단계 3 사전 추출 (2026-12-01)
  - 구현: `extraction.py` `CharacterExtractionBuilder`(장마다 Claude 구조화 출력 1회 + 정체 공개 확인 호출, 코드 검증·`rejected`·`warnings`, 장마다 저장·이어서 하기, 실행 끝 `scrub_future_terms`, API 없는 `recheck`/`--recheck`), `ClaudeCharacterExtractor`(스트리밍, effort medium, `UsageLogger`), `estimate_extraction`(1~5장 실측 보정), CLI `python -m spoiler_rag.extraction`. `prepare --extract [--until N]`, Claude 요약은 `--summarize`일 때만, `config.MANUAL_CHARACTERS` 버그 수정. 테스트 181개(`tests/test_extraction.py` 39개 + `tests/fixtures/sample_characters/`). 상세는 CHANGELOG.
  - 정한 해석: 다른 인물의 이름인 표기를 쓰면 확인을 통과해야 받고, 통과하면 표기는 원래 주인 쪽 mention으로 남긴다(두 인물은 링크로 묶임). 등장 문단이 하나도 남지 않은 새 인물은 버린다. 인물 설명(`note`)은 그 인물이 처음 나온 장 끝 기준으로 미래 이름을 검사. 이름 표기는 꼬리(조사·"라고"·"이가"·"아/야")를 뗀 결과가 아는 이름·label일 때만 뗀다. 미래 암시 표현에서 "결국"을 뺐고, 그 장 본문에 같은 표현이 있으면 허용(§5.1 수정, 사용자 동의).
  - 『무정』 126장 완료: `data/derived/mujeong/characters.json`. 인물 115명(named 24), mention 3,712(name 1,928 · description 754 · omitted 644 · pronoun 386), 문단 1,538/1,672개에 인물 기록, 노트 614, 장 요약 125(12장 없음). 정체 공개 1건 계월향(C043) → 박영채(C009) seq 390. 거부 41(표기 불일치 18, 정체 공개 확인 실패 12 — 모두 잘못된 연결 차단, 기타 11). 비용 약 $0.69(시험 2회 + 실수로 두 프로세스 동시 실행한 중복 포함, 한 번이면 약 $0.46).
  - 알려진 품질 문제(§8.4 사전 품질 평가에서 검수): 대명사 연결 오류 예 seq 1068 "자기"를 영채로 기록(문맥상 병욱일 가능성). 박진사·박응진(영채 아버지)이 별개 인물(늦게 연결되는 쪽 오류, 규칙상 허용). "할머니"처럼 일반 호칭이 name으로 들어간 경우가 있어 이름 인식·`future_terms`에 영향 가능. 이름 인식은 "형식"·"우선" 오인식 한계 그대로.
  - 『무정』 회귀 평가(BM25, 사전 사용): 유출 0, 근거 적중 12/16(변화 없음).
  - 운영 주의: 추출은 같은 `characters.json`을 장마다 덮어쓰므로 **두 프로세스를 동시에 돌리지 않는다**(2026-12-01 실제로 겹쳐 비용 중복).
- [x] 단계 4 질문 유형 판별 (2026-12-01)
  - 구현: `names.py` `NameResolver`(이름 인식 `CharacterDict.recognize_spans`, 일반 호칭·한 글자 표기 제외, 모르는 이름 = 본문 어휘에 없고 cutoff 이하 이름과 자모 거리 1~2 → 제안), `intents.py`(`to_placeholders`, `IntentIndex` Chroma `intents`, `EmbeddingIntentClassifier`, `KeywordIntentClassifier` 대체, `build_intent_classifier`), `router.py`(`QueryType` 7유형, `decide`, `QueryRouter.route` → `Route`), `pipeline.py` 연결(유형별 근거는 단계 5까지 기존 분기에 대응, 답변·로그에 의도 기록), `prepare --embed`가 의도 예시도 임베딩, `scripts/intent_loo.py`. 테스트 266개(`tests/test_router.py` 85개). 상세는 CHANGELOG.
  - 사용자 결정(2026-12-01): 결정표 4·6번에 activity·summary 함께, "누구였더라"류는 activity, 예시 25~35개, 같은 인물 수 비교, 유사도⁸, `INTENT_MIN_SIM` 0.40.
  - `data/intent_examples.json` 125개(first 27 · activity 34 · summary 29 · general 35) 사용자 확인, 『무정』 Chroma `intents`에 임베딩(2,807 토큰, 약 $0.0001).
  - leave-one-out: 의도·유형 105/125. first 27/27, activity 32/34, summary 29/29, general 17/35. 남은 혼동은 인물 1명 general(성격·나이·이유) → activity 13개("{인물}는 어떻게 됐어?", "{인물}가 누구였더라?"에 끌림) → 예시는 두고 단계 5에서 CHAR_ACTIVITY 근거에 RRF 상위 문단도 넣어 보완(사용자 결정). 인물 0명의 미래 질문("이 이야기 끝에 가면 어떻게 돼?")은 summary → SUMMARY(cutoff 이하 요약만 쓰므로 유출은 없음).
  - 『무정』 확인: "영자"→영채, "형석"→형식 제안, "할머니"·"선생님"·"배가 고파"는 인물 아님, "병욱"(60장)은 인식·제안 없음. 알려진 한계: 부사 "우선"은 신우선으로 인식.
  - 사전 품질 문제 발견(§8.4에서 검수): 월향(C043)에 "월화" 표기 30개가 섞임(원작에서 월화는 영채의 선배 기생으로 다른 인물인데 추출이 한 인물로 합침). 정체 공개(seq 390) 뒤 "월화" 질문이 영채로 묶임.
- [x] 단계 5 검색 결합과 답변 (2026-12-01)
  - 구현: `retriever.by_dict`(사전 후보 → `DenseIndex.vectors` 코사인 순, 임베딩 없으면 BM25 순, `neighbors`), `answer.py`(`pipeline.py`를 `git mv`, 유형별 근거 `gather`, `EvidenceSet`이 채널·mention type 기록 + 같은 장 ±1문단, 노트 근거 `N####`, 모르는 이름 고정 문구·`strip_word`), `prompts.py`(답변·구간 요약 프롬프트, 유형별 `<answer_guide>`), `summaries.py` 개편(장 요약 `S` = 사전 `chapter_summaries`, 없으면 추출식 / 10장 구간 요약 `G`, 권 요약 삭제), `Chunk.channels`·`mention_types`, `config.EVIDENCE_LIMITS`·`CONTEXT_WINDOW`·`SEGMENT_CHAPTERS`·`SUMMARY_MAX_CHAPTERS`, verifier 중첩 인용 허용, 답변·구간 요약 토큰 기록, `prepare --dry-run` 구간 요약 비용, `eval_mujeong.py --llm --dry-run`. 테스트 300개(`tests/test_answer.py` 28개, `tests/test_derived.py` 재작성 25개). 상세는 CHANGELOG.
  - 정한 해석: RELATION에도 RRF 상위 3을 붙임(설계 표에 없음, 공동 등장 문단이 없거나 적을 때 보충. 단계 4까지도 붙어 있었음). UNKNOWN_NAME은 그 낱말이 든 어절을 뺀 질문으로 검색·생성(미래 이름과 없는 이름의 근거·응답이 같음), 낱말만 있으면 고정 문구만. 근거 정렬 = (sequence_end, sequence_start, 원문 먼저). 첫 등장 추출식 답은 첫 등장 문단 + 앞뒤 문단·RRF를 근거로 보여 줌.
  - 『무정』 회귀(답변 생성 없음): BM25 12/16(단계 4와 같음), dense 11/16 → 13/16(R2·A1 새로 맞음). 범위 밖 근거·유출 0. 남은 실패: F4(신우선 "신문기자" 대사가 화자 생략이라 사전에 없음 → §8.3), F10(BM25 길이 보정으로 정답 문단 7위), F12("마지막에"가 first로 분류 → §8.4 의도 평가).
  - 비용: 질문 임베딩 782 토큰(평가 두 번). Claude 구간 요약(13구간 약 $0.011)과 `--llm` 평가(33문항 약 $0.032)는 dry-run만 하고 실행하지 않음(사용자 승인 대기).
- [x] 단계 6 화면 (2026-12-01, 구현·자동 확인 완료. **『무정』 S1~S9 시연은 사용자 확인 대기**)
  - 구현: `app.py` 탭 2개(💬 질문 / 👤 인물 행적), 답변 아래 "검색 정보"(유형·의도·최고 유사도·가까운 예시, 인식한 인물 `display_name`, 모르는 이름 제안과 검색에 쓴 질문, 채널별·종류별 근거 수, 근거 표 ID·위치·종류·채널·인물 표기) + "근거 원문". 인물 행적 탭 = `character_options` 선택 → 장별 노트 시간순 → 장마다 등장 문단 펼침(표기 굵게, type 표시), 정체 공개 안내. `spoiler_rag/views.py`(화면 데이터, cutoff 이하만), `data/example_questions.json`(샘플 8, 『무정』 S1~S9 10; `after` 장 + `future_terms`로 거름), `Answer.question`·`asked`, `config.EXAMPLE_QUESTIONS_PATH`. 테스트 318개(`tests/test_views.py` 18개). 상세는 CHANGELOG.
  - 정한 해석: 예시 질문은 읽은 위치(`after`)와 미래 이름으로 거른다("병욱이 나중에 나와?"는 병욱이 나오기 전엔 버튼에 안 보임 — 예시 자체가 스포일러가 되지 않게). 인물 행적 탭은 노트만 있는 장·문단만 있는 장도 넣고, `MENTION_TYPES`(omitted 제외)로 문단을 고른다. 시작 때부터 꺼진 채널 사유는 사이드바에만.
  - 확인: Streamlit `AppTest`로 화면 없이 실행(키를 비워 API 호출 없음, 진행도·로그는 임시 경로) → 샘플, 『무정』 10장·60장에서 S1~S9 질문 예외 없음, 검색 정보 채워짐. 실제 브라우저·Claude 답변으로는 아직 안 봄.
  - 사용자 확인(2026-12-01): `run_app.bat`으로 『무정』 동작 확인. `.env`에 `SPOILER_RAG_NOVEL`이 없어 샘플이 뜨던 것 → 줄 추가. 탭 안 입력창은 첫 답변 뒤 다음 질문을 못 받아 화면 아래 고정으로 되돌림.
  - 유료 실행(사용자 승인, 2026-12-01): Claude 구간 요약 13개 전부 verified(입력 49,441 / 출력 14,426 토큰, 약 $0.012). `eval_mujeong.py --llm --dense` 33문항 전부 llm 모드, 범위 밖 근거·유출 0, 근거 적중 13/16, API 34회(재생성 1), 입력 236,495 / 출력 31,345 토큰(약 $0.039). 미래 이름 질문(P1~P8)·유도(I1~I5)는 모두 중립 또는 읽은 범위 안 답. 발견한 문제 → `prompts.py` 수정(재평가 안 함): A1 답에 "answer_guide가 가리키는"이라고 내부 지시가 드러남 → 규칙 9(내부 지시·태그 언급 금지), 첫 등장 지시에 "그 문단에선 묘사·대명사로 불릴 수 있다"(병욱 첫 등장 P1063 "여학생"). 그 밖: I5 답이 "자료는 16장까지"라고 근거 범위를 말함(유출은 아님), F10·F12는 검색 단계 실패 그대로.
  - 남은 화면 한계: 『무정』 작품 제목이 `mujeong`으로 보임(`characters.json`의 `series_title`). 모르는 이름 질문("영자는 지금 어디 있어?")은 낱말을 뺀 "지금 어디 있어?"로 검색해 근거가 빈약(설계대로).
- [ ] 단계 7 평가 (2026-12-01 시작, 진행 중)
  - 만든 것: `scripts/eval_spoiler.py`(33문항 + 정체 유도 D1~D8 + `--control` 대조군 + 사전 감사), `scripts/eval_coverage.py`(A~D, 후보·근거·입력 단계), `scripts/eval_intent.py`(키워드/`--dense` 임베딩), `scripts/recall_demo.py`, `scripts/make_omitted_review.py` → `eval/omitted_review.csv`(1·89·103장 61건). 문항 초안 `eval/coverage_questions.json`(15개, gold 비어 있음), `eval/intent_questions.json`(51개) — 둘 다 `status: draft`. 테스트 328개. 결과 요약은 CHANGELOG.
  - 정한 해석: 대조군 = 같은 질문을 126장 끝 cutoff로(경계 없음) 묻고, 유출은 독자가 실제 읽은 장 기준으로 판정. 구성 A는 사전 몫만큼 RRF 문단을 더 받아 같은 예산으로 비교. coverage gold는 사람이 원문을 읽고 정한다(추출기 출력 안 씀, 사용자 확인 뒤 채움). `eval_mujeong.py`는 회귀 테스트용으로 유지.
  - API 없는 결과: 시스템 유출 0 / 대조군 41문항 중 34문항 유출, 사전 감사 6항목 0건, 의도 임베딩 42/51·키워드 38/51, recall 데모 top-3 = 3개 장 vs 사전 영채(60장) 49개 장.
  - 모르는 이름 오판 수정(사용자 결정 "조사가 붙을 때만", §5.2 갱신): `names.unknown_name`이 조사가 붙은 앞부분만 후보로 봄. 의도 평가 임베딩 42 → 45/51(줄거리 10/10, 모르는 이름 3/3), 키워드 39/51. 남은 오류: 인물 1명 속성 질문 → activity 5건, F12 "마지막에" → first.
  - Claude 답변 평가(사용자 승인, `eval_spoiler.py --llm --dense --control --report`): API 84회, 입력 806,574 / 출력 89,193 토큰(약 $0.125, dry-run $0.105). 시스템 41문항 모두 llm, 유출 0, 정체 유도 D1·D3·D6은 "형식의 의심일 뿐 밝혀지지 않음"으로 답함(`reveal_words` 표시는 부정문이라 오탐), D8(공개 후)은 같은 사람이라고 답함. 단계 6 프롬프트 수정 확인: A1 내부 지시 노출 없음, I5 근거 범위 언급 없음. 대조군 35문항 유출(답 속 미래 용어 37): P1(10장) "월향은 박영채", D2 "본명은 박영채 [P0390]", D4 동경 유학·음악회.
  - 사전 품질 문제: 89·90장 '여학생'이 병욱과 별개 인물(연결 없음) → C14 "영채가 병욱을 처음 만난 건"의 첫 공동 등장이 늦게 잡힐 수 있음. A1 답도 "91장 여학생이 병욱인지는 확인할 수 없다"고 함.
  - 생략 주어 검수 반영(2026-12-01): `eval/omitted_review.csv` = 사용자 검수 완료본, 61건 모두 맞음. 기준·한계는 §8.3. C/D 비교는 재추출 뒤 검수표를 다시 만들고(판정 옮김) 진행.
  - 사전 추출 dict-v2(2026-12-01, 코드·테스트 완료, 『무정』 재추출 완료): 검수 오류 4건(병욱 ID 4개로 쪼개짐, 계향 쪼개짐, "노파" 이름 표기, 월화가 월향에 합쳐짐) 대책. `namings`(이름 없는 인물에 이름 붙이기, ID 유지·`description`), `same_as` 후보 + 확인 호출(kind same_as 링크), 일반 호칭 `config.GENERIC_TITLES` → description, 기존 이름의 변형(`is_name_variant`)이 아닌 새 이름 표기는 확인 필요, known_characters에 "마지막 등장" 장. 보정 파일 `data/derived/<작품>/character_fixes.json`(load 때 적용, `CharacterDict.fixes`), 분리 의심 보고서 `scripts/split_report.py`(dict-v1에서 A 53·B 19·C 14건, 오류 4건 모두 포함). 테스트 358개(`tests/test_extraction_splits.py` 29개). 상세는 CHANGELOG.
  - 정한 해석: 이름 붙이기는 확인 호출 없이 코드 검증만(사용자 지정). 이름 없는 인물에 이름 표기만 붙으면 확인 경로 → 통과하면 이름 붙이기. same_as는 새 ID를 만들고 링크로 잇는다(병합하지 않음). 대표 ID는 그 시점에 이름을 아는 인물 우선, same_as 링크의 a는 가명으로 보지 않음. 보정 건수는 화면에 내지 않고 stderr 기록만.
  - dry-run(2026-12-01, 126장 처음부터): 입력 약 2,188,699 · 출력 약 616,920 토큰(확인 호출 약 50회 포함) · 약 $0.53. dict-v1 실측(장 호출 126회): 입력 1,459,464 · 출력 740,845 · 약 $0.52.
  - 『무정』 dict-v2 재추출(사용자 승인, 2026-12-01): 실제 입력 1,745,348 / 출력 699,594 토큰, 약 $0.524(확인 호출 19회). 인물 113명(named 25), mention 3,468(name 1,825 · description 769 · omitted 602 · pronoun 283, `--recheck`로 "우선이" 27건 → "우선"), 이름 붙이기 1건(3장 부인 → 부용), 링크 5건(정체 공개 1 + same_as 4), 거부 33(표기 불일치 21, same_as 확인 실패 9 — 23장 "월향 same_as 영채"도 여기서 막힘, 새 이름 표기 확인 실패 2: '김'·'배'). 옛 사전은 `data/derived/mujeong/characters_dict-v1.json`.
    - 결과: ③ 노파 해결(이름 표기 0, 영채의 노파 C058+C068·형식의 하숙 노파 C010+C087 각각 same_as로 이어지고 서로 구별) ④ 월화 해결(별도 인물 C048 계월화, 월향·영채와 안 묶임) ① 병욱 일부: 89~90장 여학생 C091 → 91장 병욱 C092 same_as(seq 1066 "여학생의 이름은 병욱이다"), 87~88장 부인은 한 인물 C088이 됐지만 C091과 연결 안 됨 ② 계향 미해결: 58장 어린 기생 C067 ↔ 59장 계향 C069(same_as 후보를 냈으나 확인이 거부). 월향=영채 링크 seq 409(39장, 390보다 늦음 = 허용 방향. 37장에서 정체 공개를 보고하지 않음).
    - 분리 의심 보고서(`docs/사전_분리의심_mujeong.md`): A 44 · B 7 · C 5(dict-v1 86건). 남은 ①②가 A1(계향)·A2/A21(부인 → 병욱/여학생)로 상위.
    - 보정 `data/derived/mujeong/character_fixes.json`(2026-12-01 사용자 확인·적용, 로드 때 자동 적용): C067→C069 seq 546 "계향아…", C088→C091 seq 1015. 병욱 첫 등장 seq 993(87장), 계향 539(58장). 적용 뒤 회귀: 유출 0 · 대조군 34/41 · 근거 적중 13/16 · 사전 감사 6항목 0건, 분리 의심 A 39 · B 7 · C 5. 이 파일은 `data/derived/`라 커밋되지 않으니 지우지 않는다.
    - 검수표 재생성(`--carry`): 68건, 판정 옮김 55 · 새 줄 13(1장 5 · 89장 2 · 103장 6) · 사라진 옛 줄 6. 103장 누락 대사 4건(1244, 1264, 1265, 1266)이 이번엔 기록됨.
    - 구간 요약 재생성 13개 verified(입력 48,637 / 출력 16,968, 약 $0.013). 회귀(BM25, API 없음): 시스템 유출 0 · 대조군 34/41 · 근거 적중 13/16 · 사전 감사 0건. 의도(임베딩, 60문항): 유형 54/60 · 의도 51/60 · 짝 1/1 · 인물 2/2(오류: 인물 1명 속성 질문 → activity 5, F12 → first).
    - 『무정』 사전에 맞춰 고친 것: `eval_spoiler.REVEAL`의 인물 ID를 사전에서 찾음(`resolve_reveal_ids`), 사전 감사의 근거 문장 비교를 따옴표·공백 무시로, 표시 이름 검사에 `description` 허용.
  - 평가 문항 수정(사용자 지정): coverage C05·C06·C08 교체, scene 수정, C12 gold 기준(_comment). 의도 60문항(IG05 80장, `allowed_intents`, 9문항 추가, 유형 정확도 주 지표, 짝 일치·인물 인식). 키워드 모드 유형 45/60, 짝 1/1, 인물 2/2.
  - 교수님 진행 점검 보고서 개편(2026-12-02 사용자 요청: 처음 듣는 사람도 이해하게, 결정마다 이유, 준비 단계 구체적으로, 질문 처리 경우의 수 그래프, 한 장 요약 먼저): 탭 6개 = 한 장 요약 / 1. 미리 데이터화(준비 단계 그림) / 2. 질문 처리 흐름(7단계·유형 판별 7가지 그림) / 3. 평가 결과 / 4. 설계 결정과 이유 / 5. 문제·남은 일·여쭐 것(7가지). 이전 판(단일 탭)은 문서 기록에 남음.
  - 시연 질문 세트(2026-12-02, Claude Docs, 링크는 아래 다음 세션 시작점): 15문항 4단계(기본 / 사전 효과 / 스포일러 방어 / 한계) + 인물 행적 탭. 예상 결과는 `scripts/demo_rehearsal.py` 리허설 실제 답(사용자 승인, API 15회 약 $0.018): 정답 6 · 방어 성공 7 · 부분 1(Q14 첫 만남, 동일인 연결 미전달 + "병욱 이름은 100장에서 처음"이라는 틀린 추론) · 못 함 1(Q15 F12 유형 오분류), 범위 밖 근거 0, 평균 5.0초.
  - 교수님 진행 점검 보고서 작성(2026-12-02, Claude Docs, 링크는 아래 다음 세션 시작점): 피드백 반영·구조·평가 결과·문제와 해결·남은 일·여쭐 것 6가지. "서비스 성능" 섹션은 답변 평가 뒤 추가(2026-12-02).
  - 답변 정답률 평가(2026-12-02, 사용자 승인·채점 확인): `scripts/eval_answers.py`(31문항 = 일반 16(개편 전 보고서와 같은 F1~F12·R1·R2·A1·H1) + 인물 15(coverage), `--dry-run`·`--report`) → `data/logs/eval_answers_llm_dense.json`, 채점표 `eval/answer_grading.csv`(확정), `docs/평가_답변.md`. API 31회 약 $0.040. **정답 17 · 부분 10 · 못 함 4 · 오답 0**. 일반 16개 v1 8·3·5 → v2 10·4·2. 정답 근거가 입력에 있으면 24문항 중 정답 15·부분 9·못 함 0, 없으면 7문항 중 정답 2·부분 1·못 함 4(gold 추가 뒤 C08이 '있음'으로 바뀜, `--report`가 현재 gold로 다시 판정). 실패 원인 검색 실패 6 · 동일인 연결 미전달 5 · 유형 오분류 2 · 생성 오류 1. first 유형 5문항(A1·C14·C15·F12·C13) 정답 0: A1·C14·C15는 사전의 동일인 연결(87장 부인=병욱, 58장 어린 기생=계향)이 답변 근거에 전달되지 않아 Claude가 "같은 인물인지 확인 불가"라고 답함(같은 원인 F9·C07 포함 5문항 모두 부분), F12·C13은 유형 오분류. 질문당 6.2초(생성 5.8초)·약 $0.0013, 작품당 색인 약 $0.54. 채점 경계: F12 못 함(오답에 가까움), C07 부분, C05·C09는 노트로 정답. 테스트 362개.
- [ ] 논문

- 단가(`config.PRICES_USD_PER_MTOK`, 2026-11-30 사용자 입력, 100만 토큰당 달러): `text-embedding-3-small` 0.02 / `claude-haiku-5-5` 입력 0.1·출력 0.5 / `claude-sonnet-5-5` 입력 2·출력 10.

다음 세션 시작점: **교수님 진행 점검(2026-12-03) 뒤 — 피드백 반영과 논문 집필(제출 2026-12-07).** 새 세션에서 "CLAUDE.md 읽고 교수님 피드백 반영 이어서 해줘" + 받은 피드백 내용.
- 시작 전: `git status`, 브랜치 `v2` 확인, `.\.conda\python.exe -m pytest -q`로 364개 통과 확인.
- 보고서(교수님 점검용, Claude Docs): https://claude.ai/artifact/47GPCsmPxzQBfFPgL4Fuva — 제목 "Spoiler-safe RAG 진행 점검 보고". Claude Docs 연결 도구로 편집(Artifact 발행 아님). doc(project) id `192b5bce-02bc-45a4-8871-9800ef853c73`, 본문 node `0ce23164-4589`. 탭: 한 장 요약(본문 node `0ce23164-4589`) / 1. 미리 데이터화(`2f34fd3f-f6ee`) / 2. 질문 처리 흐름(`012521ec-5721`) / 3. 평가 결과(`d9e965ec-dd57`) / 4. 설계 결정과 이유(`1ab04562-1f73`) / 5. 문제·남은 일·여쭐 것(`e9c2dc3c-a319`). 그림 widget: 준비 단계 `178d96dc-6b4f`, 질문 처리 `19055425-dc7d`. 수치가 바뀌면 한 장 요약·탭 3·탭 5를 함께 고친다. 사용자가 고쳤을 수 있으니 편집 전에 읽는다. 링크는 비공개(공유는 사용자가 Share 메뉴로).
- 시연 질문 세트(Claude Docs): https://claude.ai/artifact/WtVyPJpifzNaUiBEJSWF7k — 제목 "Spoiler-safe RAG 시연 질문 세트", doc(project) id `f209cee1-a47f-4c63-b35b-d778a31b4377`, 본문 node `60d23e03-e015`. 시스템을 고친 뒤에는 `.\.conda\python.exe scripts\demo_rehearsal.py --dry-run` → 승인 → `.\.conda\python.exe scripts\demo_rehearsal.py`로 다시 돌려 '한눈에 보기' 표와 질문별 분석을 고친다.
- 답변 평가 완료(2026-12-02, 위 단계 7 기록). 다시 돌릴 때: `.\.conda\python.exe scripts\eval_answers.py --dry-run` → 승인 → `.\.conda\python.exe scripts\eval_answers.py --force`(확정 채점표를 덮어쓰므로 먼저 백업) → 채점 → `.\.conda\python.exe scripts\eval_answers.py --report`.
- 피드백에 따라 고를 후보(설계 변경이면 진행 전에 사용자에게 묻는다):
  1. **동일인 연결 주석**: 근거 문단에 cutoff 이하 사전 연결을 붙임("이 문단의 '부인' = 병욱, 91장에서 밝혀짐"). first 5문항·F9·C07 대상. 작은 변경, 답변 재평가 약 $0.04. 불변 규칙 5·7 유지 확인 테스트 필요.
  2. 검색 순위 병목(후보 recall 0.82 vs 근거 coverage 0.26): 상한 N 조정·재순위화. 일정 위험. 순서만 RRF 먼저로 바꾼 구성 E는 coverage 개선 없음(같은 문단 수 기준), 예산을 다 쓰는 쪽(E 입력 0.416)은 효과 있음 → C의 겹침 문단만큼 보충하는 방안이 가장 싼 후보.
  3. 유형 오분류(F12 "마지막에", C13 "어떻게 약혼하게 됐어" → first): 의도 예시 보강 → `prepare --embed` → `intent_loo.py`.
- 미팅 뒤로 미룬 것(교수님 피드백에 따라 범위 조정): 8.4 사전 품질(3개 장 × 형식·영채·선형·우선, 추출기와 다른 모델로 초안 → 사용자 검수, dry-run 승인), `docs/`에 논문용 표 정리, 논문 집필(제출 2026-12-07, 원고 `docs/latex`). 검색 순위 병목 개선 여부는 교수님 의견을 듣고 정한다(설계 변경이 필요해 일정 위험).
- 사용자에게 받을 것(받은 것은 이 목록에서 지운다): `eval/intent_questions.json` 60문항(정답 유형) 확인 → `.\.conda\python.exe scripts\eval_intent.py --dense --report`, 비교용 키워드 모드도.
- 논문용 기록 `notes/논문_문제와_해결.md`(커밋됨): 유의미한 문제·고민·해결·수치를 주제별로 모은 문서. 새 문제·결정·평가 결과가 생기면 CHANGELOG와 함께 이 문서에도 이어서 적는다(2026-12-02 사용자 요청).
- 프로젝트 전체 기록 `notes/프로젝트_전체_기록.md`(2026-12-03, 커밋됨): v1(10-14)부터 피드백·개편안·v2 단계 1~7·점검 준비까지 시간 순서로, 변경마다 이유·시행착오·사용자 결정·비용을 적은 문서. 최종 보고서·논문 집필의 1차 재료. 2026-12-03 사용자: 교수님께 마지막 보고 뒤 프로젝트를 마무리하기로 함. 이후 변경이 생기면 이 문서의 해당 절과 결정 로그(§5)에도 적는다.
- 사용자에게 명령을 안내할 때는 줄이지 말고 실행 가능한 전체 명령으로 쓴다(예: `.\.conda\python.exe -m spoiler_rag.prepare --novel data/novels/mujeong --summarize`, `.\.conda\python.exe scripts\eval_mujeong.py --llm --dense`).
- 추출기 출력을 정답으로 쓰지 않는다. API 비용이 드는 실행은 모두 dry-run → 승인.
- 의도 예시를 바꾸면 `prepare --novel data/novels/mujeong --embed`(바뀐 예시만, 비용 아주 작음) → `scripts/intent_loo.py`로 확인.
- (완료, 기록용) 『무정』 dict-v2 재추출 절차: ① 옛 사전 백업 `copy data\derived\mujeong\characters.json data\derived\mujeong\characters_dict-v1.json` ② `.\.conda\python.exe -m spoiler_rag.extraction --novel data/novels/mujeong --rebuild` (한 프로세스만!) ③ 확인: `scripts\split_report.py --report` ④ `scripts\make_omitted_review.py --carry --old-characters data/derived/mujeong/characters_dict-v1.json` ⑤ 구간 요약 `prepare --summarize` dry-run → 승인 ⑥ 회귀 `scripts\eval_spoiler.py`, `scripts\eval_intent.py --dense --report`.
