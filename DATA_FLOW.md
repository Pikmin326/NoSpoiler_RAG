# 데이터 흐름 설명서: 소설과 질문이 응답이 되기까지

이 문서는 **소설 원문**과 **사용자의 질문**이 어떤 모듈과 기술을 거쳐 **답변**이 되는지, 각 단계에서 왜 그 기술을 골랐는지 설명합니다.
그래프는 Mermaid로 그렸습니다. GitHub에서는 그대로 보이고, VS Code에서는 Markdown 미리보기(Mermaid 지원 확장 포함)에서 보입니다.

핵심 원칙은 하나입니다. **독자가 읽은 위치(`cutoff`)보다 뒤의 정보는, 원문이든 요약이든 어떤 단계에서도 LLM에 닿지 않게 한다.**
아래의 모든 단계는 이 원칙을 지키려는 장치이거나, 이 원칙을 지키면서 답변 품질을 얻으려는 장치입니다.

---

## 1. 전체 그림

흐름은 두 갈래입니다. **준비 단계**(앱 시작 시, 또는 `build_summaries` 실행 시)에서 소설을 검색할 수 있는 형태로 가공해 두고, **질의 단계**(질문할 때마다)에서 그 결과를 읽은 위치까지만 꺼내 씁니다.

```mermaid
flowchart LR
    subgraph PREP["준비 단계: 소설 → 검색 가능한 데이터"]
        direction TB
        N["소설 원문<br/>sample_novel.txt"] --> P["corpus.py<br/>파싱 + sequence 부여"]
        P --> CH["corpus.paragraph_chunks<br/>문단 = 검색 단위 (P0123)"]
        X["인물 사전<br/>손으로 작성 / extraction.py 장 순서 추출"] --> E[("characters.json<br/>문단별 인물 등장")]
        E --> B["characters.py<br/>CharacterDict (cutoff 필수 조회)"]
        P --> B
        P --> EMB["index.DenseIndex.sync<br/>문단 임베딩 (prepare --embed)"]
        EMB --> DC[("data/derived/<br/>chroma/ paragraphs")]
        DC --> IDX["index.py<br/>신경망 임베딩 인덱스 + BM25 인덱스"]
        CH --> IDX
        B --> SUM["summaries.py<br/>장 요약(사전 추출 결과) · 10장 구간 요약"]
        CH --> SUM
        SUM --> CACHE[("data/derived/<br/>summaries.json")]
    end

    subgraph QRY["질의 단계: 질문 → 답변"]
        direction TB
        Q["사용자 질문 + 읽은 위치"] --> R["router.py<br/>질문 유형 분류"]
        R --> RT["answer.py 유형별 근거<br/>retriever(dense·bm25·dict) + 노트 + 요약<br/>cutoff 이하만"]
        RT --> FW["firewall.py<br/>경계 재검증"]
        FW --> G["llm.py + prompts.py<br/>Claude 답변 생성"]
        G --> V["verifier.py<br/>출력 검증"]
        V --> A["답변 + 근거 ID"]
    end

    IDX --> RT
    SUM --> RT
    B --> RT
```

---

## 2. 준비 단계: 소설이 검색 가능한 데이터가 되기까지

준비 단계는 `python -m spoiler_rag.prepare`(또는 `run_app.bat`)가 실행합니다. 순서는 **구조 인식 → 문단 임베딩(`--embed`일 때) → 인물 사전 추출(2-2, `--extract`일 때) → 요약 생성(4, Claude 요약은 `--summarize`일 때)** 입니다. 비용이 드는 단계는 플래그가 없으면 예상 토큰·비용만 보여 줍니다. 파생 데이터는 작품마다 `data/derived/<소설 파일 이름>/`에 저장됩니다.

```mermaid
flowchart TD
    A0["PDF 또는 나뉜 파일 폴더<br/>.pdf / .txt 섞어도 됨"] -->|"sources.load_source<br/>숫자 순서 정렬, 머리글·바닥글 제거,<br/>구분 기호로 장 나누기, 줄 잇기"| A2
    A["소설 텍스트<br/>UTF-8 또는 CP949"] -->|"corpus.normalize_markup<br/>장 제목 인식 또는 자동 분할"| A2["# 권 / ## 장 표기된 텍스트"]
    A2 -->|"corpus.parse_novel"| B["Paragraph 목록<br/>문단마다 sequence 1, 2, 3 ..."]
    B --> C["Chapter 목록<br/>장마다 sequence_start ~ sequence_end"]
    B -->|"corpus.paragraph_chunks<br/>문단 하나 = 근거 하나"| D["Chunk 목록<br/>P0123, text, sequence_start = sequence_end"]
    F["characters.json<br/>mentions · chapter_notes · identity_links"] -->|"CharacterDict.load + bind(corpus)"| G["인물 사전 CharacterDict"]
    G -->|"names_known / paragraphs_of /<br/>co_paragraphs / cluster (cutoff 필수)"| H["인물 조회<br/>이름 인식 · 등장 문단 · 정체 공개 묶음"]
    B -->|"DenseIndex.sync<br/>바뀐 문단만 OpenAI 임베딩"| DC[("chroma/ 컬렉션 paragraphs<br/>P0123 · seq · text_hash · 벡터")]
    DC --> J["DenseIndex.search<br/>where seq ≤ cutoff"]
    D --> K["BM25Index<br/>키워드 점수"]
    G -->|"chapter_summaries"| SC["chapter_summary_chunks<br/>장 요약 S0001… (사전에 없는 장은 추출식)"]
    D --> SC
    SC --> L["DerivedBuilder<br/>10장 구간 순서대로 구간 요약 생성"]
    C --> L
    G -->|"fingerprint, future_terms"| L
    L --> M["DerivedRecord<br/>구간 요약 G001… + 생성 범위·근거·입력 해시"]
    M -->|"SummaryStore.save"| N[("summaries.json 캐시")]
    N -->|"앱 시작 시 load, 빠진 부분은 추출식으로 보충"| O["DerivedIndex<br/>cutoff 이하 장·구간 요약만 조회"]
    SC --> O
```

### 단계별 설명

| 단계 | 모듈 | 하는 일 | 이 기술을 쓴 이유 |
|---|---|---|---|
| PDF·나뉜 파일 | `sources.load_source` | 폴더면 .txt/.pdf 파일을 이름의 숫자 순서로 읽습니다. PDF는 `pypdf`로 쪽마다 글자를 뽑아 NFKC 정규화하고, 여러 쪽에 반복되는 머리글·바닥글(쪽 번호만 다른 줄 포함)과 첫 구분선 앞의 짧은 머리말을 뺀 뒤, 기호만 있는 줄을 장 경계로 삼고 쪽 너비에서 끊긴 줄을 문단으로 잇습니다. 파일들을 하나의 `#`/`##` 텍스트로 합치며, 한 작품을 나눈 파일이면 장 번호를 이어 매기고 권별 파일이면 파일 하나를 한 권으로 봅니다. | 이후 단계(파싱·sequence·firewall)를 하나도 바꾸지 않으려고 입력 형식 차이를 여기서 모두 흡수합니다. PDF는 장 번호가 본문에 없는 경우가 많아(위키문헌 인쇄본) 장 경계를 구분 기호로 찾고, 파일 이름·머리말의 "1장~20장"과 나눈 장 수가 다르면 경고합니다. 장 경계가 틀리면 진행도 경계가 틀리므로, 합친 본문을 `source_preview.txt`로 남겨 사람이 확인할 수 있게 합니다. |
| 구조 인식 | `corpus.normalize_markup`, `corpus.read_text_any` | `#`/`##` 표기가 없으면 "제1장", "1장", "Chapter 1", "프롤로그" 같은 장 제목 줄을 찾아 표기를 붙이고, 그것도 없으면 30문단씩 장으로 나눕니다. UTF-8과 CP949 파일을 모두 읽습니다. | 진행도와 스포일러 경계의 단위가 "장"이므로 장 구분은 반드시 있어야 합니다. 사용자가 원문을 손질하지 않고 그대로 넣을 수 있게 하려는 것입니다. 장 제목 규칙은 "3장의 편지를 받았다." 같은 본문 문장을 장 제목으로 오인하지 않도록 번호 뒤에 공백·구두점이나 줄 끝을 요구합니다. |
| 파싱 | `corpus.parse_novel` | `# N권`, `## N장`, 빈 줄 문단 형식을 읽어 **문단마다 1씩 늘어나는 `sequence`** 를 붙입니다. | 읽은 위치를 "N장까지"가 아니라 **하나의 정수 경계**로 바꾸면, 이후 모든 필터가 `sequence_end <= cutoff` 한 줄로 끝납니다. 장 제목 이전에 본문이 있으면 오류로 거부해 위치가 불분명한 데이터가 생기지 않게 합니다. |
| 검색 단위 | `corpus.paragraph_chunks` | 문단 하나를 근거 하나로 만듭니다. ID는 `P` + seq 4자리(`P0123`)입니다. | 인물 사전이 등장 위치를 문단 seq로 주므로 단위를 문단으로 통일했습니다. 문단은 장 경계를 넘지 않으므로 "일부만 읽은 근거"가 생기지 않습니다. |
| 인물 사전 | `characters.CharacterDict` | `characters.json`의 문단별 인물 등장(`mentions`: 인물·표기·type)을 읽습니다. 이름을 알게 되는 시점, 첫 등장, 정체 공개 묶음을 모두 여기서 **cutoff를 받아** 계산합니다. 자세한 내용은 2-1. | 사전 자체가 스포일러가 될 수 있습니다. "회색 기사 = 카이든"을 공개 전에 쓰면 검색만으로 정체가 샙니다. 시점 계산을 한 곳에 모으고 모든 조회에 cutoff를 필수로 받아 막습니다. |
| 문단 임베딩 | `embeddings.OpenAIEmbedder`, `index.DenseIndex.sync`, `prepare.embed_corpus` | 문단 텍스트를 OpenAI `text-embedding-3-small`로 임베딩해 Chroma 컬렉션 `paragraphs`(`data/derived/<작품>/chroma/`)에 넣습니다. 메타데이터는 `seq`, `book`, `chapter`, `text_hash`입니다. 텍스트가 바뀐 문단만 다시 계산하고, 원문에서 사라진 문단은 지웁니다. 컬렉션 메타데이터의 모델이 다르면 비우고 새로 만듭니다. 비용이 들어 `prepare --embed`로만 실행하고, `--dry-run`은 문단 수·글자 수·예상 토큰만 출력합니다. | 질문마다 본문을 다시 임베딩하면 느리고 비쌉니다. `text_hash`로 문단별 무효화를 하면 원문 일부를 고쳐도 그 부분만 다시 계산합니다. 검색 단위를 문단으로 둔 것은 인물 사전이 문단 seq로 등장 위치를 주기 때문입니다(v2 단계 5에서 결합). |
| 문단 임베딩 검색 | `index.DenseIndex.search` | 질문 벡터로 Chroma에 질의하되 `where={"seq": {"$lte": cutoff}}` 필터를 걸어 허용 범위 안에서만 코사인 유사도로 찾습니다. 질문 임베딩은 메모리 캐시에 둡니다. 키·인덱스가 없으면 만들지 않고 검색기는 BM25만 씁니다. | 질문과 본문의 표현이 다른 서술형 질문("어디서 공부해?" ↔ "시카고")을 글자 일치로는 찾지 못합니다(중간보고에서 확인). 필터를 질의 안에 넣어야 "검색 후 필터"가 되지 않습니다. 사전 채널(단계 5)은 `DenseIndex.vectors`로 후보 문단 벡터를 꺼내 순위를 매깁니다. |
| 키워드 인덱스 | `index.BM25Index` + `text.bm25_tokens` | 원형 단어와 조사를 뗀 형태를 함께 색인하고 BM25로 점수를 매깁니다. | 벡터는 의미에는 강하지만 **고유명사·정확한 문구**에는 약합니다. BM25가 그 빈틈을 채웁니다. |
| pre-filter | `DenseIndex.search`, `BM25Index.search` | 임베딩은 Chroma `where` 필터로, BM25는 `sequence_end` 순 정렬 + **이분 탐색으로 후보를 먼저 자른 뒤** 점수를 계산합니다. BM25의 문서 빈도·평균 길이도 허용 범위 안에서만 셉니다. 인물 사전 조회도 `seq ≤ cutoff`인 mention만 씁니다. | "검색 후 걸러내기(post-filter)"는 top-k가 미래 chunk로 채워진 뒤 걸러져 결과가 비는 문제가 있고, 통계로 미래 정보가 순위에 스며들 수도 있습니다. 먼저 자르면 미래 chunk는 후보에조차 들어오지 않습니다. 위치 메타데이터가 없는 chunk는 **색인 자체를 거부**합니다. |
| 요약 | `summaries.chapter_summary_chunks`, `summaries.DerivedBuilder` | 장 요약(`S` + 장 순번)은 인물 사전 추출 때 함께 만든 `chapter_summaries`를 씁니다(사전에 없는 장은 그 장 원문 문장을 골라 추출식). 10장 구간 요약(`G` + 구간 순번)은 구간을 **순서대로** 처리하며, 입력은 *그 구간의 장 요약 + 바로 앞 구간 요약* 뿐입니다(v2 단계 5에서 권 요약을 없앰). | 전체 소설을 한 번에 넣고 "각 장을 요약하라"고 하면 모델이 미래를 알고 있어 앞 장 요약에 정체 공개나 결과가 섞입니다. 시점별로 입력을 제한해서 생성하면 이 오염이 구조적으로 불가능해집니다. |
| 생성 기록·캐시 | `DerivedRecord`, `SummaryStore` | 구간 요약마다 `generation_scope_end`(구간 끝), 근거 ID, 모델, 프롬프트 버전, 생성 시각, 검증 상태, **입력(장 요약 텍스트 + 사전 지문)의 해시**를 JSON에 저장합니다. | 사고가 났을 때 어떤 입력으로 만들었는지 추적할 수 있어야 합니다. 사전·장 요약이 바뀌면 해시가 달라져 그 구간이 자동으로 다시 만들어지므로, 낡은 캐시가 미래 정보를 품은 채 남는 일이 없습니다. |
| 생성 검증 | `summaries.DerivedBuilder._generate` + `verifier.verify` | 생성된 요약에 아직 접하지 않은 이름·미래 암시 표현이 있으면 1회 재생성하고, 실패하면 추출식으로 대체합니다. | LLM은 지시를 어길 수 있으므로, 프롬프트만 믿지 않고 결과를 코드로 한 번 더 검사합니다. |

### 2-1. 인물 사전 (`characters.json` → `CharacterDict`)

인물 사전은 **"어느 문단(seq)에 어느 인물이 어떤 표기로 나왔는가"** 의 목록(`mentions`)입니다. 별칭 사전은 따로 없고, 나머지는 모두 이 목록에서 계산합니다. 샘플 소설은 손으로 만든 `data/sample_characters.json`을 쓰고, 『무정』 같은 작품은 단계 3의 장 순서 추출(`extraction.py`)로 만듭니다.

```mermaid
flowchart TD
    J[("characters.json")] --> M["mentions<br/>seq · 인물 ID · 표기 · type"]
    J --> L["identity_links<br/>a(알려진 쪽) → b(정체) · 공개 seq · 근거 문장"]
    J --> NT["chapter_notes · chapter_summaries<br/>seq = 그 장 마지막 문단"]
    M -->|"type = name인 표기의 첫 seq"| NK["names_known(cutoff)<br/>future_terms(cutoff)"]
    M -->|"type ∈ MENTION_TYPES, seq ≤ cutoff"| PO["paragraphs_of / co_paragraphs(window ±1) / first_seq"]
    L -->|"seq ≤ cutoff인 링크만"| CL["cluster(id, cutoff)<br/>공개 전 별개, 공개 후 한 사람"]
    CL --> PO
    CL --> DN["display_name / character_options / notes_of"]
    NK --> RC["recognize(question, cutoff)<br/>최장 일치 + 조사만 허용"]
```

| 장치 | 하는 일 | 이유 |
|---|---|---|
| mention type | `name`(이름·호칭) / `pronoun`(그, 그녀) / `description`(그 남자, 스승) / `omitted`(생략 주어, 표기 없음). 기본 검색은 `config.MENTION_TYPES = (name, pronoun, description)`, 환경 변수 `SPOILER_RAG_MENTION_TYPES`로 바꿈. | 교수님 지적 4: 대명사·묘사로만 나오는 문단이 기본 RAG에서 빠집니다. type을 남겨 두면 평가(§8.2 A~D)에서 어느 type이 누락을 메우는지 잴 수 있습니다. `omitted`는 정확도를 확인하기 전까지 기본에서 뺍니다. |
| 이름을 알게 되는 시점 | 이름 목록 = 그 인물의 `type=name` 표기들. 각 이름은 그 표기의 첫 mention seq부터 인식합니다. 첫 등장도 저장하지 않고 최소 seq로 계산합니다. | 저장값이 하나뿐이라 어긋날 일이 없습니다. 미래 이름은 질문에 써도 인식되지 않고(`recognize`), 답변에 나오면 검증기가 막습니다(`future_terms`). 이미 읽은 본문에 같은 글자가 있으면(부사 "우선" 등) 금지어에서 뺍니다. |
| 정체 공개 | 숨은 정체는 **별개 인물**로 등록하고, `identity_links`의 공개 seq 이후에만 묶습니다. 묶음의 대표는 밝혀진 정체 쪽입니다(회색 기사 → 카이든). | 공개 전에는 "카이든"으로 조회해도 아무것도 나오지 않고, "회색 기사"로 조회해도 카이든 문단이 딸려 오지 않습니다. 공개 후에는 공개 전 문단까지 한 사람의 행적으로 모입니다. |
| 공동 등장 | `co_paragraphs`: 한 사람이 나온 문단에서 나머지 모두가 ±1문단 안에(같은 장 안에서) 나오면 공동 등장으로 봅니다. 같은 인물로 밝혀진 ID는 한 사람으로 셉니다. | 두 인물이 대화하는 장면은 이름이 번갈아 다른 문단에 나옵니다. 장 경계를 넘지 않게 해 다른 장면이 섞이지 않습니다. |
| 시점별 표시 이름 | `display_name(id, cutoff)`: 그 시점에 아는 이름만 씁니다. 이름 없는 인물은 짧은 묘사(label)로 부릅니다. | 정식 이름을 그대로 보여 주면 유출입니다. |

### 2-2. 인물 사전 추출 (`extraction.py`, 장 순서)

`python -m spoiler_rag.extraction --novel <소설> [--until N] [--dry-run]` 또는 `prepare --extract`. 장 1부터 **장마다 Claude 호출 1회**(구조화 출력), 정체 공개 후보가 있을 때만 확인 호출을 더합니다. 장마다 `characters.json`에 저장하므로 멈춰도 이어서 합니다.

```mermaid
flowchart TD
    K["장 k 본문<br/>[1] … [n] 장 안 문단 번호"] --> PR["프롬프트<br/>known_characters(k−1장까지의 사전) + chapter"]
    D0[("characters.json<br/>k−1장까지")] -->|"C001 | 이형식; 형식 | 설명"| PR
    PR --> LLM["Claude 구조화 출력<br/>new_characters · paragraphs(p, mentions) · chapter_notes · chapter_summary · reveals"]
    LLM --> VAL{"코드 검증"}
    VAL -->|"ID 없음 · p 범위 밖 · 표기가 그 문단에 없음 · 새 이름이 본문에 없음 · 미래 암시 표현"| REJ["rejected (사유)"]
    VAL -->|"다른 인물의 이름을 씀 / reveals"| CF["확인 호출<br/>본문에 명시? + 근거 문장"]
    CF -->|"명시 + 근거 문장이 한 문단과 일치"| LK["identity_links<br/>seq = 근거 문장이 있는 문단"]
    CF -->|"아니면"| REJ
    VAL -->|"통과"| SEQ["seq = 장 시작 seq + p − 1<br/>새 인물 ID C###"]
    SEQ --> D1[("characters.json<br/>k장까지 저장")]
    LK --> D1
    D1 -->|"실행 끝"| SC["scrub_future_terms<br/>노트·요약·설명에 그 시점의 미래 이름이 있으면 버림"]
```

| 장치 | 하는 일 | 이유 |
|---|---|---|
| 장 순서 · 입력 제한 | 장 k의 입력은 장 k 본문과 k−1장까지의 사전뿐입니다(병렬화하지 않음). 앞 장이 빠졌거나 API 오류가 나면 그 자리에서 멈춥니다. | 모델은 k 이후의 본문을 본 적이 없으므로 미래의 정체 공개를 사전에 넣을 수 없습니다. 『무정』처럼 모델이 내용을 알 수 있는 작품은 지시문으로 사전 지식을 금지하고, 아래 검증으로 한 번 더 막습니다. |
| 위치는 코드가 | 모델은 장 안 문단 번호 `p`만 말하고 `seq`는 코드가 계산합니다. | 모델이 전역 번호를 틀리면 다른 장의 문단이 섞입니다. |
| 표기 검증 | `form`이 그 문단 본문에 글자 그대로 있어야 합니다. 괄호 속 한자 병기("신우선(申友善)")는 떼고, 이름은 조사를 뗀 결과가 아는 이름일 때만, 대명사는 정해진 대명사("그는" → "그")일 때만 조사를 뗍니다. | 지어낸 표기를 막습니다. 묘사 표기는 조사를 떼지 않습니다("늙은이"를 "늙은"으로 자르지 않도록). |
| 정체 공개 | 이미 다른 인물의 이름인 표기를 쓰거나 `reveals`를 보고하면 확인 호출이 "본문에 명시"라고 답하고 근거 문장이 본문 한 문단과 일치할 때만 연결합니다. 새 인물 이름이 기존 이름과 같아도 자동으로 합치지 않고 `warnings`에 남깁니다. | 불변 규칙 5: 늦게 연결되는 쪽으로만 틀립니다. |
| 미래 표현 | 노트·요약·인물 설명에 미래 암시 표현(`verifier.META_SPOILER_PHRASES` + 훗날·장차)이 있으면 버립니다. 그 장 본문에 같은 표현이 있으면 원문을 옮긴 것으로 보고 허용합니다("결국"은 장 안의 결말에 흔히 쓰여 검사하지 않음). 실행이 끝나면 지금까지의 사전으로 그 시점의 미래 이름을 다시 검사합니다(인물 설명은 그 인물이 처음 나온 장 끝 기준). | 장 k를 추출할 때는 k 이후의 이름을 알 수 없으므로(모델이 사전 지식으로 쓴 이름), 이름이 사전에 들어온 뒤 거슬러 거릅니다. |
| 이어서 하기 | `extraction.processed_chapters`, 처리한 마지막 장까지의 원문 누적 해시, `prompt_version`(`dict-v1`)이 같을 때만 이어서 합니다. | 원문이나 지시문이 바뀌면 앞 장의 결과도 달라질 수 있습니다. |
| 재검사 | `--recheck`: API 없이 저장된 결과를 지금 규칙으로 다시 검사합니다(이름 꼬리 "형식이가" → "형식" 정리, 미래 표현으로 거부했던 노트·요약 중 이제 통과하는 것 복원, 미래 이름 재검사). | 규칙을 고칠 때마다 126장을 다시 추출하지 않도록. |
| 비용 | `--dry-run`은 『무정』 1~5장 실측으로 보정한 어림값을 보여 줍니다. 실제 토큰은 `data/logs/usage.jsonl`(`extraction:chapter`, `extraction:confirm`)에 남깁니다. | 불변 규칙 10. |

---

## 3. 질의 단계---

## 3. 질의 단계: 질문이 답변이 되기까지

```mermaid
flowchart TD
    U["사용자 질문"] --> UI["app.py Streamlit<br/>읽은 위치 선택 → Progress"]
    UI -->|"progress_for<br/>장의 마지막 문단 sequence"| CUT(["cutoff"])
    U --> ENT["characters.recognize<br/>질문 속 인물을 cutoff 시점 기준으로 인식"]
    CUT --> ENT
    ENT --> PH["intents.to_placeholders<br/>이름 → {인물}"]
    PH --> IC["intents 의도 분류<br/>같은 인물 수 예시 중 상위 5개 투표<br/>(임베딩 없으면 키워드 규칙)"]
    IC --> RT["router.QueryRouter<br/>인물 수 × 의도 → 7유형"]
    ENT --> RT

    RT -->|"SUMMARY"| S1["장 요약 S / 10장 구간 요약 G<br/>+ 최근 원문 2개"]
    RT -->|"CHAR_ACTIVITY"| S2a["장별 인물 노트 N 전부<br/>+ dict 상위 6 + RRF 상위 3"]
    RT -->|"CHAR_DETAIL"| S2["dict 상위 8 ∪ RRF 상위 4"]
    RT -->|"RELATION"| S3["dict 공동 등장 문단 (±1) 상위 12<br/>+ RRF 상위 3"]
    RT -->|"FIRST"| S4["dict 첫 (공동) 등장 = 최소 seq<br/>+ RRF 상위 2"]
    RT -->|"FACT"| S5["RRF 상위 6"]
    RT -->|"UNKNOWN_NAME"| S6["고정 문구 + 이름 제안<br/>+ 그 낱말을 뺀 질문으로 FACT"]

    subgraph CHN["retriever 채널 (모두 seq ≤ cutoff로 먼저 거름)"]
        direction LR
        V1["dense<br/>DenseIndex.search (where seq ≤ cutoff)"] --> RRF["RRF 통합<br/>+ 인물 가산점"]
        V2["bm25<br/>BM25Index.search"] --> RRF
        V3["dict<br/>사전 등장 문단 → 질문 벡터와 코사인 순<br/>(임베딩 없으면 BM25 순)"]
    end

    CHN -.-> S2
    S1 --> CTX
    S2a --> CTX
    S2 --> CTX
    S3 --> CTX
    S4 --> CTX
    S5 --> CTX
    S6 --> CTX
    CTX["EvidenceSet<br/>같은 근거는 합치고 채널·mention type 기록<br/>원문 문단에 같은 장 앞뒤 ±1문단"] --> FW
    FW["firewall.enforce<br/>중복 제거 + sequence_end ≤ cutoff 재검증"] -->|"차단된 것은 blocked_ids로 로그"| EV["evidence<br/>서술 순서로 정렬"]

    EV --> MODE{"Claude 사용 가능?"}
    HIS["이전 대화<br/>turn.cutoff ≤ cutoff 인 것만, 최근 4턴"] --> GEN
    MODE -->|"예"| GEN["llm.ClaudeGenerator<br/>assert_safe 후 API 호출<br/>(prompts.py: 유형별 답변 지시)"]
    MODE -->|"아니오 / API 오류"| EXT["answer._extractive<br/>노트·요약 + 근거 문단 표시"]
    GEN --> VER["verifier.verify<br/>인용 ID · 미래 이름 · 메타 표현"]
    VER -->|"통과"| OUT["Answer<br/>text, evidence, mode"]
    VER -->|"실패 → 실패 사유를 넣어 1회 재생성"| GEN
    VER -->|"재생성도 실패"| NEU["중립 응답<br/>현재 읽은 범위의 근거만으로는 확인할 수 없어요."]
    NEU --> OUT
    EXT --> OUT
    OUT --> LOG[("store.QueryLogger<br/>data/logs/queries.jsonl")]
    OUT --> SHOW["화면: 답변 + 유형 + 근거 보기(채널·mention type)"]
```

### 단계별 설명

| 단계 | 모듈 | 하는 일 | 이 기술을 쓴 이유 |
|---|---|---|---|
| 읽은 위치 → cutoff | `app.py`, `answer.progress_for`, `store.ProgressStore` | 사이드바에서 고른 "N권 M장까지 읽음"을 그 장의 **마지막 문단 sequence**(`cutoff`)로 바꾸고 JSON에 저장합니다. 읽지 않은 권·장의 제목은 화면에서 숨깁니다. | 이후 모든 단계가 이 정수 하나만 받으면 되므로 경계 로직이 한 곳에 모입니다. 장 제목도 스포일러일 수 있어 UI에서부터 숨깁니다. |
| 인물 인식 | `characters.recognize` | 질문에 나온 이름 중 **cutoff 시점에 알려진 것만** 인물로 인식합니다. 긴 표기부터 맞추고, 낱말 시작에서 시작해 뒤에 조사·호칭만 붙은 경우만 받습니다("세라믹"의 "세라"는 제외). 정체가 공개된 인물은 대표 ID 하나로 바뀝니다. | 정체 공개 전에는 "회색 기사"를 카이든으로 확장하지 않습니다. 사용자가 미래의 이름을 직접 써도 인식되지 않아, 답변이 "그 이름을 안다"는 방향으로 흐르지 않습니다. |
| 질문 유형 분류 | `router.QueryRouter` (`names.py`, `intents.py`) | 질문 속 인물 수(사전 이름 인식)와 의도(예시 질문 임베딩: 처음 / 행적 / 줄거리 / 그 외)로 7유형을 정합니다. 이름은 `{인물}`로 바꾼 뒤 인물 수가 같은 예시 중 가까운 5개의 유사도⁸ 투표로 의도를 정하고, 인물이 없는데 아는 이름과 닮은 낱말이 있으면 `UNKNOWN_NAME`(이름 제안). | 질문마다 필요한 근거가 다릅니다("줄거리"에는 요약, "관계"에는 두 인물이 함께 나온 문단). LLM으로 분류하면 질문 내용이 한 번 더 모델에 나가고 비용이 듭니다. 키워드 규칙은 표현이 조금만 달라도 놓쳐서 예시 임베딩을 씁니다. 이름을 자리표시로 바꿔 특정 인물이 아니라 질문의 형태로 비교합니다. 임베딩을 못 쓰면 키워드 규칙으로 대신합니다. |
| 요약 검색 | `DerivedIndex.summary_context` | cutoff 이하의 장 요약(`S`)을 순서대로 가져오고, 24개를 넘으면 끝난 10장 구간은 구간 요약(`G`)으로 대체합니다. 아직 반영되지 않은 가장 최근 원문 2개를 덧붙입니다. | 긴 작품에서 원문 chunk를 고르게 뽑는 방식은 품질이 떨어집니다. 미리 만든 요약을 쓰면 입력이 짧아지고 사건 순서가 보존됩니다. |
| 인물 사전 채널 (`dict`) | `retriever.by_dict`, `rank_by_question` | 사전에서 그 인물(정체가 공개됐으면 묶어서)이 나온 cutoff 이하 문단(대명사·묘사 포함, `MENTION_TYPES`)을 후보로 받고, 저장된 문단 벡터(`DenseIndex.vectors`)와 질문 벡터의 코사인 순으로 상위 N개를 고릅니다. 임베딩이 없으면 BM25 점수 순(사유 기록). 근거마다 그 문단의 mention type을 적습니다. | top-k 검색은 인물 관련 문단을 일부만 가져옵니다. 사전은 후보를 누락 없이 주고(이름 없이 "그"로만 나온 문단 포함), 임베딩은 그중 질문과 맞는 문단을 고릅니다(사전 = 후보 집합, 임베딩 = 순위). |
| 인물 행적 | `SpoilerSafeRAG.note_chunks` | 그 인물의 장별 노트(`N####`, cutoff 이하, 시간순) 전부 + dict 상위 6 + RRF 상위 3. | "지금까지 X가 한 일"은 top-k로는 다 못 가져옵니다. 노트는 장마다 한두 문장이라 전부 넣어도 짧습니다. RRF는 성격·나이 같은 속성 질문이 행적으로 잘못 분류됐을 때를 보완합니다(단계 4 결정). |
| 관계·첫 등장 | `retriever.by_dict(together=True)`, `first_appearance` | 두 인물의 **공동 등장 문단**(같은 문단 또는 ±1, 질문 유사도 상위 12), 또는 인물이 **처음** 나온 문단(최소 seq, 두 명이면 처음 함께 나온 문단)을 사전에서 찾고, RRF 상위 몇 개를 보탭니다. 첫 등장 문단은 생성기에 따로 알려 줍니다. | 이런 질문은 의미 검색보다 구조화 조회가 정확합니다. 첫 등장은 LLM 없이도 "1권 2장에서 처음 언급돼요."라고 바로 답할 수 있습니다. |
| 하이브리드 검색 | `retriever.hybrid`, `retriever.channel_results` | 채널(`dense`, `bm25`)마다 top 20 순위를 만들고 **RRF**(Reciprocal Rank Fusion, `1/(60+순위)`의 합)로 합치며, 질문 속 인물이 (사전 기준으로) 나오는 문단에 가산점을 줍니다. dense를 못 쓰면(키·캐시 없음, 질문 임베딩 실패) 그 채널만 빼고, 사유를 `RetrievalTrace`에 남겨 답변(`Answer.channels`, `retrieval_note`)과 로그에 기록합니다. | 두 검색의 점수는 단위가 달라 직접 더할 수 없습니다. RRF는 순위만 쓰므로 점수 정규화가 필요 없고, 채널을 더하거나 빼기 쉽습니다. 가산점도 cutoff 이하 사전 조회로 계산합니다. 결과마다 찾은 채널(dense/bm25)을 적습니다. |
| 근거 모음 | `answer.EvidenceSet` | 채널마다 찾은 근거를 하나로 합치며 채널 출처(`Chunk.channels`)와 mention type을 모으고, 검색으로 찾은 원문 문단에 **같은 장 안 앞뒤 ±1문단**(`context`)을 붙입니다. | 대사·장면은 앞뒤 문단을 봐야 누가 한 말인지 알 수 있습니다. cutoff는 항상 장 끝이므로 같은 장 문단은 모두 허용 범위입니다(그래도 cutoff로 거르고 firewall도 다시 검사). 출처 기록은 화면 "검색 정보"와 평가(채널별 기여)에 씁니다. |
| 모르는 이름 | `answer.unknown_name_notice`, `strip_word` | "N권 M장까지의 내용에서는 'X'라는 이름을 찾을 수 없어요. 혹시 'Y'를 말씀하신 건가요?" + 그 낱말이 든 어절을 뺀 질문으로 사실 질문처럼 찾아 답합니다. | 제안·검색 모두 cutoff 이하 자료만 쓰고 그 낱말 자체는 검색에 쓰지 않으므로, 아직 안 나온 이름과 없는 이름의 응답이 글자만 다르고 똑같습니다(불변 규칙 6). |
| firewall | `firewall.enforce` | 모든 경로의 후보를 모아 중복을 없애고, **위치 정보가 없거나 `sequence_end > cutoff`인 것을 차단**합니다. 차단된 ID는 로그에 남깁니다. | 검색기마다 필터를 따로 두면 한 곳이 빠져도 모릅니다. 마지막에 **단일 지점**에서 다시 검사하면, 위의 어느 단계에 버그가 있어도 LLM에 닿기 전에 잡힙니다. 요약도 같은 `Chunk`로 변환되므로 같은 검사를 받습니다. |
| 근거 정렬 | `answer.ask` | 모델에는 근거를 **서술 순서**로, 화면에는 **관련도 순**으로 보여 줍니다. | 노트·요약(정보 상한 = 장 끝)은 같은 장 원문 문단 뒤에 옵니다. 모델이 사건의 선후 관계를 올바르게 이해하게 하고, 사용자는 가장 관련 있는 근거를 먼저 보게 하려는 것입니다. |
| 대화 기록 격리 | `answer.ask` | 이전 대화 중 **생성 당시 cutoff가 현재 cutoff 이하인 턴만**, 최근 4턴까지 모델에 보냅니다. | 진행도를 뒤로 돌렸을 때, 앞서 더 멀리 읽은 상태에서 나눈 대화가 컨텍스트에 남아 있으면 그것이 스포일러가 됩니다(메모리 스포일러). 턴마다 cutoff를 저장해 두어 걸러냅니다. |
| 생성 직전 검사 | `llm.ClaudeGenerator.generate` | API 요청을 보내기 **직전에** `assert_safe`를 한 번 더 실행하고, 위반이면 요청 자체를 보내지 않고 예외를 냅니다. | 이 지점이 "미래 정보가 외부로 나가는" 마지막 관문입니다. 앞 단계가 모두 뚫려도 여기서 막습니다. |
| 답변 생성 | `llm.ClaudeGenerator`, `prompts.py` | 시스템 프롬프트(근거만 사용, 관련 내용이 조금이라도 있으면 아는 만큼 답하고 이야기가 안 끝났다는 이유로 거절하지 않기, 미래 암시 금지, 근거 ID `P/N/S/G` 인용, 회상 시점 구분, 추론 표시, 관련 내용이 전혀 없을 때만 중립 문구)와 `<evidence>`로 감싼 근거, 유형별 답변 지시(`<answer_guide>`), 질문을 Claude(`claude-haiku-5-5`)에 보냅니다. 토큰은 `usage.jsonl`에 기록합니다. | LLM은 근거를 자연스러운 문장으로 엮는 역할만 맡깁니다. 무엇을 보여 줄지는 앞 단계의 코드가 정하므로, 모델이 아는 작품 지식으로 새는 것은 프롬프트 규칙과 사후 검증으로 막습니다. |
| 출력 검증 | `verifier.verify` | ① 인용한 `[P0001]` 같은 ID가 실제 제공된 근거(또는 그 근거 본문이 인용한 ID)인지 ② cutoff 시점에 아직 접하지 않은 이름이 나오는지(질문에 사용자가 직접 쓴 이름은 제외) ③ "나중에 밝혀진다" 같은 미래 암시 표현이 있는지 검사합니다. | 프롬프트로 부탁하는 것만으로는 보장되지 않습니다. 코드로 검사해 실패하면 사유를 넣어 **1회 재생성**하고, 그래도 실패하면 중립 응답으로 바꿉니다. |
| 중립 응답 | `prompts.NEUTRAL_ANSWER` | 답할 수 없을 때는 항상 "현재 읽은 범위의 근거만으로는 확인할 수 없어요." 한 문장만 씁니다. | "스포일러라서 말할 수 없어요"라고 하면 미래에 중요한 무언가가 있다는 사실 자체가 새어 나갑니다. 근거가 없을 때와 막았을 때가 같은 문장이어야 합니다. |
| 대체 경로 | `answer._extractive` | API 키가 없거나 호출이 실패하면 노트·요약은 모두, 원문 문단은 관련도 상위 몇 개를 그대로 보여 줍니다. 첫 등장 질문은 "'X'는 N권 M장에서 처음 언급돼요."로 답합니다. | API 없이도 앱이 동작하고, 장애 때도 안전한(원문 그대로) 응답이 나갑니다. |
| 로그 | `store.QueryLogger` | 질문, cutoff, 질문 유형·의도, 인식한 인물, 모르는 이름, 근거 ID와 채널·mention type, 차단 ID, 모드, 검증 문제를 JSONL로 남깁니다. | 스포일러 사고가 났을 때 원인(어느 근거가 들어갔는지)을 되짚기 위해서입니다. |

---

### 3-1. 화면 (`app.py`, `views.py`)

| 화면 | 보여 주는 것 | 데이터 출처 (모두 cutoff 이하) |
|---|---|---|
| 사이드바 | 권·장 선택(읽지 않은 장 제목 숨김), 허용 범위, 지금까지 등장한 인물 수, 검색 방식, Claude 토글 | `progress_for`, `character_options(cutoff)` |
| 질문 탭 · 답변 | 답변, 유형·생성 모드·근거 수·쓴 채널, 경고(질문 중 빠진 채널, Claude 호출 실패) | `Answer` |
| 질문 탭 · 검색 정보 | 의도(방법·최고 유사도·가까운 예시), 인식한 인물(`display_name`), 모르는 이름 제안과 검색에 쓴 질문, 채널별·종류별 근거 수, 근거 표(ID·위치·종류·채널·인물 표기) | `views.search_info(answer)` |
| 질문 탭 · 예시 질문 | 작품별 예시 중 `after` 장을 읽었고 미래 이름(`future_terms`)이 없는 것 | `data/example_questions.json`, `views.examples_for` |
| 인물 행적 탭 | 인물 선택(많이 나온 순, 정체 공개 후 하나로) → 장별 노트(시간순) → 장마다 그 인물이 나온 문단(표기 굵게, type 표시), 정체 공개 안내 | `character_options`, `notes_of`, `paragraphs_of`, `mentions_in`, `identity_links`(seq ≤ cutoff) |

화면은 LLM을 부르지 않습니다(답변 생성 제외). 브라우저로 가는 데이터는 `views.py`가 cutoff로 거른 것뿐입니다.

## 4. 구간 요약 생성 흐름 (`prepare`의 마지막 단계)

질의 때마다 만드는 것이 아니라 **미리 한 번 만들어 두는** 흐름입니다. 장 요약은 인물 사전 추출(장 순서) 때 이미 만들어졌으므로, 여기서는 10장 구간 요약만 만듭니다. 구간 순서를 지키는 것이 핵심입니다.

```mermaid
flowchart TD
    START(["구간 1(1~10장)부터 순서대로"]) --> IN1["입력 = 이 구간의 장 요약 S<br/>+ 바로 앞 구간 요약(참고)"]
    IN1 --> SAFE1["firewall.assert_safe<br/>입력이 이 구간 끝 이하인지 확인"]
    SAFE1 --> GEN1["요약기 호출<br/>ClaudeSummarizer(--summarize) 또는 ExtractiveSummarizer"]
    GEN1 --> CHK1{"verifier 통과?<br/>미래 이름 · 메타 표현 · 입력에 없는 ID"}
    CHK1 -->|"예"| REC1["구간 요약 G 저장<br/>status = verified"]
    CHK1 -->|"아니오, 1회 재시도 후에도 실패"| FB1["추출식으로 대체<br/>status = fallback, 사유 기록"]
    FB1 --> REC1
    REC1 --> NEXT["다음 구간"]
    NEXT --> START
```

- **재개 가능**: 레코드마다 파일에 저장하고, 이미 있는 유효한 레코드는 건너뜁니다.
- **자동 폐기**: 저장된 입력 해시가 현재 입력(장 요약 텍스트 + 사전 지문)과 다르면 그 구간을 다시 만듭니다.
- **업그레이드**: 이전에 추출식으로 만든 레코드는 Claude로 다시 실행하면 교체됩니다.
- **비용**: `prepare --dry-run`이 Claude 구간 요약의 예상 토큰·비용을 보여 줍니다(『무정』 13구간 약 $0.011).

---

## 5. 세 겹의 방어선

같은 목적의 검사를 단계마다 따로 둔 이유는, **한 곳의 버그나 모델의 실수가 곧바로 유출로 이어지지 않게** 하기 위해서입니다.

```mermaid
flowchart LR
    A["색인<br/>위치 정보 없으면 거부<br/>chunk는 장 경계 불가"] --> B["1차 검색<br/>pre-filter 후 점수 계산<br/>인물 연결은 공개 시점 이후만"]
    B --> C["firewall<br/>단일 지점 재검증"]
    C --> D["2차 생성 직전<br/>assert_safe, 위반 시 요청 안 보냄"]
    D --> E["3차 출력 검증<br/>인용 ID · 미래 이름 · 메타 표현"]
    E --> F["답변"]
```

---

## 6. 모듈과 기술 한눈에 보기

| 모듈 | 역할 | 쓰는 기술·알고리즘 |
|---|---|---|
| `app.py` | 사이드바 읽은 위치, 질문 탭(대화, 검색 정보, 근거 원문, 예시 질문), 인물 행적 탭 | Streamlit (`st.tabs`, 기본 위젯) |
| `views.py` | 화면용 데이터: 검색 정보, 인물 행적(장별 노트 + 등장 문단, 표기 강조), 예시 질문 거르기. 모두 cutoff 이하만 | dataclass, Markdown 이스케이프 |
| `run_app.bat` | 더블클릭 실행: `prepare` 후 앱 시작 | Windows 배치 파일 |
| `config.py` | `.env` 로드(API 키, 소설 경로), 작품별 파생 데이터 경로 | 환경 변수 |
| `models.py` | `Paragraph`, `Chapter`, `Chunk`(근거 공통: 위치, 종류 P/N/S/G, 채널·mention type), `Progress`, `Turn` 자료구조 | dataclass |
| `text.py` | 한국어 단어 분리, 조사 제거 | 정규식, 규칙 기반(형태소 분석기 없음) |
| `corpus.py` | 장 제목 인식·자동 분할, 원문 파싱, sequence 부여, chunking | 규칙 기반 파서, 정규식 |
| `prepare.py` | 소설 준비 명령: 구조 확인 → 임베딩 → 사전 추출 → 요약 생성, 이어서 하기, `--dry-run` | CLI |
| `extraction.py` | 인물 사전 장 순서 추출, 검증, 정체 공개 확인 호출, 이어서 하기 | Claude 구조화 출력(JSON 스키마), 누적 해시 |
| `characters.py` | 인물 사전 조회: 시점별 이름 인식, 등장·공동 등장 문단, 정체 공개 묶음, 장별 노트 | 시점 인식(time-aware) 사전, union-find식 묶음, 최장 일치 |
| `embeddings.py` | OpenAI 임베더(배치·재시도), 테스트용 가짜 임베더 | OpenAI `text-embedding-3-small`, 지수 백오프 재시도 |
| `index.py` | 문단 임베딩 인덱스(Chroma), BM25 인덱스, pre-filter | Chroma `where` 필터, `text_hash` 무효화, BM25, 이분 탐색 |
| `retriever.py` | 채널 검색(dense·bm25 RRF, 인물 사전 dict), 첫 등장, 앞뒤 문단, 최근 장면 | RRF(k=60), 인물 가산점, 후보 집합 + 코사인 순위, 채널 대체 |
| `names.py` | 질문 속 이름 인식, 모르는 이름 제안 | 최장 일치, 자모 편집거리, 시점별 본문 어휘 |
| `intents.py` | 질문 의도 분류 | 예시 질문 임베딩 k-NN(Chroma `intents`), 유사도 가중 투표, 키워드 대체 |
| `router.py` | 질문 유형 판별 | 인물 수 × 의도 결정표 |
| `firewall.py` | 진행도 경계 강제의 단일 지점 | 메타데이터 검사, 중복 제거 |
| `summaries.py` | 장 요약(사전 추출 결과), 10장 구간 요약 생성·캐시·조회 | 구간 순차 생성, 계층적 요약, 입력 해시 |
| `build_summaries.py` | 위 생성의 실행 명령 | CLI, 이어서 하기 |
| `llm.py` | Claude 답변 호출, 토큰 기록 | Anthropic SDK, `claude-haiku-5-5` |
| `prompts.py` | 답변·구간 요약 프롬프트, 유형별 답변 지시, 근거 포맷 | 프롬프트 템플릿 |
| `verifier.py` | 출력·요약 검증 | 정규식, 금지어 사전, 시점별 이름 목록 |
| `answer.py` | 위 전부를 잇는 질의 흐름: 유형별 근거, 모르는 이름 고정 문구, 대체 경로, 로그 (옛 `pipeline.py`) | 오케스트레이션 |
| `store.py` | 진행도 저장, 질의 로그 | JSON, JSONL |
| `usage.py` | API 토큰 사용량 기록, `--dry-run` 토큰·비용 어림 | JSONL, 글자 수 기반 어림 |
| `cli.py` | 명령줄 질의 | argparse |

---

## 7. 예시: 같은 질문이 읽은 위치에 따라 달라지는 과정

질문: **"회색 기사는 누구야?"**

| | 1권 4장까지 읽은 독자 | 2권 4장까지 읽은 독자 |
|---|---|---|
| cutoff | 17 | 30 |
| 인물 인식 | "회색 기사"(C005)만 인식됩니다. 카이든(C006)과의 연결은 공개 seq가 25라 cutoff 17보다 커서 **아직 없는 것**으로 취급됩니다. | 연결(25 ≤ 30)이 살아 있어 회색 기사와 카이든이 한 사람으로 묶이고, 대표 ID 카이든으로 인식됩니다. |
| 질문 유형 | 인물 1명 + 의도 general → CHAR_DETAIL | 인물 1명(대표 ID 카이든) + 의도 general → CHAR_DETAIL |
| 검색 | 사전에서 회색 기사가 나온 1권 문단들(이름뿐 아니라 대명사 "그"·묘사 "회색 갑옷을 입은 기사"로 나온 곳도 기록됨) | 회색 기사·하벨의 아들·카이든으로 나온 문단 전부(1권 포함) |
| firewall | 2권 chunk는 `sequence_end > 17`이라 후보에 오른 적도 없고, 올랐더라도 차단됩니다. | 통과 |
| 검증 | "카이든"이 답변에 나오면 **미래 이름으로 걸러져 재생성**됩니다. | 허용 |
| 결과 | "이름을 밝히지 않은 기사"까지만 답합니다. | 정체가 밝혀진 내용까지 답합니다. |

두 독자의 차이는 모델이 아니라 **`cutoff` 하나**에서 나옵니다. 그 값 하나가 인식, 검색, 검증을 모두 다르게 만듭니다.

---

## 8. 현재 한계 (정직하게)

- 신경망 임베딩은 OpenAI API가 있어야 합니다. 키·캐시가 없으면 BM25만 쓰므로 **의미가 비슷하지만 단어가 다른 질문**에 약해집니다. reranker는 없습니다.
- 라우터와 검증기는 **규칙 기반**입니다. 간접적인 스포일러(이름 없이 결과만 암시)는 이름·표현 수준에서만 잡습니다.
- 사건 레코드와 관계 레코드는 아직 없습니다. 장 요약이 사건 목록을 대신합니다.
- 인물 사전 자동 추출은 LLM 출력이라 대명사·묘사·생략 주어 연결이 틀릴 수 있습니다. 코드 검증은 표기가 본문에 있는지까지만 확인하고, 누구를 가리키는지는 확인하지 못합니다(§8.4 사전 품질 평가에서 사람이 검수).
- 이름 인식은 글자 일치라 이름이 일반 낱말과 같으면(『무정』의 "우선") 구별하지 못합니다.
- 장 제목 자동 인식은 정규식 규칙이라 특이한 형식은 놓칠 수 있습니다.
- 진행도 단위는 **장**입니다(모델은 문단 단위를 지원하지만 UI는 아직 아닙니다).
