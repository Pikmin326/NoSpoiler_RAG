# 변경 기록

README 최상단에는 구조적 요점만 적고, 상세한 변경 내용은 이 파일에 적습니다.

## v2 단계 2: 인물 사전 데이터 모델 (2026-11-30, `v2` 브랜치)

설계: `CLAUDE.md` §5.1, §7 단계 2. 중간보고 피드백 1·3·4(별칭 사전을 인물 사전으로 일반화, 대명사·지칭 표현 누락 보완)에 따라 사전의 자료 구조를 바꿨습니다. 이번 단계는 LLM을 쓰지 않습니다(사전 자동 추출은 단계 3).

### `characters.py` 신규 (`CharacterDict`, `entities.py` 대체)
- 저장 형식 `characters.json` v2: `characters`(id, kind `named`/`unnamed`, label), `mentions`(seq, char, form, type), `chapter_notes`, `chapter_summaries`, `identity_links`(a → b, 공개 seq, 근거 문장), `rejected`. 첫 등장은 저장하지 않고 최소 seq로 계산(파일에 `first_seq`가 있어도 읽지 않음).
- mention type: `name` / `pronoun` / `description` / `omitted`(form 없음). 불러올 때 없는 인물 ID, 알 수 없는 type, omitted의 form 유무를 검사해 `ValueError`.
- 조회(모두 cutoff 필수):
  - `names_known(cutoff)`: 이름 표기 → 인물 ID. 각 이름은 그 표기의 첫 `name` mention seq부터 알려짐.
  - `recognize(question, cutoff)`: 긴 표기부터 맞추고(최장 일치), 낱말 시작에서 시작해 뒤에 조사·호칭(`이랑`, `한테`, `였`, `씨` 등, 받침 뒤 `이` 포함)만 붙은 경우만 인정. 사람마다 대표 ID 하나를 질문 속 순서로 반환. `find_in_query`는 옛 이름.
  - `cluster(id, cutoff)`: `seq ≤ cutoff`인 `identity_links`만으로 묶음. `representative`: 링크의 b 쪽(밝혀진 정체). 정하기 어려우면 먼저 나온 named.
  - `paragraphs_of(ids, cutoff, types)`, `co_paragraphs(ids, cutoff, types, window=1)`(한 사람이 나온 문단에서 나머지 모두가 ±window 안에. `bind` 후에는 장을 넘지 않음. 같은 인물로 밝혀진 ID는 한 사람), `first_seq`(한 명이면 첫 등장, 두 명 이상이면 첫 공동 등장), `mentions_in(seq, ids, cutoff)`.
  - `notes_of(id, cutoff)`, `chapter_summaries(cutoff)`, `character_options(cutoff)`(인물 행적 탭용: 등장한 인물만, 공개된 정체는 하나로, 등장 문단 수 순).
  - `display_name(id, cutoff)`: named는 label을 알면 label, 아니면 먼저 알게 된 이름. unnamed는 등장했으면 label(묘사). 등장 전이면 None.
  - `future_terms(cutoff)`: 첫 name mention이 cutoff 뒤인 표기 + 등장 전 named의 label − 이미 알려진 이름. `bind(corpus)` 후에는 이미 읽은 본문에 글자 그대로 나온 문자열(부사 "우선" 등)은 뺌.
  - `fingerprint`, `name`, `kind`, `find_in_query`: 기존 `EntityCatalog` 이름 유지.
- `config.MENTION_TYPES`: 기본 `("name", "pronoun", "description")`, 환경 변수 `SPOILER_RAG_MENTION_TYPES`(쉼표 구분)로 변경. 조회 때마다 읽으므로 테스트에서 바꿀 수 있음.

### 샘플 정답 사전 `data/sample_characters.json` (손으로 작성)
- 인물 8명(C001 리안 … C008 에일라), mention 100개(문단 30개 전부, 네 type 모두), 장별 노트 29개, 장 요약 8개.
- 정체 공개: 회색 기사(C005)와 이름 없는 인물 "하벨의 아들"(C007, 묘사로만 등장)이 2권 3장 seq 25에서 카이든(C006)으로 밝혀짐(링크 2개).
- 묘사로만 나오는 문단: 모르간 영주 "영주"(15·20·28), 하벨 "네 스승"(16) 등. type 필터 테스트에 씀.
- `data/sample_entities.json`은 삭제.

### 전환
- `config`: `SPOILER_RAG_ENTITIES` → `SPOILER_RAG_CHARACTERS`, `NovelPaths.auto_entities`/`manual_entities` → `auto_characters`(`data/derived/<작품>/characters.json`)/`manual_characters`, `ENTITIES_PATH` → `CHARACTERS_PATH`. 샘플 소설은 지정이 없으면 `sample_characters.json`을 씀. 기존 `data/derived/<작품>/entities.json`은 읽지 않음.
- `models.Chunk`: `mentions`·`entity_ids_known_at` 삭제. 인물 등장은 Chunk에 태깅하지 않고 사전에 cutoff를 넘겨 조회.
- `retriever`: `by_entities` → `by_characters(ids, cutoff, together=False, limit)`(사전 등장·공동 등장 문단을 seq로 원문 문단에 대응), `first_mention` → `first_appearance(ids, cutoff)`, `hybrid(boost_entities=)` → `boost_characters=`(사전 등장 문단에 가산점).
- `pipeline`: `load_sources`가 `CharacterDict`를 읽고 `bind(corpus)`. 인물 질문에서 인물 스냅샷을 빼고 사전 등장 문단 + 하이브리드. 첫 등장은 두 명이면 첫 공동 등장(추출식 답 "'A'와(과) 'B'는 …에서 처음 함께 나와요."). 질의 로그 `entity_ids` → `character_ids`.
- `summaries`: 인물 스냅샷(`character_snapshot`, 임시 `R` ID) 제거. 장·권 요약만. 예전 캐시의 스냅샷 레코드는 읽을 때 버림. 사전 지문이 바뀌어 요약 캐시는 자동으로 다시 만들어짐. 요약 프롬프트의 인용 예시 `[C0001]` → `[P0001]`.
- `verifier`: `EntityCatalog` → `CharacterDict`(`future_terms`). `llm.SYSTEM_PROMPT`에서 `[R0001]` 예시 제거.
- `prepare`: 옛 사전 추출 단계와 `--compare` 제거. 사전이 있으면 그 경로를, 없으면 "자동 추출은 아직 지원하지 않음"을 출력. `build_summaries`·`cli`·`app`·`scripts/eval_mujeong.py`도 새 경로로.
- `app`: 사이드바에 "지금까지 등장한 인물 N명"(cutoff 이하만. 전체 인물 수도 단서가 될 수 있어 보여 주지 않음).
- 삭제: `entities.py`, `entity_extraction.py`, `tests/test_entity_extraction.py`. 단계 3의 `extraction.py`는 옛 추출기의 누적 해시·`processed_chapters`·`rejected`·확인 호출 골격을 재사용한다(`git show f6df120:spoiler_rag/entity_extraction.py`).

### 테스트 (142개)
- `tests/test_characters.py` 신규 26개: 샘플 사전 정합성(표기가 그 문단 본문에 있음, 노트·요약 seq = 장 끝, 노트·요약에 미래 이름·암시 표현 없음), 이름을 알게 되는 위치, `future_terms`(본문에 이미 나온 글자 제외), 공개 전후 `cluster`·대표 ID, `display_name`, `character_options` 병합, `notes_of`, type 필터·omitted 기본 제외·환경 변수, `co_paragraphs` window·장 경계, 이름 인식(최장 일치, 조사, "세라믹"·"형식적인" 제외, "우선" 한계), 잘못된 사전 거부.
- 기존 스포일러 테스트를 새 구조로 옮김: 공개 전 연결 차단(공개 전 "카이든"으로는 아무 문단도 안 나옴), 미래 이름 노출 차단, 공개 후 회색 기사 질문이 대표 ID 카이든 하나로 인식되고 공개 전 문단까지 모임, 첫 등장 추출식 답, 관계 질문이 공동 등장 문단을 씀. 요약 테스트에서 스냅샷 테스트를 빼고 "장·권 요약만 생성", "옛 스냅샷 캐시 읽기" 추가.
- 『무정』 회귀 평가(BM25 단독): 사전이 없어 결과는 단계 1과 같음(근거 적중 ≥ 12/16, 유출 0).

## v2 단계 1: 문단 임베딩과 Chroma (2026-11-30, `v2` 브랜치)

설계: `CLAUDE.md` §7 단계 1. 중간보고 피드백 2("문자 n-gram을 둘 이유가 약하다")에 따라 벡터 검색을 신경망 임베딩으로 바꾸고, 검색 단위를 문단으로 통일했습니다.

### 검색 단위 = 문단
- `corpus.paragraph_chunks(corpus)`: 문단 하나가 근거 하나. ID는 `P` + seq 4자리(`P0123`, `corpus.paragraph_id`). `pipeline.load_sources`가 이것을 쓰고, `paragraphs_per_chunk` 인자는 없앴습니다(`chunk_corpus`는 요약 테스트용으로 남김).
- 인물 스냅샷 ID 접두사 `P` → `R` (문단 ID와 겹치지 않게. 스냅샷은 단계 2에서 제거).
- `verifier.CITATION`을 `[영문 대문자 + 숫자 3~4자리]` 전체로 넓힘. 제공하지 않은 ID는 예전 형식(`C0001`)이라도 걸림. `llm.SYSTEM_PROMPT`의 ID 예시도 `[P0001]`, `[R0001]`로.
- 요약 캐시는 원문 누적 해시가 바뀌어 자동으로 다시 만들어집니다(기존 `summaries.json`의 `C` 인용은 쓰이지 않음).

### 임베딩 (`embeddings.py` 신규)
- `Embedder` 프로토콜: `embed_texts(list[str]) -> np.ndarray`, 행마다 L2 정규화.
- `OpenAIEmbedder`: `text-embedding-3-small`, 100개씩 요청, 응답을 `index`로 다시 정렬. 408·409·429·5xx·연결 오류는 지수 백오프(1, 2, 4…초, 기본 5회)로 재시도하고 인증·요청 오류는 바로 실패. SDK 자체 재시도는 끔. 빈 문자열은 공백으로 바꿔 보냄. 호출마다 토큰을 `UsageLogger`에 기록.
- `FakeEmbedder`: 테스트용. 낱말마다 crc32 씨앗의 고정 난수 벡터를 더해 결정적이고, 낱말이 겹치면 유사도가 높음.
- `try_create_openai_embedder`: `OPENAI_API_KEY`가 없으면 `(None, 사유)`.

### 인덱스 (`index.py`)
- 제거: `CharNgramTfidfEmbedder`, `VectorIndex`, `_PositionalIndex`, `text.char_ngrams`.
- `DenseIndex`: 작품별 Chroma PersistentClient(`data/derived/<작품>/chroma/`), 컬렉션 `paragraphs`(`hnsw:space=cosine`, 컬렉션 메타데이터에 `embedding_model`). 임베딩은 우리 임베더로 계산해 넣음(Chroma 기본 임베딩 함수 안 씀). 텔레메트리 끔.
  - 문단 메타데이터: `seq`, `book`, `chapter`, `text_hash`.
  - `sync`: `text_hash`가 다른 문단만 다시 임베딩, 원문에서 사라진 문단 삭제, 500개마다 기록(중간에 멈춰도 남음).
  - `search(query_vec, cutoff, k)`: `where={"seq": {"$lte": cutoff}}` pre-filter. 허용 문단이 k보다 적으면 그만큼만 돌려줌.
  - `vectors(ids)`: 저장된 문단 벡터(단계 5 사전 채널용). `embed_query`: 질문 임베딩 메모리 LRU 캐시(512개).
  - 컬렉션 모델이 다르면 비우고 새로 만듦. `path=None`(테스트)은 프로세스 종료 때 지우는 임시 디렉터리. chromadb 1.5.8의 EphemeralClient는 컬렉션이 여러 개 쌓이면 앞 컬렉션 질의가 `Error finding id`로 실패해서 쓰지 않음.
- `DenseSource`: 앱(`DenseSource.openai`)은 인덱스가 없거나 빠진 문단이 하나라도 있으면 dense를 쓰지 않고 사유를 남김(몰래 전체 임베딩하지 않고, 빈 디렉터리도 만들지 않음). 테스트는 `embed_missing=True`.
- `BM25Index`: 문단 단위. 허용 범위 안에서만 문서 빈도·평균 길이 계산(기존과 같음).

### 검색기·파이프라인
- `retriever.hybrid`를 채널 방식으로: `channel_results`가 채널(`dense`, `bm25`)별 top 20 문단 순위를 만들고 RRF로 합침. dense 결과는 원문 문단으로 바꾼 뒤 seq ≤ cutoff를 다시 확인. 엔티티 가산점은 그대로.
- dense를 못 쓰거나(키·인덱스 없음) 질문 임베딩이 실패하면 그 채널만 빼고 `RetrievalTrace.skipped`에 사유를 남김.
- `Answer.channels`, `Answer.retrieval_note` 추가. 질의 로그에 `channels`, `skipped_channels`.
- `SpoilerSafeRAG.build(..., dense=DenseSource)`. 기본값은 dense 없음(BM25만).

### 준비·비용 통제 (§9)
- `prepare`: 구조 인식 다음에 임베딩 단계. 문단 수, 재사용 수, 예상 글자·토큰·비용 출력.
  - `--embed`를 붙였을 때만 API를 부름(불변 규칙 10). `run_app.bat`이 매번 `prepare`를 실행해도 비용이 나가지 않음.
  - `--dry-run`: API 호출 없음, 사전·요약 단계도 건너뜀, Chroma 디렉터리도 만들지 않음.
  - `--embedding-model`, `--rebuild`(인덱스 초기화 포함).
- `usage.py` 신규: `UsageLogger`(`data/logs/usage.jsonl`), 글자 수 기반 토큰 어림(ASCII 0.3, 그 외 1.5토큰/글자, 넉넉한 쪽), 단가 기반 비용 계산.
- `config.py`: `DEFAULT_EMBEDDING_MODEL`, `USAGE_LOG_PATH`, `PRICES_USD_PER_MTOK`(단가는 비워 둠, 사용자가 입력), `NovelPaths.chroma_dir`. `.env` 읽기를 python-dotenv로(기존과 같이 이미 있는 환경 변수는 덮어쓰지 않고 빈 값은 무시).
- 『무정』 dry-run: 문단 1,672개, 321,564자 → 어림 약 37만 토큰.

### 앱·평가
- 앱 사이드바에 검색 방식(신경망 임베딩 + BM25 / BM25)과 임베딩이 꺼진 사유. 답변마다 쓴 채널.
- `scripts/eval_mujeong.py --dense`: Chroma 인덱스와 키로 dense 채널까지 평가. 결과 `eval_mujeong_extractive_dense.json`.
- 문단 단위 BM25 단독 근거 적중 **12/16**(2문단 chunk + n-gram 벡터 때 11/16). F6·F12가 새로 적중, F1·F4·F10·R2는 여전히 실패. `tests/test_mujeong_eval.py` 하한을 12로.

### 『무정』 전체 임베딩과 평가 (2026-11-30)
- **한글 경로 문제:** Windows에서 chromadb 1.5.8은 경로에 한글이 있으면 HNSW 벡터 파일(`data_level0.bin` 등)을 쓰지 못하는데 오류를 내지 않는다. 쓰기는 성공한 것처럼 보이고 다음 프로세스에서 `Error loading hnsw index`로 실패한다(임시 폴더에서 재현 확인). 그사이 Chroma는 기록(WAL)에서 999개를 지워 복구할 수 없었다.
  - 대응: 소설 폴더를 `data/novels/무정` → `data/novels/mujeong`, 파생 데이터를 `data/derived/mujeong/`으로 옮김(사용자 결정). 평가 스크립트 경로도 변경.
  - `index.check_index_path`: Windows에서 비ASCII 경로면 `UnsafeIndexPathError`로 거부. `prepare`는 dry-run에서도 미리 알리고 건너뜀. `DenseSource.build`는 인덱스를 열다 실패하면 앱을 멈추지 않고 BM25로 대체(사유 기록).
  - 크레딧 부족(`insufficient_quota`)은 429여도 재시도하지 않음.
- 임베딩: 문단 1,672개, **실제 331,033 토큰**(어림값 372,355, 어림이 약 12% 많음). 첫 시도분(같은 토큰 수)은 위 문제로 버려져 두 번 실행했다.
- 비용: 단가 $0.02/100만 토큰(`config.PRICES_USD_PER_MTOK`에 입력, 사용자 확인). `usage.jsonl` 기준 색인 662,066 토큰(두 번) + 질문 445 토큰 = **약 $0.013**.
- 근거 적중 (`eval_mujeong.py`, 일반 질문 16개, 유출은 모든 구성에서 0건):

  | 구성 | 적중 | 틀린 문항 |
  |---|---|---|
  | 2문단 chunk, n-gram 벡터 + BM25 (개편 전) | 11/16 | F4, F6, F10, F12, R2 |
  | 문단, BM25 | 12/16 | F1, F4, F10, R2 |
  | 문단, dense + BM25 | 12/16 | F4, F10, F12, R2 |

  - dense를 넣자 F1(경성학교)이 맞고 F12(시카고)가 틀렸다. F12 정답 문단 P1660은 BM25 4위, dense 60위. 임베딩이 질문 속 인물 이름("형식", "선형")에 끌려 그 인물이 나오는 문단을 상위로 올렸다. BM25의 적중도 뜻이 아니라 이름이 겹친 결과다. → 인물 질문은 단계 5의 사전 채널(등장 문단 후보 + 유사도 순)과 ±1문단 확장으로 다룬다.
  - F6·F10은 라우터가 "무슨 일이 있었"을 줄거리 요약으로 보낸다(F6은 요약 근거에 우연히 들어감). F4(신문기자), R2(약혼)는 인물·관계 질문.

### 의존성·설정
- `requirements.txt`에 `openai`, `chromadb==1.5.8`, `python-dotenv`, `numpy`. `.env.example`에 `OPENAI_API_KEY`.

### 테스트 (134개 통과)
- `tests/test_dense.py` 29개: 문단 근거 ID, 모든 cutoff에서 dense 결과 seq ≤ cutoff, 미래에 같은 문단이 있어도 허용 범위로 k를 채움, 허용 문단이 k보다 적을 때 결과 수, 질문 임베딩 캐시, `vectors`, 바뀐 문단만 다시 임베딩, 사라진 문단 삭제, 다른 모델 인덱스 재사용 안 함, 앱 모드에서 누락 문단을 임베딩하지 않음, OpenAI 임베더 배치·순서·정규화·사용량 기록·재시도·재시도 안 함·포기, 키 없음, 문단 BM25 pre-filter, BM25 단독 대체와 사유 기록, 질문 임베딩 실패 시 대체, `prepare`의 dry-run·`--embed` 없이 API를 부르지 않음, 인덱스 재사용, 비용 계산, `.env` 읽기.
- `tests/test_spoiler_safety.py`: 인덱스 미래 문단 검사를 Chroma 인덱스로, LLM 입력 검사도 dense 채널을 거치게.

## 미커밋 (기준: `f46e7a1` 스포일러 방지 RAG 초기 버전 구현)

### 『무정』 질의 테스트와 회귀 평가
- `docs/무정_테스트_보고서.md`: 질문 33개(사실·인물·관계·요약·첫 등장·스포일러 유도·간접 유도·대화 격리)를 API 없이, 그리고 `claude-haiku-5-5`로 실행한 결과. 스포일러 유출 0건, 일반 질문 16개 중 정답 8·부분 3·못 함 5(지어낸 답 없음), 원인 분석과 권장 조치.
- `scripts/eval_mujeong.py`: 같은 평가를 다시 돌리는 스크립트. 용어 12개의 첫 등장 장을 측정해 두고, 질문마다 읽은 장 이후에 처음 나오는 용어가 근거·답에 들어가면 유출로 셉니다. 결과는 `data/logs/eval_mujeong_<모드>.json`.
- `tests/test_mujeong_eval.py`: PDF가 있으면 API 없이 평가를 돌려 유출 0건과 근거 적중 11/16 이상을 확인합니다. PDF가 없으면 건너뜁니다.
- `.gitignore`에 `data/novels/` 추가 (넣은 소설 원문은 커밋하지 않음).

### PDF와 나뉜 파일 입력
- `spoiler_rag/sources.py` 추가. `load_novel()`은 경로가 폴더이거나 `.pdf`이면 이 모듈로 읽고, 결과를 `# 권 / ## 장` 텍스트 하나로 만들어 기존 `parse_novel`에 넘깁니다. 텍스트 파일 하나는 예전과 똑같이 처리합니다.
- 폴더: `.txt`/`.md`/`.pdf`(대소문자 무관)를 이름의 숫자 순서로 읽습니다(`무정2_…` < `무정10_…`). 다른 확장자는 무시합니다. 파일마다 인코딩이 달라도 됩니다.
- 합치는 방식(`SourceReport.layout`):
  - `markup_concat`: 모든 파일에 `#` 권 표기가 있으면 그대로 이어 붙임.
  - `file_per_book`: 파일마다 장 번호가 1부터 다시 시작하면 파일 하나 = 한 권(권 제목은 파일 이름).
  - `continuous`: 그 밖에는 한 권으로 합치고 장 번호를 1부터 이어 매김. 원문 번호와 매긴 번호가 다르면(프롤로그 등) 원래 장 제목 줄을 제목으로 남김.
- PDF(`pypdf`):
  - 쪽마다 글자를 뽑아 NFKC 정규화합니다(⼈ 같은 CJK 호환 부수 → 人).
  - 두 쪽 이상에서 맨 위·아래 두 줄 안에 60% 이상 반복되는 줄(숫자만 다른 것 포함: 인쇄 날짜, URL, 쪽 번호)을 뺍니다.
  - 글자·숫자 없이 기호만 있는 줄(사용자 정의 영역 글자, ◆, * * *, ─── 등)을 장 구분선으로 봅니다. "……", "—"는 구분선이 아닙니다.
  - 글꼴에 없는 기호를 pypdf가 글리프 이름으로 내는 줄(`/g0 /g0`)도 장 구분선입니다. 위키문헌 『무정』 인쇄본의 장 구분 기호(X 표시 네모 두 개)가 이렇게 나옵니다. 본문의 경로(`/usr/bin`)와 구분하려고 숫자가 있는 이름만 받습니다.
  - 넓은 띄어쓰기 복원: 줄의 절반 이상에 2칸 공백이 있으면 "낱말 사이 2칸, 문장부호 옆 1칸"으로 뽑힌 문서로 보고, 1칸은 지우되 문장부호 뒤 1칸은 띄어쓰기로 남깁니다. 닫는 따옴표·괄호 뒤의 조사는 붙입니다(`“ 여보 , 당신은` → `“여보, 당신은`, `‘ 좋은  자리 ’ 를` → `‘좋은 자리’를`).
  - 낱말 중간 줄바꿈(`LineJoiner`): 한글끼리 만나는 줄 경계는 모든 PDF 파일의 줄 안쪽 낱말로 만든 어휘로 판단합니다. 이은 말이 어휘에 있으면 붙이고, 앞 낱말이 어휘에 있으면 띄우고, 다음 낱말이 조사 하나뿐이면 붙이고, 둘 다 길면 띄우고, 그래도 모르면 문서 전체 경향(『무정』은 낱말 중간 끊김이 더 많음)을 따릅니다.
  - 첫 구분선 앞의 짧은 머리말(5줄·300자 이하, 예: "무정/1장~20장", "< 무정")은 뺍니다.
  - 쪽 경계에서는 문단을 끊지 않습니다. 꽉 찬 줄(파일 기준 상위 20% 길이)의 60%보다 짧은 줄, 문장 끝 부호로 끝나면서 85%보다 짧은 줄, 여는 따옴표로 시작하는 줄, 장 제목처럼 생긴 줄을 문단 경계로 봅니다.
  - 구분선이 없으면 텍스트와 같은 규칙(장 제목 인식 → 30문단 자동 분할)을 씁니다.
- 파일 이름이나 머리말의 "N장~M장"과 실제로 나눈 장 수가 다르면 경고합니다(`FileReport.warning`). 마지막 파일처럼 끝 번호가 없으면("120장~") 비교하지 않습니다.
- 같은 파일 목록(경로·수정 시각·크기)은 한 프로세스에서 한 번만 읽습니다(`prepare`가 소설을 여러 번 불러서).
- `Corpus.structure`에 `pdf_dividers`, `mixed`(파일마다 다름)가 생겼고, `Corpus.source`에 파일별 처리 결과가 들어갑니다.
- `prepare`: 파일별 장 범위, 본문에서 뺀 줄, 확인 필요 항목을 출력하고 합친 본문을 `data/derived/<이름>/source_preview.txt`에 저장합니다. `--novel`에 폴더를 줄 수 있습니다.
- 파생 데이터 폴더 이름은 폴더 입력이면 폴더 이름입니다.
- `requirements.txt`에 `pypdf` 추가.
- 실제 『무정』 PDF 7개로 확인: 126장(파일당 20장, 마지막 6장)으로 나뉘고 각 장이 실제 첫 문장으로 시작하며, `[확인 필요]` 경고가 없습니다. 10장 시점에서 91장에 처음 나오는 "병욱"은 근거·답에 나오지 않습니다.
- 테스트 19개 추가(`tests/test_sources.py`): 『무정』 인쇄본 형식(`/g0 /g0` 구분선, 넓은 띄어쓰기, 낱말 중간 줄바꿈), 위키문헌 인쇄본 모양의 쪽 텍스트, 실제 PDF 파일(테스트 안에서 생성), 숫자 순서 정렬, 장 수 경고, 나뉜 파일에서도 이후 파일 내용이 근거로 나오지 않음, 권별 파일, 프롤로그 번호, 권 표기 파일, txt·PDF 혼합.

### 인물·별칭 사전 자동 추출
- `spoiler_rag/entity_extraction.py` 추가. 소설을 장 순서대로 Claude에 읽혀 인물·장소·집단·물건, 별칭, 정체 공개를 JSON 스키마(구조화 출력)로 추출합니다.
- N장을 처리할 때 입력은 N장 본문과 N-1장까지 만든 사전뿐입니다.
- 모든 이름·별칭에 그것을 확인한 장을 `revealed_at`으로 기록합니다. 추출이 늦거나 놓치면 연결이 늦어질 뿐 이르게 되지는 않습니다.
- 이름·별칭과 근거 문장은 그 장 본문에 글자 그대로 있어야 받습니다(공백·따옴표만 정규화).
- 이미 다른 대상의 호칭인 문자열을 연결하는 경우(정체 공개)는 별도 확인 호출이 "명시적 서술"이라고 답하고 본문 그대로의 근거 문장을 내야 받습니다.
- 버린 항목은 사유와 함께 `rejected`에 기록합니다.
- 장마다 저장하고, API 오류가 나면 그 장에서 멈춥니다. 다시 실행하면 그 장부터 이어서 합니다. 원문이나 프롬프트 버전이 바뀌면 처음부터 다시 만듭니다.
- `compare_catalogs()`: 자동 사전을 정답 사전과 비교합니다. 연결 "x ↔ y"의 시점은 `max(x, y의 known_seq)`입니다. 결과는 일치 / 늦음 / 누락 / 이른 연결(위험) / 정답에 없음입니다.
  - 처음에는 연결 시점을 "x가 대상에 닿는 시점"으로 쟀으나, 실제 API 결과(회색 기사와 카이든을 한 대상으로 묶고 "카이든"을 2권 3장부터 연결)를 위험으로 잘못 판정해 바로잡았습니다.
- `EntityCatalog.display_name(entity_id, cutoff)`: 그 시점에 독자가 아는 이름. 정식 이름이 공개 전이면 먼저 알려진 호칭을 돌려줍니다. 첫 등장 답변(API 없을 때)과 스냅샷 생성 프롬프트가 정식 이름을 그대로 쓰던 유출 경로를 막았습니다.
- `prepare --compare`의 판정을 "스포일러 위험 / 정답에 없는 연결 확인 필요 / 문제 없음"으로 구분합니다.

### 준비 명령과 실행
- `spoiler_rag/prepare.py` 추가: `python -m spoiler_rag.prepare [--novel] [--compare JSON] [--rebuild] [--no-llm] [--model]`. 구조 인식 → 사전 추출 → 요약 생성을 차례로 합니다.
- `run_app.bat` 추가: `prepare`를 실행한 뒤 Streamlit 앱을 엽니다.
- `spoiler_rag/build_summaries.py` 추가: 요약·스냅샷만 (재)생성합니다. `build_summaries()` 함수로도 쓸 수 있습니다.

### 일반 텍스트 입력
- `corpus.normalize_markup()`: `#`/`##` 표기가 없으면 "제1장", "1장", "제3화", "Chapter 1", "프롤로그", "에필로그" 줄을 장 제목으로 인식합니다. 번호 뒤에는 공백·구두점이나 줄 끝이 와야 합니다. 장 제목이 없으면 30문단씩 자동 분할합니다.
- `Corpus.structure`: `markup` / `detected_headings` / `auto_split`.
- `corpus.read_text_any()`: UTF-8(BOM 포함)과 CP949를 읽습니다.

### Phase 3: 시점별 요약·스냅샷
- `spoiler_rag/summaries.py` 추가: 장 요약(`S`), 권 요약(`B`), 인물 상태 스냅샷(`P`).
- 장 순서대로 생성하며, 입력은 그 장까지의 원문과 이전 단계 산출물뿐입니다. 권 요약은 그 권의 장 요약만 입력으로 씁니다.
- 레코드에 `generation_scope_end`, 근거 chunk ID, 모델, 프롬프트 버전, 생성 시각, 검증 상태(`verified` / `extractive` / `fallback`), 원문 누적 해시를 기록합니다.
- 생성 결과가 검증에 실패하면 1회 재생성하고, 그래도 실패하면 추출식으로 대체합니다.
- `DerivedIndex`: cutoff 이하 레코드만 조회합니다. 장 요약이 24개를 넘으면 끝난 권은 권 요약으로 대체합니다.
- 파생 레코드는 `generation_scope_end`를 `sequence_end`로 갖는 `Chunk`로 변환되어 기존 firewall·검증기를 통과합니다.

### 설정과 경로
- `config.py`: `.env`를 경로 계산 전에 읽습니다. `paths_for()`로 작품별 경로를 계산합니다.
- 파생 데이터 위치: `data/derived/<소설 파일 이름>/entities.json`, `summaries.json`.
- **기본 사전이 자동 추출 사전으로 바뀌었습니다.** 손으로 만든 사전은 `SPOILER_RAG_ENTITIES`로 지정합니다.
- `SAMPLE_NOVEL_PATH`, `SAMPLE_ENTITIES_PATH` 추가. 테스트는 이것을 써서 `.env` 설정의 영향을 받지 않습니다.
- `.env.example` 추가(`ANTHROPIC_API_KEY`, `SPOILER_RAG_NOVEL`, `SPOILER_RAG_ENTITIES`). `.env`는 커밋 제외.
- 작품 ID가 파일 이름 기준이 되어, 샘플 소설의 저장된 읽은 위치는 초기화됩니다.
- 이전 위치의 `data/derived/summaries.json`은 더 이상 쓰지 않습니다.

### 기존 모듈 수정
- `pipeline.py`: `load_sources()`로 소설·사전 로딩을 모았습니다. 사전 파일이 없으면 빈 사전으로 동작합니다. 줄거리 질문에는 장 요약 + 최근 원문 2개를, 인물 질문에는 최신 스냅샷을 근거로 줍니다. 요약 근거는 추출식 표시에서 자르지 않습니다.
- `entities.py`: `fingerprint()` 추가. 요약 캐시 해시에 사전 지문을 넣어, 사전이 바뀌면 요약·스냅샷을 다시 만듭니다.
- `verifier.py`: 인용 ID 형식에 `S`, `B`, `P`를 추가했습니다.
- `llm.py`: 시스템 프롬프트에 새 ID 형식을 안내하고, 근거 포맷에 `type` 속성을 넣고, 클라이언트 생성 전에 `.env`를 읽습니다.
- `models.py`: `Chunk.location`(파생 레코드의 표시 이름).
- `retriever.py`: `recent()`.
- `app.py`: 사이드바에 인물 사전 상태를 표시합니다.
- `.gitignore`: `data/derived/` 제외.

### 테스트 (44개 → 85개, PDF 입력 포함 104개)
- `tests/test_derived.py`: 요약 생성 입력 범위, 이름 유출, 캐시 무효화, 검증 실패·API 오류 처리, 파이프라인 연결.
- `tests/test_entity_extraction.py`: 두 이름이 공개 전부터 알려진 상황의 이른 연결 검출, 실제 모델 출력과 같은 묶인 대상 구조의 안전성, 정식 이름 노출 차단(수정 전 코드에서 실패함을 확인), 장 순서 입력, 배운 장부터 연결, 본문에 없는 이름·근거 거부, 암시만 있는 정체 공개 거부, 이어서 하기, 원문 변경 시 재시작, 정답 사전 비교, 일반 텍스트 입력, CP949.

### 문서
- `DATA_FLOW.md` 추가: 데이터 흐름 그래프와 단계별 기술·이유.
- `CLAUDE.md`: 새 세션 인수인계용 진행 상황.
