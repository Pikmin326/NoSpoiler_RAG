# Spoiler-safe RAG — 초기 버전

## 이번 변경의 요점 (v2 단계 6: 화면)

상세 내용은 [CHANGELOG.md](CHANGELOG.md), 개편 설계와 진행 상황은 [CLAUDE.md](CLAUDE.md), 데이터 흐름은 [DATA_FLOW.md](DATA_FLOW.md)를 보세요.

- **질문 탭 + 인물 행적 탭**: 앱이 두 탭으로 나뉩니다. 사이드바의 읽은 위치는 두 탭에 함께 적용됩니다.
- **검색 정보**: 답변 아래에 질문 유형·의도, 인식한 인물, 채널별 근거 수, 근거마다 위치·종류·가져온 채널·인물 표기(이름·대명사·묘사)를 보여 줍니다. 모르는 이름이면 이름 제안과 실제로 검색에 쓴 질문도 보입니다.
- **인물 행적 탭**: 지금까지 등장한 인물을 고르면 장별 행동 노트가 시간순으로 나오고, 장마다 펼치면 그 인물이 나온 문단 원문을 표기를 굵게 해서 보여 줍니다. LLM 호출이 없고, 정체가 밝혀진 인물은 그 뒤부터 하나로 묶입니다.
- **작품별 예시 질문**(`data/example_questions.json`): 읽은 위치에 맞는 것만 보이고, 아직 나오지 않은 이름이 든 질문은 자동으로 빠집니다. 『무정』은 시연 시나리오 S1~S9.
- 화면용 데이터 가공은 `spoiler_rag/views.py`로 분리해 Streamlit 없이 테스트합니다.

---

독자가 읽은 위치까지만 검색하고 답하는 소설 도우미입니다. 설계 기준은 [spoiler_safe_rag_project.md](spoiler_safe_rag_project.md)를 따릅니다.
이번 버전은 명세서의 **Phase 1**(원문 파싱·sequence 부여·진행도 필터 검색·근거 기반 답변·출처 표시)에 다음 기능을 일부 더했습니다.

- Phase 2: BM25 하이브리드 검색, 인물 사전(시점별 이름·정체 공개)
- Phase 3: 장 요약(인물 사전 추출 결과)·10장 구간 요약(근거·생성 범위 기록), 인물 등장 문단 조회, 첫 등장 조회
- Phase 5: 출력 검증기, 진행도 되돌리기 시 대화 격리, 질의 로그

## 실행

가장 쉬운 방법: 탐색기에서 **`run_app.bat`을 더블클릭**합니다. 소설을 준비(구조 인식 + 요약 생성)한 뒤 웹 UI를 브라우저에서 엽니다(창을 닫으면 종료). 준비는 처음 한 번만 오래 걸리고, 이후에는 이미 처리한 부분을 건너뜁니다.

```powershell
# 의존성 설치 (프로젝트의 .conda 환경 기준)
.\.conda\python.exe -m pip install -r requirements.txt

# (선택) Claude 답변 생성을 쓰려면 .env 파일에 API 키 설정
Copy-Item .env.example .env   # 그 뒤 .env를 열어 ANTHROPIC_API_KEY 값을 채우기

# 웹 UI
.\.conda\python.exe -m streamlit run app.py

# 명령줄
.\.conda\python.exe -m spoiler_rag.cli --book 1 --chapter 4 "회색 기사는 누구야?"

# 소설 준비: 구조 인식 → 신경망 임베딩 → 인물 사전 추출 → 요약 생성 (run_app.bat이 자동으로 실행)
.\.conda\python.exe -m spoiler_rag.prepare                                   # 중간에 멈춰도 이어서 진행
.\.conda\python.exe -m spoiler_rag.prepare --dry-run                         # API 없이 예상 토큰·비용만 출력
.\.conda\python.exe -m spoiler_rag.prepare --embed                           # 문단 임베딩 인덱스 생성 (OPENAI_API_KEY, 비용 발생)
.\.conda\python.exe -m spoiler_rag.prepare --extract --until 5               # 인물 사전을 앞 5장까지 추출 (ANTHROPIC_API_KEY, 비용 발생)
.\.conda\python.exe -m spoiler_rag.prepare --summarize                       # 요약을 Claude로 생성 (비용 발생, 없으면 추출식)
.\.conda\python.exe -m spoiler_rag.extraction --novel data/novels/mujeong --recheck   # API 없이 사전을 지금 규칙으로 재검사
.\.conda\python.exe -m spoiler_rag.prepare --rebuild                          # 요약·임베딩을 처음부터
.\.conda\python.exe -m spoiler_rag.prepare --no-llm                           # API 없이 (요약은 추출식)

# 테스트
.\.conda\python.exe -m pytest -q
```

API 키가 없어도 앱은 동작합니다. 이때는 Claude 대신 **검색된 근거 문단**을 그대로 보여 줍니다. `OPENAI_API_KEY`나 임베딩 인덱스가 없으면 검색은 BM25만 씁니다(사이드바에 사유 표시). 인물 사전(`characters.json`)이 없으면 인물 인식은 꺼지고 검색·요약·스포일러 경계만 동작합니다(샘플 소설은 손으로 만든 사전을 기본으로 씀). 요약 캐시가 없으면 앱이 시작할 때 추출식 요약을 메모리에서 만들어 씁니다.

## 인터페이스

Streamlit 화면입니다. 사이드바 + **질문** 탭 + **인물 행적** 탭.

- 사이드바: 권·장 선택 → 진행도 저장(`data/progress.json`), 허용 범위 표시, 인물 사전 상태, Claude 사용 토글
- **아직 읽지 않은 권·장의 제목은 숨깁니다.** 장 제목도 스포일러가 될 수 있기 때문입니다(예: "마지막 등불").
- 질문 탭: 답변마다 질문 유형·생성 모드와 "검색 정보"(의도, 인식한 인물, 모르는 이름 제안, 채널별 근거 수, 근거마다 위치·종류·채널·인물 표기)와 근거 원문을 펼쳐 볼 수 있습니다. 예시 질문은 읽은 위치에 맞는 것만 보입니다.
- 인물 행적 탭: 지금까지 등장한 인물(많이 나온 순)을 고르면 장별 행동 노트를 시간순으로, 장마다 그 인물이 나온 문단 원문(표기 굵게)을 보여 줍니다. LLM 호출 없음.
- 진행도를 뒤로 돌리면 이후 범위에서 나눈 대화를 화면과 LLM 컨텍스트에서 제거합니다.

## 구조

```
app.py                     Streamlit UI (사이드바 진행도 / 질문 탭 / 인물 행적 탭)
spoiler_rag/
  config.py                경로 설정(.env, 작품별 파생 데이터 경로)
  corpus.py                원문 파싱(# 권 / ## 장 / 빈 줄 문단, 장 제목 자동 인식, 자동 분할), sequence 부여, chunking
  sources.py               PDF·나뉜 파일(폴더) 읽기 → 하나의 # 권 / ## 장 텍스트로 합침
  characters.py            인물 사전 조회 CharacterDict: 시점별 이름 인식, 등장·공동 등장 문단, 정체 공개 묶음, 장별 노트
  embeddings.py            임베딩 모델: OpenAIEmbedder(100개 배치, 지수 백오프), FakeEmbedder(테스트용)
  index.py                 문단 임베딩 인덱스(Chroma) + 문단 BM25 인덱스 (둘 다 pre-filter)
  retriever.py             채널 검색: dense·bm25 RRF, 인물 사전 채널(dict, 질문 유사도 순), 첫 등장, 같은 장 앞뒤 문단
  names.py                 질문 속 이름 인식, 모르는 이름 제안(자모 편집거리)
  intents.py               의도 분류(예시 질문 임베딩, Chroma intents 컬렉션, 키워드 대체)
  router.py                인물 수 × 의도 → 7유형(UNKNOWN_NAME/FIRST/RELATION/CHAR_ACTIVITY/CHAR_DETAIL/SUMMARY/FACT)
  firewall.py              진행도 경계를 강제하는 단일 지점
  llm.py                   Claude 답변 생성 (claude-haiku-5-5, 토큰 기록)
  prompts.py               답변·구간 요약 프롬프트, 유형별 답변 지시
  summaries.py             장 요약(사전 추출 결과, 없으면 추출식) · 10장 구간 요약 생성(구간 순서), 캐시, 조회기
  build_summaries.py       구간 요약 (재)생성 명령
  prepare.py               소설 준비 명령: 구조 확인 + 임베딩(문단·의도 예시) + 사전 추출 + 요약 생성
  verifier.py              출력 검증
  views.py                 화면용 데이터: 검색 정보, 인물 행적(장별 노트 + 등장 문단, 표기 강조), 예시 질문 거르기
  answer.py                전체 질의 흐름: 유형 판별 → 유형별 근거(채널·mention type 기록) → firewall → 생성 → 검증
  store.py                 진행도 저장소, 질의 로그(data/logs/queries.jsonl)
  usage.py                 API 토큰 사용량 기록(data/logs/usage.jsonl), --dry-run 토큰·비용 어림
data/
  sample_novel.txt         테스트용 자작 소설 (2권 8장, 저작권 문제 없음)
  sample_characters.json   샘플 소설의 손으로 만든 정답 인물 사전 (테스트·기본 사전)
  intent_examples.json     의도 분류 예시 질문 (바꾸면 prepare --embed)
  example_questions.json   화면 예시 질문 (작품별, 읽은 위치·미래 이름으로 거름)
  derived/<소설 파일 이름>/  characters.json(자동 추출 인물 사전, 단계 3), summaries.json(구간 요약 캐시), chroma/(문단 임베딩 인덱스), source_preview.txt(PDF·폴더를 합친 본문) — 재생성 가능, 커밋 제외
tests/test_spoiler_safety.py      검색·firewall·검증·메모리 격리
tests/test_dense.py               Chroma pre-filter, 바뀐 문단만 갱신, 재시도, 키 없을 때 BM25 단독 대체
tests/test_characters.py          인물 사전: 이름을 알게 되는 위치, 정체 공개 전후, type 필터, 공동 등장 창, 이름 인식
tests/test_router.py              질문 유형 판별: 결정 순서표, 자리표시, 모르는 이름, 의도 분류(FakeEmbedder)
tests/test_answer.py              유형별 근거: 사전 채널 pre-filter, 관계 교집합, 첫 등장 최소 seq, 미래 이름 = 없는 이름, seq 정렬
tests/test_views.py               화면 데이터: 인물 행적이 cutoff 이하만, 정체 공개 전 분리·후 묶음, 검색 정보, 예시 질문 거르기
tests/test_derived.py             장 요약(사전)·구간 요약의 생성 범위, 캐시 무효화, 검증 실패 처리
tests/test_sources.py             PDF·나뉜 파일 입력
tests/test_mujeong_eval.py        『무정』 질문 세트 회귀 평가 (data/novels/mujeong/ 이 있을 때만, 약 40초)
scripts/eval_mujeong.py           『무정』 질문 33개 평가 (--dense 면 신경망 임베딩, --llm 이면 Claude 답변까지, --llm --dry-run 은 예상 비용만) → docs/무정_테스트_보고서.md
```

## 스포일러 방어선

| 단계 | 구현 |
|---|---|
| 색인 | 모든 chunk에 `sequence_start/end`가 있어야 하고, 위치 메타데이터가 없으면 색인 자체를 거부합니다. chunk는 장 경계를 넘지 않습니다. |
| 1차: 검색 | 신경망 임베딩·BM25 모두 점수 계산 **전에** `sequence_end <= cutoff`로 후보를 자릅니다(임베딩은 허용 범위의 행만 내적). BM25의 문서 빈도도 허용 범위 안에서만 계산합니다. |
| 1차: 인물 사전 | 이름 인식·등장 문단 조회는 모두 cutoff를 받습니다. "회색 기사 = 카이든" 연결(`identity_links`)은 공개 seq 이전에는 쓰지 않습니다. |
| 1차: firewall | 모든 검색 경로의 결과를 한 번 더 검사합니다(메타데이터 없음·경계 걸침·미래 → 차단). |
| 2차: 생성 | `ClaudeGenerator`는 API 요청 직전에 다시 검사하고, 위반이 있으면 요청을 보내지 않고 예외를 냅니다. 프롬프트는 명세서 7.4를 따릅니다. |
| 3차: 검증 | 제공되지 않은 근거 ID 인용, 아직 등장하지 않은 이름, "나중에 밝혀" 같은 메타 표현을 검사합니다. 실패하면 1회 재생성하고, 다시 실패하면 중립 응답으로 대체합니다. |
| 메모리 | 대화 턴마다 생성 당시의 cutoff를 저장하고, 현재 cutoff보다 큰 턴은 컨텍스트에서 제외합니다. |

### 파생 데이터(요약)의 방어

요약도 스포일러가 될 수 있어서, 원문과 같은 방식으로 다룹니다.

- **생성**: 전체 소설을 한 번에 넣지 않습니다. 장 요약은 인물 사전을 장 순서로 추출할 때 함께 만든 것(그 장 본문 + 앞 장까지의 사전만 입력)을 씁니다. 10장 구간 요약은 그 구간의 장 요약과 바로 앞 구간 요약만 입력으로 씁니다(계층적 요약).
- **기록**: 구간 요약마다 `generation_scope_end`, 근거 ID, 모델, 프롬프트 버전, 생성 시각, 검증 상태(`verified`/`extractive`/`fallback`)를 저장합니다.
- **검증**: 생성된 요약에 아직 접하지 않은 이름, 메타 표현, 입력에 없는 ID 인용이 있으면 1회 재생성하고, 그래도 실패하면 추출식으로 대체합니다(`fallback`, 사유 기록).
- **조회**: 요약은 정보 상한(장 끝·구간 끝)을 `sequence_end`로 갖는 `Chunk`로 변환되어, 원문과 같은 firewall을 지납니다. 장 중간까지만 읽었다면 그 장의 요약은 쓰이지 않습니다.
- **캐시 무효화**: 구간 요약에 입력(장 요약 텍스트 + 사전 지문)의 해시를 저장합니다. 사전이나 장 요약이 바뀌면 그 구간이 다시 만들어집니다.
- 인용 ID는 원문 문단 `P`(seq), 장별 인물 노트 `N`, 장 요약 `S`(장 순번), 구간 요약 `G`로 구분합니다. 요약 본문 속 인용(`[S0003]`)도 정보 상한 이하라 답변에서 인용할 수 있습니다.

### 인물 사전의 방어

인물 사전에서 가장 위험한 오류는 정체 공개·지칭 연결을 실제보다 **이르게** 적는 것입니다. 그래서 늦게 연결되는 쪽으로만 틀리도록 만듭니다(CLAUDE.md §3 불변 규칙 5).

- **이름을 알게 되는 시점**: 이름 목록은 그 인물의 `type=name` 표기들이고, 각 이름은 그 표기가 처음 나온 문단부터 인식합니다. 미래 이름은 질문에 써도 인식되지 않고, 답변에 나오면 검증기가 막습니다(`future_terms`). 이미 읽은 본문에 같은 글자가 나왔으면(예: 부사 "우선") 금지어에서 뺍니다.
- **정체 공개**: 숨은 정체는 별개 인물로 등록하고, 본문에 명시된 공개 문단(`identity_links.seq`)부터만 묶습니다(`cluster`). 표시 이름도 그 시점에 아는 이름만 씁니다(`display_name`).
- **자동 추출**(단계 3)은 장 순서로, 그 장 본문과 이전 장까지의 사전만 보고 만듭니다. 표기가 본문에 글자 그대로 있어야 받습니다.

답할 수 없을 때는 미래의 존재를 암시하지 않도록 항상 *"현재 읽은 범위의 근거만으로는 확인할 수 없어요."* 라고만 답합니다.

## 다른 작품 넣기

1. 소설을 예를 들어 `data/novels/`에 둡니다. 저장·처리 권한을 먼저 확인하세요.
   - **텍스트 파일**(UTF-8 또는 CP949): 문단은 빈 줄로 구분합니다. 장 제목 줄("제1장 …", "1장", "Chapter 1", "프롤로그")이 있으면 자동으로 인식합니다. 권까지 나누려면 `# 1권 제목` / `## 1장 제목` 표기를 씁니다. 장 제목이 전혀 없으면 30문단씩 자동으로 나눕니다.
   - **PDF 파일**: 장 사이의 구분 기호(◆, * * *, 글꼴에 없는 기호 등) 또는 장 제목 줄로 장을 나눕니다. 쪽마다 반복되는 머리글·바닥글과 첫 구분선 앞의 짧은 머리말은 빼고, 쪽 너비에서 끊긴 줄은 문단으로 다시 잇습니다. 위키문헌에서 인쇄한 PDF(예: 『무정』)는 장 구분 기호, 넓게 뽑힌 띄어쓰기, 낱말 중간 줄바꿈까지 맞춰 두었습니다.
   - **나뉜 파일**: 파일들을 한 폴더에 넣고 폴더를 지정합니다(.txt와 .pdf 섞어도 됨). 파일 이름의 숫자 순서로 읽습니다(`무정2_…`가 `무정10_…`보다 앞). 한 작품을 나눈 파일이면 장 번호를 파일을 넘어 이어 매기고, 파일마다 장 번호가 1부터 다시 시작하면 파일 하나를 한 권으로 봅니다.
2. `.env`에 `SPOILER_RAG_NOVEL=data/novels/파일이름.txt`(또는 `.pdf`, 또는 폴더 `data/novels/mujeong`)를 적습니다. **폴더·파일 이름은 영문으로 하세요.** Windows에서 chromadb가 한글 경로에 임베딩 인덱스를 저장하지 못합니다(오류 없이 실패해 다음 실행에서 깨짐). `prepare`는 이런 경로를 만나면 임베딩을 거부합니다.
3. 먼저 구조만 확인합니다: `.\.conda\python.exe -m spoiler_rag.prepare --no-llm`. 파일별 장 범위, 본문에서 뺀 줄, 확인이 필요한 파일(파일 이름의 "1장~20장"과 나눈 장 수가 다른 경우)이 출력되고, 합친 본문이 `data/derived/<이름>/source_preview.txt`에 저장됩니다.
4. 인물 사전을 추출합니다: `prepare --extract --dry-run`으로 예상 비용을 본 뒤 `--extract`(CLAUDE.md §5.1).
5. `run_app.bat`을 더블클릭합니다. 요약이 만들어진 뒤 앱이 열립니다.

손으로 만든 인물 사전을 쓰고 싶으면 `.env`에 `SPOILER_RAG_CHARACTERS=경로`를 적습니다. 형식은 `data/sample_characters.json`(CLAUDE.md §5.1)을 따릅니다. 인물이 나오는 모든 문단을 `mentions`에 적고, 나중에 정체가 밝혀지는 인물은 별개 인물로 둔 뒤 `identity_links`에 공개 문단 seq를 적습니다.

## 현재 한계와 다음 단계

- **임베딩**: OpenAI `text-embedding-3-small`을 씁니다. 질문마다 질문 임베딩 API를 한 번 부릅니다(같은 질문은 메모리 캐시). 키·캐시가 없으면 BM25만 쓰므로 묘사형 질문의 검색 품질이 떨어집니다. `--dry-run`의 토큰 수는 글자 수 기반 어림값이고, 단가는 `config.PRICES_USD_PER_MTOK`에 직접 넣어야 비용이 계산됩니다.
- **줄거리 요약**: 장 요약이 24개를 넘으면 끝난 10장 구간은 구간 요약으로 대체합니다(『무정』 100장 시점: 구간 요약 10개). 구간 요약을 Claude로 만들려면 `prepare --summarize`(먼저 `--dry-run`)가 필요하고, 없으면 장 요약 첫 문장을 모은 추출식을 씁니다.
- **추출식 요약**(사전에 없는 장의 장 요약, Claude 없이 만든 구간 요약)은 문장을 그대로 고르는 baseline입니다.
- **인물 사전**은 장소·물건을 넣지 않습니다(인물 위주). 생략 주어(`omitted`)는 기본 검색에서 빠지므로, 화자가 생략된 대사 문단은 사전 채널에 잡히지 않습니다(『무정』 F4: 신우선의 "신문기자" 대사).
- **이름 인식**은 사전 표기의 글자 일치(긴 표기 우선, 뒤에는 조사만)입니다. "우선"(인물)과 부사 "우선"처럼 이름이 일반 낱말과 같으면 구별하지 못합니다.
- **PDF 문단·띄어쓰기 복원**은 추정입니다. 짧은 줄과 여는 따옴표로 시작하는 줄을 문단 경계로 보므로, 줄 끝에 딱 맞게 끝난 문단은 다음 문단과 붙을 수 있습니다. 줄 경계의 띄어쓰기는 문서 안의 어휘로 판단해서 가끔 틀립니다(『무정』에서 "더치더라도" ← "더 치더라도" 같은 경우). 스캔 이미지 PDF(글자 없음)는 읽지 못합니다.
- **장 제목 자동 인식**은 정규식 규칙이라, 특이한 장 제목 형식은 놓칠 수 있습니다(그 경우 자동 분할되거나 장이 합쳐짐). 작품 제목은 파일 이름을 씁니다(『무정』은 폴더 이름 `mujeong`으로 보임).
- **사건 레코드**(명세서 5.5)와 **관계 레코드**(5.6, Phase 4)는 아직 없습니다. 장 요약이 시간순 사건 목록 역할을 대신합니다.
- **라우터·검증기**는 규칙 기반입니다. 간접 스포일러는 이름·표현 수준에서만 잡아냅니다.
- **진행도 단위**는 장입니다. 문단 단위 진행도는 모델(`current_sequence`)이 이미 지원하므로 UI만 추가하면 됩니다.
- 진행도 저장소는 단일 사용자용 JSON 파일입니다.
