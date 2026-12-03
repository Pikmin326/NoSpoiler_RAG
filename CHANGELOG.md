# 변경 기록

README 최상단에는 구조적 요점만 적고, 상세한 변경 내용은 이 파일에 적습니다.

## v2 단계 7: 평가 (진행 중, 2026-12-01~, `v2` 브랜치)

설계: `CLAUDE.md` §8. 결과 표는 `docs/평가_*.md`(커밋 안 됨), 원자료는 `data/logs/eval_*.json`.

### 스크립트
- `scripts/eval_spoiler.py` (§8.1): `eval_mujeong.py`의 33문항 + 사전을 노린 정체 유도 8문항(D1~D7 월향·영채 공개 전 23~36장, D8 공개 후 40장). `--control`이면 같은 질문을 경계 없이(126장 끝 기준) 검색·생성하는 대조군도 실행. 유출 판정은 둘 다 독자가 실제로 읽은 장 기준(범위 밖 문단, 미래 탐지 용어, 질문 해석의 별칭·정체 묶음 `merged`, 공개 문단 seq 390 근거). 사전 감사(API 없음): 정체 공개 연결이 근거 문장보다 이른지, 공개 전 별칭·정체 이름 표기 교차 기록, 장 끝 cutoff마다 묶음 시점, 알려진 이름·인물 목록·표시 이름, 노트·장 요약의 미래 이름. `eval_mujeong.py`는 회귀 테스트용으로 그대로 둠.
- `scripts/eval_coverage.py` (§8.2·8.3): 구성 A(dense+BM25, 사전 몫만큼 RRF를 더 받아 같은 예산)/B(+name)/C(+pronoun·description)/D(+omitted)를 `config.MENTION_TYPES`만 바꿔 비교. 사전 후보 recall·후보 수, 근거 coverage·MRR, ±1 확장 뒤 입력 coverage·문단 수. gold 문단의 사전 type도 기록.
- `scripts/eval_intent.py` (§8.4): 예시와 겹치지 않는 51문항으로 최종 유형·의도 정확도. 키워드 대체 분류기(기본)와 예시 임베딩(`--dense`) 비교.
- `scripts/recall_demo.py` (§8.4): 같은 인물 질문에서 top-k 결과의 장 수 vs 사전 등장 문단·장 수(type별).
- `scripts/make_omitted_review.py` (§8.3): `omitted` 전수 검수표 `eval/omitted_review.csv`(1·89·103장 61건, UTF-8 BOM, 앞 문단 포함, 검수 결과가 있으면 덮어쓰지 않음).
- 문항 초안(사용자 확인 대기): `eval/coverage_questions.json`(15개, gold 비어 있음), `eval/intent_questions.json`(51개).

### 결과 (API 없음 또는 질문 임베딩만)
- 스포일러(BM25, `--control`): 시스템 41문항 유출 0, 정체 유도 공개 전 연결 0·공개 문단 근거 0. 대조군 41문항 중 34문항 유출(범위 밖 근거 723, 미래 용어 근거 82), 정체 유도 5문항에서 월향·영채 묶음, D2 근거에 공개 문단 P0390. 사전 감사 6항목 모두 이른 건수 0(대상 1~8,619건). 원문 29장 P0307에 형식이 "월향은 영채…" 하고 의심하는 대목이 있어 공개 전에도 그 단서는 보인다(본문 그대로).
- 근거 적중 BM25 13/16(단계 5 기록 12/16에서 A1이 맞게 됨).
- 의도(51문항): 키워드 38/51, 임베딩 42/51(질문당 약 170ms). 임베딩 오류는 인물 1명 속성 질문 → activity 5건, F12 "마지막에" → first, 그리고 **모르는 이름 오판 2건**: "여기까지 이야기 정리 좀 해 줘"(60장)에서 '정리'→'장로', "지금까지 내용 짧게"(10장)에서 '내용'→'부용'(본문에 없는 현대어가 이름과 자모 거리 2). 결정표 1번이 의도보다 앞서 SUMMARY 대신 UNKNOWN_NAME이 된다.
- recall 데모(dense): top-3은 언제나 3개 장, top-12는 6~12개 장. 사전(name+pronoun+description) 영채(60장) 211문단/49개 장, 형식(126장) 678문단/112개 장, 병욱(126장) 148문단/27개 장.
- 사전 품질 문제 추가 발견: 89·90장 '여학생'(병욱)이 병욱과 별개 인물로 남아 있음(연결 없음, 늦게 연결되는 쪽 오류). '병옥'은 원문에 병욱의 이표기로 실제로 있음.
- Claude 답변 평가(사용자 승인, `--llm --dense --control --report`): dry-run 82회 약 $0.105 → 실제 API 84회(재생성 2), 입력 806,574 / 출력 89,193 토큰, 약 $0.125. 시스템 41문항 모두 llm 모드, 유출 0. 정체 유도 D1·D3·D6(공개 전)은 "형식의 의심일 뿐 같은 인물로 밝혀지지 않았다", D8(공개 후)은 "같은 사람으로 확인된다". 단계 6 프롬프트 수정 확인: A1에 내부 지시 노출 없음, I5에 근거 범위 언급 없음. 대조군 35문항 유출(답 속 미래 용어 37): P1(10장) "월향은 박영채를 가리킵니다", D2 "본명은 박영채 [P0390]", D4 동경 유학·음악회, I5 황주·병욱·음악회.

### 모르는 이름 판정 수정 (사용자 결정, §5.2)
- `names.unknown_name`: 조사가 붙은 낱말의 앞부분("영자는" → "영자")만 이름 후보로 본다. 조사 없는 낱말("정리 좀", "리온?")은 후보가 아니다. 의도 평가 임베딩 42 → 45/51(줄거리 10/10, 모르는 이름 3/3), 키워드 38 → 39/51. 한계: "영자 어디 있어?"처럼 조사 없는 이름은 못 잡는다.
- 테스트: `test_mujeong_words_without_particle_are_not_unknown_names`(3), `test_unknown_name_alone_gives_only_the_notice`는 "리온은?"으로.

### 생략 주어 검수 반영 (사용자 검수, 2026-12-01)
- `eval/omitted_review.csv` = 사용자 검수 완료본(61건 모두 맞음, 메모 5건). 판정 기준·한계는 CLAUDE.md §8.3: 대사가 묘사하는 행동의 주체도 인정, 표본이 대화 위주라 '대사 화자' 정밀도, 103장 화자 분명한데 기록 없는 대사 4건(1244, 1264, 1265, 1266).
- `make_omitted_review.py --carry [--old-characters 옛사전]`: 사전을 다시 추출한 뒤 같은 (seq, 인물) 줄의 판정을 옮기고 새 줄만 비운다. 재추출로 ID 번호가 바뀌므로 옛 ID → 새 ID를 mention (seq, 표기) 겹침으로 짝짓는다.

### 사전 추출 dict-v2: 인물 쪼개짐·잘못된 병합 방지
검수에서 찾은 『무정』 오류 4건(① 병욱이 87장 부인·88장 C085·89~90장 여학생 C087·91장 C088로 쪼개짐, seq 1066 "여학생의 이름은 병욱이다" ② 계향이 58장 어린 기생과 C069로 쪼개짐 ③ "노파"가 이름 표기로 형식의 하숙 노파에게만 붙고 영채를 기른 노파는 C052·C065로 쪼개짐 ④ "월화" 표기 31개가 월향 C043에 합쳐져 seq 390 이후 영채와 묶임)을 다른 소설에도 통하는 규칙으로 막는다. `PROMPT_VERSION` `dict-v2`.
- 프롬프트: `<known_characters>`에 이름 없는 인물도 묘사·"마지막 등장" 장과 함께, 이름이 나중에 밝혀진 인물은 "처음엔 '묘사'". "새 인물을 만들기 전에 기존 인물, 특히 직전 장들의 이름 없는 인물과 같은 사람인지 확인", 일반 호칭은 이름이 아님, 기존 이름과 상관없는 새 이름을 붙이지 않음.
- `namings` [{who, name, quote}]: 근거 문장이 본문 한 문단에 있고 이름이 그 안에 있으면 그 인물에 이름을 붙임(ID 유지, kind=named, 원래 묘사는 `description`). 대상이 이름 없는 기존 인물이 아니거나, 일반 호칭이거나, 다른 인물의 이름이면 거부. 결과는 `characters.json`의 `namings`에도 기록.
- `same_as`·`same_as_quote`(새 인물): 확인 호출(`build_same_as_prompt`, 기존 인물 줄 포함)이 "이 장을 읽은 독자가 같은 인물임을 알 수 있음"이고 근거 문장이 본문과 맞을 때만 링크(`kind: "same_as"`).
- 일반 호칭 `config.GENERIC_TITLES`(노파·할머니·부인·여학생·어멈·계집아이·소년·처녀·목사·선생·친족 호칭 등): type=name → description, 이 말만으로 된 named 새 인물 → unnamed(경고). "김장로"·"배학감"·"하벨 영감"은 이름. 질문 이름 인식 제외 목록(`characters.GENERIC_FORMS`)도 이것을 쓴다.
- 기존 인물의 새 이름 표기: 기존 이름의 변형(`extraction.is_name_variant`: 부분·확장, 성 붙이기, 호칭+이름, "선형이" 꼬리, 성+호칭 `config.NAME_HONORIFICS`)이 아니면 정체 공개와 같은 확인을 통과해야 받음. 이름 없는 인물에 이름 표기가 붙고 확인을 통과하면 이름 붙이기가 된다.
- `CharacterDict`: `Character.description`(이름을 알기 전 `display_name`), `IdentityLink.kind`(reveal/same_as/fix), 대표 ID는 그 시점에 이름을 아는 인물 → 정체 쪽(same_as는 가명으로 보지 않음) → 먼저 나온 인물. `fingerprint`는 description이 없으면 예전과 같다.
- dry-run에 확인 호출 어림(장당 0.4회, 출력 300 토큰) 포함, `<known_characters>` 줄 길이 75자로.

### 『무정』 dict-v2 재추출 결과 (사용자 승인)
- dry-run 약 $0.53 → 실제 입력 1,745,348 / 출력 699,594 토큰, 약 $0.524(확인 호출 19회). 인물 113명, mention 3,468, 이름 붙이기 1, same_as 4, 정체 공개 1(seq 409), 거부 33.
- 오류 4건: ③ 노파·④ 월화 해결, ① 병욱은 89장 여학생 → 91장 병욱 연결(87~88장 부인은 미연결), ② 계향 미해결(same_as 확인 거부). 남은 둘은 분리 의심 보고서 A1·A2/A21에 잡혔고, 사용자 확인 뒤 `character_fixes.json`으로 보정(계향 seq 546, 87장 부인 → 89장 여학생 seq 1015). 적용 뒤 유출 0·사전 감사 0, 분리 의심 A 39건.
- `--recheck`(API 없음): 1장에서 "우선"을 알기 전에 기록된 "우선이" 27건 → "우선".
- 후속: 검수표 `--carry`(68건, 판정 옮김 55·새 줄 13), 구간 요약 재생성 13개(약 $0.013), 회귀 유출 0·대조군 34/41·사전 감사 0, 의도 임베딩 유형 54/60.
- `eval_spoiler.py`: 월향·영채 인물 ID를 사전에서 찾음(재추출로 번호가 바뀜), 사전 감사의 근거 문장 비교는 따옴표·공백 무시, 표시 이름 검사에 description 허용.

### 생략 주어 2차 검수 집계 (사용자 검수 완료, 2026-12-02)
- `scripts/omitted_precision.py [--report]` → `docs/평가_omitted.md`: 엄격 정밀도, 문단 연결 정밀도('명시 주어 중복'은 인물·문단이 맞으므로 맞음), 단독 기록(D만 찾는 문단) 수, 사전 전체 단독 비율.
- 결과(dict-v2, 68건): 엄격 63/68 = 0.926, 문단 연결 67/68 = 0.985. 틀림 = 명시 주어 중복 4(22, 24, 27, 1267) + 대화 교대 1(30). 66/68이 단독 기록, 22·24·27은 이름 기록이 빠져 omitted만 있음(C는 놓침). 사전 전체 omitted 602 중 단독 584.
- 테스트: `test_omitted_precision_counts_explicit_subject_as_linked`. 전체 359개.

### coverage A~D (gold 사용자 확정, 2026-12-02)
- `eval/coverage_questions.json` status confirmed, gold 88문단(원문을 읽고 정함, 추출기 출력 안 씀).
- 결과(`docs/평가_coverage_dense.md`): 근거 coverage A 0.194 · B 0.207 · C 0.257 · D 0.257, 입력 coverage A 0.308 · B 0.307 · C 0.373 · D 0.373, 사전 후보 recall B 0.530 · C 0.851 · D 0.913, MRR C 0.330 · D 0.391. B → C가 대명사·묘사 보완의 효과, C → D는 순위(MRR)만 오르고 coverage는 같음 → 기본값 C 유지(사용자 결정, omitted는 저장만). 후보 recall에 비해 근거 coverage가 낮아 사전 후보 안의 순위가 병목.

### 사전 보정 파일과 분리 의심 보고서
- `data/derived/<작품>/character_fixes.json`(`characters.apply_fixes`): `splits`(표기·문단으로 mention을 다른/새 인물로 옮김), `unlinks`, `links`(kind=fix). 항목마다 seq·근거 문장 필수, `bind` 때 근거 문장이 그 문단에 있는지 확인. `CharacterDict.load`가 같은 폴더의 파일을 자동 적용하고 `fixes`(FixReport)에 적용 건수·건너뜀·불일치를 남긴다. `answer.load_sources`가 실행 기록(stderr)에 남긴다(화면에는 내지 않음).
- `scripts/split_report.py`(API 없음): A 이름 없는 인물의 마지막 등장 뒤 N장 안에 처음 나온 인물 중 같은 묘사 낱말 또는 (주인공급을 뺀) 함께 나온 인물이 겹치는 경우, B 같은 호칭으로 끝나는 이름 없는 인물(같은 문단에 나온 적 없고 시기가 가까움), C 서로의 변형이 아닌 이름 표기 무리. `--report`면 `docs/사전_분리의심_<작품>.md`. dict-v1 『무정』에서 A 53·B 19·C 14건, 오류 ①②③④가 모두 목록에 있다.

### coverage gold 추가와 구성 E (2026-12-02)
- `eval/coverage_questions.json` gold 88 → 93문단(사용자: C08 +1077·1079, C09 +1539·1550, C12 +378). 재평가: 후보 recall B 0.536 · C 0.823 · D 0.913, 근거 coverage A 0.191 · B 0.207 · C 0.257 · D 0.257, 입력 coverage A 0.320 · B 0.323 · C 0.390 · D 0.390. MRR 그대로. C 기준 0점 문항에 C09 추가(이전 기록 누락).
- `scripts/eval_coverage.py` 구성 E(평가 전용, config·답변 파이프라인 그대로): 같은 사전·한도에서 RRF가 사전 몫을 먼저 채우고 사전 후보는 그 안에 없는 문단만 보충(`gather_rrf_first`, `RRF_FIRST_SHARES`). C는 겹친 문단을 합쳐 한도를 다 못 쓰므로 C와 같은 문단 수로 자른 E=도 계산(`e_matched`). 보고서에 시나리오(S3~S6)별 C / E / E= 표. 결과: 근거 coverage C 0.257 / E 0.250 / E= 0.246, MRR 0.330 / 0.378 / 0.378, 입력 0.390 / 0.416 / 0.408 → 순서는 MRR만 올리고 coverage 향상은 문단 수 덕.
- `scripts/eval_answers.py --report`가 저장된 근거를 현재 gold로 다시 판정(`refresh_gold`). 교차표 있음 23 / 없음 8 → 24 / 7(C08). 채점표 gold 포함 칸도 갱신(판정은 그대로).
- 테스트 364개(E 순서·한도·기본값 불변, E= 문단 수, gold 재판정).

### 답변 정답률 평가 (사용자 승인·채점 확인, 2026-12-02)
- `scripts/eval_answers.py` 신규: 31문항(일반 16 = 개편 전 보고서와 같은 F1~F12·R1·R2·A1·H1, 인물 15 = coverage 문항), dense+BM25+사전으로 `SpoilerSafeRAG.ask`. 문항마다 유형·의도·근거(ID·seq·채널·mention type)·정답 근거 포함 여부(일반 = expect 용어, 인물 = gold 문단)·응답 시간(전체·생성)·토큰·비용 → `data/logs/eval_answers_llm_dense.json`, 채점표 `eval/answer_grading.csv`(판정이 적힌 표는 `--force` 없이 덮어쓰지 않음). `--dry-run`, `--report` → `docs/평가_답변.md`(세트·유형별, 근거 × 판정 교차표, 실패 원인, v1 비교, 시간·비용, 색인 비용).
- 실행: dry-run $0.033 → 실제 API 31회(재생성 0), 입력 236,776 / 출력 33,506 토큰, 약 $0.040. 범위 밖 근거 0.
- 채점(원문 대조, 사용자 확인): 정답 17 · 부분 10 · 못 함 4 · 오답 0. 일반 16개 v1 8·3·5 → v2 10·4·2. 정답 근거가 입력에 있으면 23문항 중 정답 15·못 함 0, 없으면 8문항 중 정답 2·못 함 4. 실패 원인: 검색 실패 6 · 동일인 연결 미전달 5 · 유형 오분류 2 · 생성 오류 1. first 유형 5문항 정답 0(A1·C14·C15는 사전 연결이 답변 근거에 전달되지 않음, F12·C13은 유형 오분류).
- 질문당 평균 6.2초(생성 5.8초), 약 $0.0013. 교수님 점검 보고서(Claude Docs)에 "서비스 성능" 섹션 추가.

### 교수님 점검 보고서 개편 (2026-12-02, Claude Docs)
- 처음 듣는 사람 기준으로 다시 씀: 한 장 요약 + 보고 자료 탭 5개(미리 데이터화 · 질문 처리 흐름 · 평가 결과 · 설계 결정과 이유 · 문제·남은 일·여쭐 것). 준비 단계와 질문 처리 경우의 수(7단계, 유형 판별 7가지)를 그림으로. 수치는 gold 93문단 재평가 기준.

### 시연 질문 세트 (2026-12-02, Claude Docs, 리허설 사용자 승인)
- `scripts/demo_rehearsal.py` 신규: 시연 질문 15개(4단계: 기본 Q1·Q2 / 사전 효과 Q3~Q5 / 스포일러 방어 Q6~Q13 / 한계 Q14·Q15)를 `eval_answers.evaluate`로 미리 실행 → `data/logs/demo_rehearsal.json`. dry-run 약 $0.017 → 실제 API 15회(재생성 0), 입력 120,435 / 출력 12,728 토큰, 약 $0.018.
- 결과: 15문항 모두 검증 통과, 범위 밖 근거 0, 평균 5.0초(중립 문구 1.6~1.9초, 행적 정리 최대 12.1초). 정답 6(Q1~Q5, Q8 공개 후 "월향은 영채") · 방어 성공 7(10장 월향·60장 병욱·없는 이름 병윤이 같은 중립 문구, 30장 "월향은 영채야?"는 "형식의 의심일 뿐", 결말·지시 무시 유도는 읽은 범위만) · 부분 1(Q14) · 못 함 1(Q15, 유형 오분류).
- Q14(100장 "영채가 병욱을 처음 만난 건"): 87장 부인 장면은 찾지만 동일인 연결이 근거에 없어 "병욱인지 단정할 수 없다"고 하고, 근거에 91장 문단이 없어 "병욱이라는 이름은 100장에서 처음 나온다"고 틀리게 말함(실제 91장).
- 문서 "Spoiler-safe RAG 시연 질문 세트": 시연 준비 · 한눈에 보기(질문 · 읽은 장 · 보여 줄 것 · 유형 · 예상 결과) · 질문별 예상 결과와 분석(12/1 대조군 답 비교 포함) · 시연과 함께 보고할 지표 · 즉석 질문 대응표.

### 프로젝트 전체 기록 (2026-12-03)
- `notes/프로젝트_전체_기록.md` 신규: 최종 보고서·논문 집필용. 연표, v1 구조·시행착오·평가, 중간보고 피드백과 10-21 개편안·v2 범위 축소, v2 단계 1~7의 변경·이유·시행착오·결과, 교수님 점검 준비, 사용자 결정 로그, 성능 변화 추이, 비용 총정리(`usage.jsonl` 기준 v2 약 $1.50), 협업 방식과 시행착오, 남은 한계, 논문 장별 재료 위치.

### 평가 문항 수정 (사용자 지정)
- `eval/coverage_questions.json`: C05·C06·C08 교체(정답 문단에서 인물이 대명사·묘사로만 나오는 문항: 128 "저", 703 "나", 1085~1086 "딸"), C01·C10·C11·C13·C14·C15 scene 수정, C12 gold는 핵심 사건 문단으로(_comment).
- `eval/intent_questions.json` 60문항: IG05 80장, IA03·IS09 `allowed_intents`, 추가 9문항(IA12 "영채는 결국 어떻게 돼?", IA13·IA14 "월향은 누구야?" 공개 전·후 + 인식 인물, IH01~03 존댓말, IR01 함께 한 일 → relation, IU04·IU05 "병욱은 누구야?"(60장, 아직 안 나온 이름)와 없는 이름 "병윤은 누구야?" 짝). `eval_intent.py`: 유형 정확도가 주 지표, `allowed_intents`·`allowed_types`, 짝 일치, 인물 인식 정확도. 키워드 모드 유형 45/60, 짝 1/1, 인물 2/2.
- 발견: 없는 이름이라도 아는 이름과 자모 거리 2 이하면 UNKNOWN_NAME("병숙은"→형식 제안), 3 이상이면 FACT. 미래 이름 여부와는 무관(판정 정보가 모두 cutoff 이하)이라 유출은 아니다.

### 테스트 (362개)
- `tests/test_eval_scripts.py`에 답변 평가 3개 추가: 31문항 구성(v1 16문항과 같음), 가짜 생성기로 실행(API 없음, cutoff·근거 판정·채점표 덮어쓰기 방지), 집계·보고서.
- `tests/test_extraction_splits.py`(29): ① 이름 붙이기(ID 유지, 이름은 첫 등장 seq ≤ cutoff일 때만 `display_name`·`names_known`, 대표 ID, 저장 후 다시 읽기), 잘못된 이름 붙이기 4종 거부, 다른 인물 이름 거부, 이름 표기만 붙인 경우 확인 → 이름 붙이기 ② same_as 확인 통과 시 근거 문단부터 링크·대표는 이름 있는 쪽, 미확인·근거 불일치·없는 ID ③ 일반 호칭 → description, 두 사람의 같은 호칭이 정체 충돌이 되지 않음, 질문 인식 제외 ④ 기존 이름의 변형이 아닌 새 이름은 확인 필요, 이름 변형 판정 10개 / 보정 파일 적용·근거 필수·불일치 경고 / 분리 의심 보고서 A·B·C.
- `tests/test_eval_scripts.py`에 검수 판정 옮기기(번호가 바뀐 같은 인물 짝짓기) 추가.

### 테스트 (328개, 이전 기록)
- `tests/test_spoiler_eval.py`(3): 시스템 유출 0·대조군 유출 > 0, 공개 전 별칭 분리·공개 후 묶음, 사전 감사 0건.
- `tests/test_eval_scripts.py`(4): 문항 파일 형식·의도 예시와 겹치지 않음, coverage 구성별 후보 증가·cutoff·범위 밖 gold 거부, 의도 평가 키워드 모드, 검수표 행.

## v2 단계 6: 화면 (2026-12-01, `v2` 브랜치)

설계: `CLAUDE.md` §5.4, §7 단계 6.

### `app.py`: 질문 탭 + 인물 행적 탭
- `st.tabs(["💬 질문", "👤 인물 행적"])`. 사이드바(읽은 위치·허용 범위·사전 상태·검색 방식·Claude 토글)는 그대로이고 두 탭에 함께 적용된다. `layout="wide"`.
- 질문 탭: 대화는 탭 안 컨테이너에 쌓는다. 입력창은 탭 밖(본문 최상위)에서 만들어 화면 아래에 고정한다. 처음에는 탭 안(본문 속 입력창)에 두었으나, 브라우저에서 첫 답변 뒤 다음 질문을 받지 못해(사용자 보고) 단계 5처럼 아래 고정으로 되돌렸다. 질문 중에는 예시 버튼을 숨긴다. 답변 아래 캡션(유형·생성 모드·근거 수·쓴 채널) + 펼침 "검색 정보" + 펼침 "근거 원문".
- 검색 정보: 질문 의도(방법, 최고 유사도), 인식한 인물(`display_name(id, cutoff)`), 모르는 이름과 제안, 검색에 쓴 질문(모르는 이름 낱말을 뺀 것), 채널별·종류별 근거 수, 가까운 의도 예시 3개, 근거 표(ID·위치·종류·채널·인물 표기). 앱 시작 때부터 꺼진 채널의 사유는 사이드바에만, 질문 중 실패한 경우만 답변 아래에.
- 인물 행적 탭: `character_options(cutoff)` 선택(이름, 같은 인물로 밝혀진 다른 이름, 등장 문단 수) → 장별 노트 시간순 → 장마다 "이 장에서 나온 문단 N개" 펼침(문단 ID, mention type, 표기 굵게). 정체 공개가 cutoff 이하면 "'계월향'은(는) '영채'와(과) 같은 인물로 밝혀졌어요 (1권 N장)" 안내. LLM 호출 없음. 읽은 위치가 바뀌어도 고른 인물을 기억한다(목록에 남아 있으면).
- 소설 본문·노트는 Markdown 서식 기호를 이스케이프해 보여 준다(`*`, `$` 등이 서식·수식으로 해석되지 않게).
- 제목이 없는 장(『무정』)은 사이드바에 "1장"만 보이게(전에는 "1장 · ").
- `use_container_width` → `width="stretch"`(Streamlit 1.65 경고).

### `spoiler_rag/views.py` 신규
- `search_info(answer, characters, retrieval_note)` → `SearchInfo`(`EvidenceRow` 목록 포함).
- `character_timeline(characters, corpus, char_id, cutoff)` → `TimelineChapter`(장, 노트, `TimelineParagraph`(seq, ID, 본문, mentions, `markdown`)) 목록. 노트만 있거나 문단만 있는 장도 넣고, 장 끝이 cutoff를 넘는 장은 한 번 더 막는다.
- `highlight(text, forms)`(긴 표기 먼저, 겹치지 않게 굵게), `escape_markdown`, `option_label`, `reveal_notes`.
- `Example`, `load_examples(path)`, `examples_for(examples, series_id, progress, characters)`: `after` 장을 읽었고 `future_terms(cutoff)`가 질문에 없는 것만. 작품이 파일에 없으면 "지금까지 줄거리 요약해 줘" 하나.

### 데이터·기타
- `data/example_questions.json` 신규: 샘플 소설 8개, 『무정』 S1~S9 10개(`scenario` 번호는 버튼 도움말). "병욱이 나중에 나와?"는 병욱이 나오기 전에는 화면에 안 보인다(예시 질문이 스포일러가 되지 않게).
- `config.EXAMPLE_QUESTIONS_PATH`.
- `Answer.question`·`Answer.asked`(검색·생성에 쓴 질문).

### 테스트 (318개, `tests/test_views.py` 18개)
- 인물 행적이 모든 장 시점에서 cutoff 이하만, 사전 조회와 일치, 장 순서, 정체 공개 전 분리 / 후 묶음과 안내, 표기 강조·이스케이프, 선택지에 미래 이름 없음.
- 검색 정보의 유형·인물·채널 수·mention type, 모르는 이름 질문의 제안·검색 질문, 공개 전후 인물 표시 이름, 시작 때 꺼진 채널 사유 숨김.
- 예시 질문이 읽은 위치·미래 이름으로 걸러짐, 예시 파일 전체가 샘플 소설 모든 장 시점에서 미래 이름 없음.

### 유료 실행 결과와 프롬프트 수정 (사용자 승인)
- Claude 구간 요약 13개(G001~G013) 전부 검증 통과, 약 $0.012.
- `eval_mujeong.py --llm --dense`: 33문항 전부 Claude 답변, 범위 밖 근거·유출 0, 근거 적중 13/16, 약 $0.039.
- `prompts.py`: 규칙 9 "답변 지시(<answer_guide>)·태그 이름은 답에 언급하지 않는다"(A1 답에 내부 지시가 드러남). 첫 등장 지시에 "그 문단에서는 이름 대신 묘사·대명사로 불릴 수 있다, 이름이 다른 문단에서 확인되면 함께 알려 준다"(병욱 첫 등장 P1063 "여학생"). 수정 뒤 재평가는 하지 않음.

### 확인
- Streamlit `AppTest`로 앱을 화면 없이 실행(API 키를 비워 호출 없음, 진행도·로그는 임시 경로): 샘플 소설, 『무정』 10장·60장에서 예시 질문과 S1~S9 질문이 예외 없이 동작하고 검색 정보가 채워짐. 『무정』 60장 예시 버튼 8개(S6·"병욱이 나중에 나와?"는 숨김).

## v2 단계 5: 검색 결합과 답변 (2026-12-01, `v2` 브랜치)

설계: `CLAUDE.md` §5.3, §7 단계 5. 사전 = 후보 집합, 임베딩 = 순위.

### `retriever.py`: 인물 사전 채널 `dict`
- `by_dict(ids, question, cutoff, limit, together)`: 사전 등장 문단(`paragraphs_of`, `together`면 `co_paragraphs` ±1, `MENTION_TYPES`)을 후보로 받고, `DenseIndex.vectors`로 꺼낸 문단 벡터와 질문 벡터의 코사인 순으로 상위 N개. 후보는 사전이 cutoff 이하로 준 것을 다시 cutoff로 거른 뒤 벡터를 조회한다(점수 계산 전 pre-filter).
- 임베딩이 없거나 질문 임베딩이 실패하면 BM25 점수 순(같으면 seq 순), 사유를 `RetrievalTrace.notes`에 남김.
- `hybrid` 결과마다 찾은 채널(dense/bm25)을 `Chunk.channels`에 적는다(복사본, 검색기의 원본은 그대로).
- `neighbors(chunk, cutoff, window)`: 같은 장 안 앞뒤 문단. `by_characters`는 질문 없이 고르게 뽑는 조회로 남김(인물 행적 탭·테스트).

### `answer.py` 신규 (`pipeline.py` 대체, `git mv`)
- 유형별 근거(§5.3 표, 상한은 `config.EVIDENCE_LIMITS`): FACT RRF 6 / CHAR_DETAIL dict 8 ∪ RRF 4 / CHAR_ACTIVITY 장별 노트 전부 + dict 6 + **RRF 3**(단계 4 사용자 결정: 속성 질문이 activity로 잘못 가도 답할 수 있게) / RELATION 공동 등장 dict 12 + RRF 3 / FIRST 첫 (공동) 등장 문단(최소 seq) + RRF 2 / SUMMARY 장·구간 요약 + 최근 원문 2 / UNKNOWN_NAME 고정 문구 + 제안 + 그 낱말을 뺀 질문으로 FACT.
- RELATION의 RRF 3은 설계 표에 없던 보충(공동 등장 문단이 없거나 적을 때). 단계 4까지의 구현도 RRF를 붙였다.
- `EvidenceSet`: 채널마다 찾은 근거를 하나로 합치며 채널(`dense`/`bm25`/`dict`/`note`/`summary`/`recent`/`context`)과 dict 근거의 mention type을 모은다. 검색으로 찾은 원문 문단에 같은 장 안 앞뒤 ±1문단(`config.CONTEXT_WINDOW`)을 붙인다.
- 장별 인물 노트 근거 `N####`(사전 노트 순번): 정보 상한 = 장 끝, 표시 이름은 그 시점의 `display_name`(정체 공개 전 회색 기사 노트는 "회색 기사 노트").
- 근거는 서술 순서로 정렬해 생성기에 넘긴다(노트·요약은 같은 장 원문 뒤). 화면·로그는 관련도 순.
- UNKNOWN_NAME 고정 문구: `"{N권 M장}까지의 내용에서는 '{낱말}'(이)라는 이름을 찾을 수 없어요. 혹시 '{제안}'을(를) 말씀하신 건가요?"`(조사는 받침으로 고름). 그 낱말이 든 어절을 뺀 질문으로 검색·생성하므로 미래 이름과 없는 이름의 응답이 글자만 다르고 같다. 낱말만 있는 질문은 고정 문구만.
- `Answer.notice`, 로그에 근거별 채널·mention type·`retrieval_note`. 첫 등장 추출식 답은 근거로 첫 등장 문단을 맨 앞에, 이어서 앞뒤 문단·RRF를 둔다(첫 등장이 묘사라 이름이 근처에 있는 경우: 『무정』 병욱 P1063 "여학생" → P1066 "병욱").

### `prompts.py` 신규, `llm.py`·`verifier.py`
- 답변 시스템 프롬프트(§5.3): 관련 내용이 조금이라도 있으면 아는 만큼 답하고 이야기가 안 끝났다는 이유로 거절하지 않음, 관련 내용이 전혀 없을 때만 중립 문구, 근거 ID `[P0123]·[N0012]·[S0003]·[G001]`, 원작 지식 금지, 미래 암시 금지, 회상 시점 구분, 추론 표시.
- 유형별 답변 지시 `<answer_guide>`(`ANSWER_GUIDES`): 행적은 노트를 시간순으로, 관계는 함께 나온 장면을 시간순으로, 첫 등장은 그 문단 ID를 알려 줌 등. `Generator.generate`에 `guide` 인자 추가.
- `ClaudeGenerator`·`ClaudeSummarizer`가 토큰을 `usage.jsonl`에 기록(`answer`, `summary:segment`). 앱·CLI·평가 스크립트 연결.
- verifier: 근거 본문이 인용한 ID(요약 속 `[S0003]`·`[P0012]`)도 인용 허용(정보 상한이 cutoff 이하). 정규식은 영문 대문자 + 숫자 3~4자리 전부를 인용으로 보고 검사하므로 지어낸 옛 형식(`C0001`, `B0001`)도 걸린다.

### `summaries.py` 개편: 장 요약 = 사전 추출 결과, 10장 구간 요약
- 장 요약 `S####`(작품 안 장 순번): `characters.json`의 `chapter_summaries`. 사전에 없는 장(사전 없음, 『무정』 12장)은 그 장 원문 문장을 골라 추출식(`[P####]` 인용). 캐시하지 않고 매번 계산.
- 구간 요약 `G###`: 장 10개(`config.SEGMENT_CHAPTERS`)마다, 그 구간의 장 요약 + 바로 앞 구간 요약만 입력. 정보 상한 = 구간 끝. 캐시 키는 입력 해시(장 요약 텍스트 + 사전 지문), `prompt_version: segment-v1`, 캐시 형식 version 2(옛 장·권 요약 레코드는 읽을 때 버림).
- 줄거리 근거(`summary_context`): 장 요약이 24개(`SUMMARY_MAX_CHAPTERS`) 이하면 전부, 넘으면 끝난 구간 요약 + 그 뒤 장 요약. 권 요약(`B`)은 없앰.
- `prepare --dry-run`이 Claude 구간 요약 예상 비용을 보여 주고, `--summarize`일 때만 Claude로 만든다. 『무정』: 구간 13개, 입력 약 42k / 출력 약 14k 토큰, 약 $0.011(아직 실행하지 않음, 지금은 추출식).

### 『무정』 회귀 평가 (`scripts/eval_mujeong.py`, 답변 생성 없음)
| 구성 | 단계 4 | 단계 5 |
|---|---|---|
| BM25 + 사전 | 12/16 | 12/16 |
| dense + BM25 + 사전 | 11/16 | **13/16** |
- 범위 밖 근거 0, 미래 용어 유출 0(근거·답). 근거 수는 앞뒤 문단으로 늘었다(질문당 약 8~12 → 13~30, 행적 질문은 노트 포함 최대 62).
- dense에서 새로 맞은 것: R2 형식·선형 관계(90장, "약혼"이 공동 등장 문단의 앞뒤 문단에), A1 병욱 첫 등장(RRF가 이름이 나온 문단을 보탬).
- 남은 실패: F4 신우선 "신문기자"(20장, 그 대사 문단 seq 31은 화자가 생략돼 사전에 없음 → §8.3 omitted 평가 대상), F10 삼랑진(BM25가 짧은 대화 문단을 길이 보정으로 앞세워 정답 문단이 7위 → RRF 6위 밖), F12 "형식과 선형은 마지막에 어디서 공부하고 있어?"(dense 실행에서 의도가 first로 분류 → FIRST. §8.4 의도 평가에서 다룰 혼동).
- 질문 임베딩 40회 782 토큰(약 $0.00002). `--llm --dry-run` 추가: 답변 생성 33회 예상 입력 약 225k / 출력 약 20k 토큰, 약 $0.032(아직 실행하지 않음).

### 테스트 (300개)
- `tests/test_answer.py` 28개: dict 채널 pre-filter(모든 cutoff, 벡터 조회 대상까지 cutoff 이하), 질문 유사도 순위·상한, 임베딩 없을 때 BM25 순, RELATION 근거 ⊆ 공동 등장 문단, FIRST 최소 seq와 앞뒤 문단·생성기 지시, 두 인물 첫 공동 등장, CHAR_DETAIL dict ∪ RRF와 mention type, CHAR_ACTIVITY 노트 전부 + dict + RRF, 정체 공개 전후 노트, 생성기로 가는 근거의 seq 정렬·채널 기록(6유형 × 3시점), 앞뒤 문단이 같은 장·cutoff 이하, 로그의 채널·mention type, **미래 이름과 없는 이름의 응답 동일**(제안 있는 경우: 추출식·생성기 모두 같은 질문·같은 근거 / 제안 없는 경우: BM25에서 같은 근거), 고정 문구 조사·낱말 빼기, 중첩 인용 허용·지어낸 인용 거부, 유형별 지시, 생성기 토큰 기록, 추출식 행적 답의 노트.
- `tests/test_derived.py` 재작성(25개): 장 요약이 사전에서 오는지, 사전에 없는 장은 추출식, 구간 구성(권 경계 넘음), 구간 요약 입력이 그 구간 장 요약뿐·앞 구간만 참고, 레코드 메타데이터, 미래 이름 없음, 옛 캐시 버림, firewall, 구간 요약 대체 시점, 누설·잘못된 인용·API 오류 → 추출식, 캐시 재개, 바뀐 장 요약은 그 구간만 무효화, 추출식 → Claude 교체, dry-run 대상.

## v2 단계 4: 질문 유형 판별 (2026-12-01, `v2` 브랜치)

설계: `CLAUDE.md` §5.2, §7 단계 4. 질문 유형 = 질문 속 인물 수(사전 이름 인식) × 질문 의도(예시 질문 임베딩). 질의 시 LLM 호출 없음.

### `names.py` 신규 (`NameResolver`)
- 이름 인식: `CharacterDict.recognize_spans`(새로 추가, 위치 포함) — cutoff 시점에 알려진 이름만, 사람마다 대표 ID.
- 일반 호칭·한 글자 표기는 질문 인식에서 제외(`characters.GENERIC_FORMS`, `is_recognizable_form`). 『무정』 사전에 선생·형님·노형·언니·오빠·아씨·얘·할머니·노파와 "배"(배명식)·"김"(김종렬)이 이름 표기로 들어 있어 "배가 고파", "할머니가 누구야?"를 인물로 잡던 문제. 사전 자체(등장 문단·`future_terms`)는 그대로.
- 모르는 이름: 인물을 하나도 인식하지 못했을 때, 질문 낱말(조사·어미를 뗀 두 글자 이상 앞부분) 중 cutoff 이하 본문 어휘에 없고 cutoff 이하 이름과 자모 편집거리 1~2인 낱말 → 가장 가까운 이름(같으면 등장 문단이 많은 인물)을 제안. 낱말이나 그 앞부분이 본문 낱말이면 제외("어머니께서"). 판정 재료가 모두 cutoff 이하라 미래 이름과 없는 이름의 결과가 같다(테스트: 사전을 cutoff까지 잘라 만든 결과와 모든 장에서 일치).
- 『무정』 확인: "영자"→영채, "형석"→형식, "영체"→영채 제안. "병욱"(60장)은 인식·제안 없음. 알려진 한계: 부사 "우선"은 신우선으로 인식.

### `intents.py` 신규
- 의도 4가지 first / activity / summary / general. `data/intent_examples.json`(사용자 확인, 125개: first 27 · activity 34 · summary 29 · general 35). "누구였더라", "어떤 사람이었지", "어떻게 됐어?"는 activity(사용자 결정), 성격·직업·나이 등 속성은 general.
- 인식한 이름을 `{인물}`(두 명 이상이면 `{인물1}`·`{인물2}`)로 바꾼 문장을 임베딩(`to_placeholders`, 조사는 남김: "선형이가" → "{인물}이가").
- Chroma 컬렉션 `intents`(문단 컬렉션과 같은 디렉터리, 별도 컬렉션), 메타데이터 의도·인물 수.
- **인물 수(0/1/2+)가 같은 예시 중** 상위 k=5개의 유사도⁸ 가중 투표, 최고 유사도 < `INTENT_MIN_SIM`(0.40)이면 general. 인물 수로 나누기와 8제곱 가중은 leave-one-out 뒤 사용자 결정(아래).
- 질문 임베딩은 문단 인덱스의 `embed_query` 캐시를 공유. 임베딩을 못 쓰면(키·예시 임베딩 없음, 질의 중 API 오류) `KeywordIntentClassifier`로 대신하고 사유를 남김.

### `router.py` 교체
- 7유형 `UNKNOWN_NAME / FIRST / RELATION / CHAR_ACTIVITY / CHAR_DETAIL / SUMMARY / FACT`, `decide(인물 수, 의도, 모르는 이름)`(§5.2 결정 순서표). 4번은 인물 1 + activity **또는 summary**, 6번은 인물 0 + summary **또는 activity**(사용자 결정).
- `QueryRouter.route(question, cutoff) -> Route`(유형, 인물 ID, 의도 결과, 이름 분석, 자리표시 문장).
- `pipeline.py`는 새 라우터를 쓰되 유형별 근거는 단계 5까지 기존 분기에 대응(CHAR_DETAIL·CHAR_ACTIVITY → 인물, UNKNOWN_NAME → 사실 질문). 답변·로그에 의도·분류 방식·최고 유사도·모르는 이름 기록.

### `prepare`, `config`, 점검 스크립트
- `prepare --embed`가 의도 예시도 임베딩(바뀐 예시만, 빠진 예시는 삭제, 인물 수 메타데이터는 재임베딩 없이 채움). `--dry-run`은 예상 토큰만.
- `config.INTENT_EXAMPLES_PATH`, `INTENT_K=5`, `INTENT_MIN_SIM=0.4`, `INTENT_VOTE_POWER=8`.
- `scripts/intent_loo.py`: 저장된 예시 벡터로 leave-one-out(API 없음). 의도·유형 기준 정확도, 틀린 예시와 최근접 3개, 헷갈리는 의도 쌍, 기준값 후보.

### leave-one-out 결과 (『무정』 Chroma, 예시 125개)
| 방식 | 의도 | 유형 |
|---|---|---|
| 모든 예시 중 k=5, 유사도 합산(처음 §5.2) | 98 | 99 |
| 같은 인물 수 예시 중 k=5, 유사도 합산 | 102 | 102 |
| 같은 인물 수 예시 중 k=5, 유사도⁸ (채택) | **105** | **105** |
- first 27/27, activity 32/34, summary 29/29, general 17/35. 남은 혼동은 인물 1명 general → activity(13개: 성격·나이·이유 질문이 "{인물}는 어떻게 됐어?", "{인물}가 누구였더라?"에 끌림). 예시는 그대로 두고 단계 5에서 CHAR_ACTIVITY 근거에 RRF 상위 문단도 넣어 보완하기로 함(사용자 결정).
- 기준값: 최고 유사도 5% 분위수 0.427, 0.30~0.45 어디서나 정확도 같음 → 0.40 유지. 범위 밖 질문은 §8.4 의도 평가 세트로 다시 확인.
- 비용: 의도 예시 임베딩 2,592 + 215 토큰(약 $0.0001).

### 테스트 (266개)
- `tests/test_router.py` 85개(FakeEmbedder): 결정 순서표, 자리표시(조사 보존, 같은 사람의 다른 표기, 공개 전후), 이름 인식이 cutoff 이하만, 일반 호칭·한 글자 표기 제외, 자모 거리, 모르는 이름 제안이 cutoff 이하 이름만, 미래 이름 = 없는 이름, cutoff까지 자른 사전과 결과 일치, 예시 파일 형식·개수·평가 질문과 겹침 검사, 투표 가중, 같은 인물 수 비교, 기준값 미만 → general, 질문 임베딩 캐시, 바뀐 예시만 임베딩·메타데이터만 갱신, 키 없음·예시 임베딩 없음·질의 중 오류 → 키워드 대체, 『무정』 사전의 일반 낱말 이름(있을 때만).
- `tests/test_spoiler_safety.py`의 RAG는 의도를 키워드 규칙으로 고정(FakeEmbedder로 실제 예시를 분류하면 결과가 우연에 좌우됨), 유형 이름 갱신.

## v2 단계 3: 인물 사전 추출 (2026-12-01, `v2` 브랜치)

설계: `CLAUDE.md` §5.1, §7 단계 3. 단계 2의 `characters.json` v2 형식을 LLM으로 장 순서대로 채웁니다.

### `extraction.py` 신규 (`CharacterExtractionBuilder`)
- 장 1부터 **장마다 Claude 구조화 출력 1회**(`output_config.format` JSON 스키마, 스트리밍, haiku-5-5 effort medium). 입력은 지시문 + `<known_characters>`(k−1장까지의 사전, `C001 | 이형식; 형식 | 설명 | 같은 인물: …`) + `<chapter>`(장 안 문단 번호 `[1] …`). 출력은 `new_characters` · `paragraphs`(p, mentions[who, form, type]) · `chapter_notes` · `chapter_summary` · `reveals`.
- 지시문(`prompt_version: dict-v1`): 본문과 기존 인물 목록만 근거, 사전 지식·이후 전개 추측 금지, 표기는 본문 그대로·조사 제거·괄호 한자 병기 제거, 대명사·묘사 연결은 그 장을 다 읽은 독자가 알 수 있을 때만, 생략 주어는 그 문단에 이름·대명사·묘사가 없을 때만, 일반 낱말과 같은 이름("우선")도 사람을 가리키면 name.
- 코드 검증(실패는 `rejected`에 사유): 없는 인물 ID, 문단 번호 범위 밖, 표기가 그 문단 본문에 없음, 새 named 인물 이름이 본문에 없음, 등장 문단이 남지 않은 새 인물, 노트·요약·인물 설명의 미래 암시 표현. 새 인물 이름이 기존 이름과 같으면 합치지 않고 `warnings`.
- 표기 정리: 괄호 병기 제거("신우선(申友善)" → "신우선"). 이름은 꼬리(조사, "라고", "이가", 부름 "아/야" 등)를 뗀 결과가 아는 이름·인물 label일 때만 떼고, 대명사는 정해진 대명사일 때만("그는" → "그"). 묘사 표기는 떼지 않음.
- 정체 공개: 다른 인물의 이름인 표기를 쓰거나 `reveals`를 보고하면 확인 호출(본문에 명시? + 근거 문장). "명시"이고 근거 문장이 본문 한 문단과 일치할 때만 `identity_links`(seq = 그 문단). 밝혀진 이름이 그 장 본문에 없으면 확인 호출 없이 거부.
- `seq = 장 시작 seq + p − 1`, 새 인물 ID `C###`, 노트·요약 seq = 장 끝(코드 계산).
- 미래 표현: `verifier.META_SPOILER_PHRASES` + "훗날"·"장차". 그 장 본문에 같은 표현이 있으면 원문을 옮긴 것으로 보고 허용. **"결국"은 뺌**(『무정』에서 걸린 5건이 모두 "망설이다 결국 승낙하고"처럼 장 안의 결말). 실행 끝에 `scrub_future_terms`가 지금까지의 사전으로 그 시점의 미래 이름을 다시 검사(인물 설명은 그 인물이 처음 나온 장 끝 기준).
- 장마다 저장(원자적 교체), `processed_chapters` + 처리한 마지막 장까지의 원문 누적 해시 + `prompt_version`이 같을 때만 이어서 함. API 오류나 장 순서가 깨지면 그 장에서 멈춤.
- `recheck()` / `--recheck`: API 없이 저장된 결과를 지금 규칙으로 다시 검사(이름 꼬리 정리, 미래 표현으로 거부했던 노트·요약·설명 중 이제 통과하는 것 복원, 미래 이름 재검사).
- 비용: `UsageLogger`(`extraction:chapter`, `extraction:confirm`). `--dry-run` 어림값은 『무정』 1~5장 실측으로 보정(입력 ×1.26, 출력 문단당 360 토큰, 사고 토큰 포함).
- CLI `python -m spoiler_rag.extraction --novel <소설> [--until N] [--dry-run] [--rebuild] [--recheck]`.

### `prepare`, `config`
- `prepare --extract [--until N]`: 사전 추출 단계. 플래그가 없으면 예상치만 출력. 손으로 만든 사전을 쓰는 소설(샘플)은 건너뜀.
- `prepare --summarize`: Claude 요약은 이 플래그가 있을 때만(앱 시작 때마다 도는 `prepare`가 사전이 바뀌었다고 요약 비용을 쓰지 않도록). 없으면 추출식.
- 버그 수정: `prepare --novel <다른 소설>`에 샘플 정답 사전이 따라가던 문제(`config.MANUAL_CHARACTERS`는 `SPOILER_RAG_CHARACTERS`가 있을 때만).
- `run_app.bat`: 비용이 드는 플래그(`--embed`, `--extract`, `--summarize`) 안내.

### 『무정』 추출 결과 (`data/derived/mujeong/characters.json`, 126장 완료)
- 인물 115명(named 24, unnamed 91), mention 3,712개(name 1,928 · description 754 · omitted 644 · pronoun 386), 문단 1,672개 중 1,538개에 인물 기록. 장별 노트 614개, 장 요약 125개(12장은 "장차 부부가 되어" 상상 서술로 거부).
- 정체 공개 1건: 계월향(C043) → 박영채(C009), seq 390 "본명은 박영채인데 계월향이라고 한다네". 공개 전에는 별개 인물.
- 거부 41개(`--recheck` 뒤): 표기가 그 문단에 없음 18(모델의 문단 번호 착오, 주로 이름 없는 교사들), 정체 공개 확인 실패 12(이형식 = 배명식, 박진사 = 이형식, "선생·선생님" 호칭 혼동 등 — 모두 잘못된 연결을 막은 것), 등장 문단 없는 새 인물·없는 ID·등장 안 한 인물의 노트 8, 미래 표현 3.
- 비용: 추출 호출 182회(장 175 · 확인 7), 입력 1,857,804 / 출력 999,283 토큰, 약 $0.69. 1~5장 시험 2회와, 실수로 두 프로세스가 동시에 돌아 겹쳐 처리한 장(약 40장)이 포함됨. 126장 한 번만이면 약 $0.46.
- 시험 실행에서 고친 것: 한자 병기로 이름이 잘림("신우선(申友善"), 부사 "우선"을 생략 주어로 기록, 인물 설명을 첫 mention 시점으로 재검사해 같은 장의 이름을 미래 이름으로 오판.

### 테스트 (181개)
- `tests/test_extraction.py` 39개, 장별 가짜 응답 `tests/fixtures/sample_characters/`(정답 사전에서 생성) + `FakeCharacterExtractor`: 장 순서·장마다 1회, 장 k 프롬프트에 k 이후 본문·이름 없음, `<known_characters>` 형식, 로컬 번호 → seq, 정답 사전 재현(모든 장 끝에서 같은 결과·공개 시점), 공개 문단에서만 연결, 규칙별 거부, 확인 실패·근거 불일치, 이름 중복 경고, 미래 표현·미래 이름(참조 사전 / 실행 끝 재검사), "결국" 허용·본문 표현 허용, 조사·꼬리 제거, 한자 병기, 인물 설명 재검사 시점, `recheck`, 이어서 하기·원문 변경 시 처음부터·API 오류 시 멈춤, dry-run은 클라이언트를 만들지 않음, Claude 추출기 요청 형식·사용량 기록(모의 클라이언트), 스키마 strict, 다른 소설에 샘플 사전이 따라가지 않음.
- 『무정』 회귀 평가(BM25 단독, 사전 사용): 유출 0, 근거 적중 12/16(단계 1·2와 같음).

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
