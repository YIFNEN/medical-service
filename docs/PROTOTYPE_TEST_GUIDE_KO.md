# MEDIC 프로토타입 시험 가이드

작업 단위가 준비되면 저장소 루트에서 `./scripts/checkpoint.ps1 -Message '작업 설명' -Python $Python`으로 전체 시험·커밋·푸시를 수행한다.
푸시된 브랜치는 GitHub Actions의 **Offline tests**에서 검증한다. 실패하면 해당 작업 단위에서 수정·재검증하고 다음 기능으로 넘어가지 않는다.
로컬 커밋까지만 필요하면 `-NoPush`를 지정한다. 스크립트는 임의의 주기로 실행하지 않고 개발자가 검토 가능한 작업 단위마다 호출한다.

이 문서는 구현과 함께 누적한다. 각 단계의 미구현·미검증 상태는 [진행 기록](IMPLEMENTATION_STATUS_KO.md)을 확인한다.
아래 설치/합성/견적 명령은 유료 생성 호출이나 개인 자료 전송을 하지 않는다.

## 다음 시험에서 사용자가 준비할 항목

| 순서 | 직접 준비할 항목 | 확인할 결과 |
|---|---|---|
| M1 합성 연결 시험 | OpenAI API 키 하나와 프로젝트 결제 설정. 견적 확인 후 비용 상한 결정 | `doctor`에서 OpenAI `key_available: true`. 시험 후 OpenAI `PASSED` |
| M5 수동 계측 | 로컬 CT 한 시리즈의 대상·좌우 확인. Slicer에서 두 점 거리 또는 세 점 각도의 기준점과 측정 방법 기록 | 내보낸 `review.json`을 가져와 `review ID` 확인. 비교 조건을 갖춘 두 시점이 있으면 각각 계측 |
| M7 실자료 시험 | 동일 사례의 대표 문서 최대 3개, CT 1개, 확인할 질문과 개인 목표·제약. 문서 추출과 판단의 전송 범위 및 예산을 각각 결정 | 원문 연결, 검수, 질문, 근거, 세 역할의 검토, 보고서, 봉인 후 비교를 확인 |

처음에는 [8절의 키 설정과 합성 시험 견적](#8-비용전송-승인-후-실제-제공자-시험), 또는 [6절의 로컬 계측](#6-slicer-합성-왕복과-수동-계측) 중 준비된 쪽부터 진행한다. 두 시험은 독립적으로 진행할 수 있다.
진행을 맡길 때는 키 원문 대신 `doctor`의 키 존재 여부, 승인할 단계와 USD 상한을 알려준다. 영상은 로컬에서 검수하고 필요한 경우 review ID와 measurement ID를 사용한다.

## 1. 설치와 준비

저장소 루트에서 PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,legacy-providers]"
$Python = (Resolve-Path .\.venv\Scripts\python.exe).Path
$Store = 'D:\Medic\.medic\prototype'
& $Python -X utf8 -m medic doctor --store $Store
& $Python -X utf8 -m medic doctor --store $Store --slicer 'D:\Medic\.medic\Slicer-5.12.4\Slicer.exe'
```

예상: JSON `network_calls_made: 0`, 패키지 버전, 키의 존재 여부, Slicer 경로·존재 여부.
`offline_ready`가 false면 누락 패키지/Python/저장 경로를 수정한다.
키 존재는 실제 모델·가격·승인 검증을 의미하지 않는다. 키 값은 출력하지 않는다.
위 설치 명령은 기존 제공자 어댑터 호환성을 포함한 전체 시험용이다. OpenAI CLI 실행용은 `python -m pip install -e .`로 설치한다.

## 2. 키 없는 합성 회귀시험

```powershell
& $Python -X utf8 -m pytest -q
& $Python -X utf8 -m pytest -q tests/test_workflow_resume.py tests/test_tribunal.py tests/test_tribunal_resume.py tests/test_budget.py
```

모든 실행은 합성·녹화 응답이며 provider 호출 경계·재개·예산 실패를 시험한다.
합격: 실패 0, 중단 후 성공한 호출이 반복되지 않음, 부족한 제공자 검토는 완료 표시하지 않음.
실패 시 traceback과 `pytest` 요약을 보존하고 관련 단일 시험으로 재현한다. 테스트 저장소는 pytest 임시 경로이며 환자 저장소와 분리한다.

## 3. 문헌 수량·견적만 확인

```powershell
& $Python -X utf8 -m medic deliberate ANKLE-PILOT-001 --preset pilot --store $Store
& $Python -X utf8 -m medic deliberate ANKLE-PILOT-001 --preset pilot --evidence-limit 8 --fulltext-limit 3 --store $Store
```

예상 종료 코드 2는 승인 요청용 견적이며 실패가 아니다. `paid_calls_made: 0`.
기본 pilot는 검색 5/선별 20/카드 3/전문 1, 두 번째 명령은 카드 8/전문 3.
가격표는 설정 당시 기준이며 실제 청구액 보장이 아니다. 확정 설정을 출력에서 보존한다.

JSON 설정 파일은 예를 들어 `{"evidence_limit": 6, "fulltext_limit": 2}`이며 `--config`로 연결한다.
CLI 값을 명시하면 파일을 덮어쓴다. 기존 run은 `resume`에 수량 옵션을 끼워 넣어 바꾸지 못한다.

## 4. 목록에서 합성 자료 선택·가져오기

아래는 공개해도 되는 합성 문자열만 사용한다. 실제 원본 경로를 이 디렉터리로 바꾸거나 덮어쓰지 않는다.

```powershell
$Case = 'ANKLE-PILOT-001'
$InputDir = Join-Path $Store 'synthetic-input'
New-Item -ItemType Directory -Force $InputDir | Out-Null
Set-Content -LiteralPath (Join-Path $InputDir 'record.txt') -Encoding utf8 -Value 'SYNTHETIC: right ankle pain after walking. Not a patient record.'
$Inventory = (& $Python -X utf8 -m medic inventory $InputDir --store $Store) | ConvertFrom-Json
$View = (& $Python -X utf8 -m medic inventory-review status --inventory $Inventory.path --store $Store) | ConvertFrom-Json
$Leaf = (Get-Content -Raw -LiteralPath $View.path | ConvertFrom-Json).records | Where-Object classification -eq 'UNKNOWN' | Select-Object -First 1
& $Python -X utf8 -m medic inventory-review assign --inventory $Inventory.path --record-id $Leaf.record_id --role PATIENT_RECORD --case $Case --reviewer local-user --reason '합성 예제 자료 분류' --store $Store
& $Python -X utf8 -m medic ingest-inventory $Case --inventory $Inventory.path --record-id $Leaf.record_id --store $Store
```

예상: inventory JSON 경로와 snapshot별 record ID, 가져오기 intake ID·file_count 1·paid_calls_made 0.
`inventory-staging/`, `raw/`, `ledger.jsonl`은 저장소 아래에 생성된다.
ZIP/중첩 ZIP/ISO 내부 항목도 검수한 leaf ID로 선택한다. 원본·모든 컨테이너·leaf 해시가 달라지면 거부한다.
역할 미검수, 다른 사례, 지원하지 않는 문서 형식은 가져오지 않는다. DICOM은 별도 inspect를 사용한다.
합격: 원본 수정 없음, 같은 항목 재실행에서 파싱 재사용. 실패 시 새 목록을 만들고 분류부터 검토한다.

실자료에서는 `inventory 'D:\Documents\Medical'`로 새 목록을 만든 뒤 최대 문서 3개를 명시적으로 고른다.
목록 파일에는 개인 경로·자료 정보가 있으므로 공개하지 않는다. 모든 PDF를 환자 기록이나 논문으로 자동 분류하지 않는다.

## 5. 개인 조건·질문·기록 의미

```powershell
& $Python -X utf8 -m medic case profile --case $Case --file tests\fixtures\prototype\profile.json --reviewer local-user --reason '합성 조건 입력' --store $Store
& $Python -X utf8 -m medic case questions --case $Case --file tests\fixtures\prototype\questions.json --store $Store
& $Python -X utf8 -m medic case status --case $Case --store $Store
& $Python -X utf8 -m medic case questions --case $Case --store $Store
```

예제는 SYNTHETIC-PERSON의 조건이며 실제 환자에 그대로 적용하지 않는다.
profile과 questions의 event ID·version을 보존한다. 질문 예제의 q-current는 관찰 ID가 없어 보류,
q-prognosis는 horizon/outcome/treatment_state가 없어 보류가 정상이다. `ANSWER`는 구조적 사용 자격이며 의학적 정답 표시가 아니다.
원문 검수 후 질문 `allowed_fact_ids`와 `allowed_measurement_ids`에는 실제 저장소 ID만 연결한다.
그 질문에 필요한 조건이 갖춰지면 관련 질문만 분석 가능해진다.

다른 부위나 치료 단계의 기록이 섞일 수 있는 질문은 질문 객체에 `record_scope`를 추가한다.
다음은 합성 예시다. 검수한 항목만 지정하고 실제 값이 필요한데 확인할 수 없다면 해당 판단을 보류한다.

```json
{
  "record_scope": {
    "patient_id": "person-demo",
    "anatomy": ["ankle", "medial malleolus"],
    "laterality": "left",
    "episode_id": "injury-demo",
    "epoch_ids": ["before", "after"],
    "as_of": "2025-02-01"
  }
}
```

- 같은 손상 사건은 `episode_id`, 허용할 치료 단계는 `epoch_ids`로 지정한다. 두 단계를 명시해도 변화나 인과관계가 입증되지는 않는다.
- `anatomy`는 단일 명칭이나 목록을 받는다. 대소문자를 무시하고 표기가 일치하는지 확인한다. 세부 부위나 동의어를 자동으로 포함하지 않는다.
- `as_of`는 당일을 포함하는 기록 기준일이다. 날짜가 하루 단위로 확인된 검사·사건 또는 영상 날짜를 사용한다. 문서 발급일과 제외한 사건 날짜는 사용하지 않는다.
- 질문의 허용 ID와 별도로 검수 기록에서 비교값을 읽는다. 지정한 값과 충돌하면 `CONFLICT`, 필요한 값이 없으면 `MISSING_DATA`가 된다. `reasons`에서 해당 ID와 항목을 확인한다. 질문에 연결한 개인 기록을 인용하지 않은 답변과 검토자가 인용 범위를 벗어나 뒷받침한 답변은 보류한다.
- 기존 질문에는 자동 적용되지 않는다. 자유 서술한 질문에서 부위나 날짜를 추정하지 않는다. 기존 질문을 보완할 때는 현재 질문 묶음의 ID를 `replaces`로 지정하고 새 버전의 미리보기와 전송 범위를 다시 확인한다. 이 검사는 질문별 근거 사용을 제한한다. 전송할 전체 자료의 범위와 의견 가림은 별도로 검수한다.

질문별 판단·행동 연결 회귀는 다음 명령으로 따로 확인한다.

```powershell
& $Python -X utf8 -m pytest -q tests/test_question_grounding_pipeline.py tests/test_question_runtime.py
```

합격 기준은 잘못된 인용·불충분한 질문 하나가 다른 질문의 답변을 지우지 않는 것이다.
행동에 여러 question ID가 있으면 각 질문의 유효한 답변 claim ID가 필요하다.
`OPTIONS`는 조건부 선택지의 표시 순서이며, `SINGLE_BEST`는 개인 목표·제약·우선순위가 있는 DECISION 질문을 요구한다.
모델이 numeric_support.model_validated를 true로 적는 것만으로 수치 모델이 검증되지는 않는다.
현재 프로토타입에는 독립 검증된 개인 수치 모델이 연결되지 않았으므로 개인 위험·NNT·절대 인과효과 추정은 최종 주장으로 통과시키지 않는다.
구조적 계약 검사 통과와 임상적 수치 검증을 구분한다.
중복 claim ID는 보류하며 보고서의 occurrence_id와 question_id로 각각 추적한다.

추가검사 제안과 보류된 질문의 독립 처리를 확인하려면:

```powershell
& $Python -X utf8 -m pytest -q tests/test_additional_test_pipeline.py
```

이 명령은 공개 합성 입력과 녹화 응답만 사용하며 외부 호출이나 개인 자료 전송을 하지 않는다.
pytest 임시 저장소에 `runs/test-proposals/ledger.jsonl`을 만들고 13개 완료 호출의 재사용을 확인한다.
정상 제안은 보고서의 '추가검사 제안'에 proposal ID·question ID·결과별 판단 변경·부담·긴급도·대안·출처가 표시돼야 한다.
잘못된 질문·인용·결과 분기는 해당 제안 전체와 의존 검사 행동만 보류하고 다른 합의는 보존해야 한다.
`ADDITIONAL_TEST` 행동은 한 `proposal_ids` 항목, 동일 질문·검사명, 빈 `claim_ids`, `OPTIONS`를 요구한다.
제안은 검증을 통과한 같은 질문의 자료 부족·충돌·조건부 주장 또는 답변에 남은 명시적 불확실성을 요구한다.
검사 행동의 전제·장단점도 연결된 제안의 인용 범위를 벗어날 수 없다.
치료·관리 행동은 제안 ID로 진단 답변 근거를 대신할 수 없다. 보류된 제안의 원문은 검수용 이력에만 남는다.
합격 기준은 전체 시험 통과와 재개 시 추가 호출 0건이다. 실패 시 표시된 제안/주장 위치와 보류 이유를 확인하고 개인 자료 실행을 진행하지 않는다.
정책 4.2 이전 실행의 보고서는 열 수 있지만 새 정책의 판단은 새 run으로 생성한다.
실제 모델의 검사 제안 품질과 임상 적절성은 이 합성 시험으로 검증되지 않는다.

논문별 필요한 전문 구간의 검증은 다음 합성 시험으로 확인한다:

```powershell
& $Python -X utf8 -m pytest -q tests/test_fulltext_claim_requirements.py tests/test_literature_integrity.py
```

`claim_reviews[].fulltext_requirements`의 형식은 `[{"evidence_id":"실제 근거 ID","fields":["population","findings"]}]`이다.
이 필드는 읽어야 할 구간의 요건이며 전문 확보·분석 완료 선언이 아니다.
전역 `requires_fulltext_verification`/`required_evidence_fields`는 인용 전체에 적용한다.
출처별 요구 항목이 모두 검증되고, 원문 구절과 유효한 문자 범위·분석 구간·카드/필드의 원본 해시가 연결돼야 통과한다.
접근·분석 범위를 `FULL_TEXT`라고 표시하는 것만으로 통과하지 않는다.
합격은 한 편의 전문으로 다른 미분석 논문을 통과시키지 않고, 필요한 부분 전문은 사용하며, 구간·해시·필수 항목 실패는 해당 주장만 보류하는 것이다.
보고서 '주장별 전문 검증 요청'에는 주장 ID·요건·검토 구절이 남는다. 검토 의견과 최종 통과는 구분한다.
실패 시 출처 ID·분석 문자 구간·필드 근거를 확인한다. 요건을 없애거나 다른 논문의 근거로 대체하지 않는다.
새 정책 4.3은 새 run에 적용한다. 문헌의 실제 의미·표의 임상 해석·환자 적용성은 추가 실제 검증 대상이다.

원문 추출·검수 후 `source-review.json`을 개인 저장소에 복사하여 fact ID·환자/episode/epoch·부위·좌우와 의미를 수정한다.

```powershell
$InputReview = Join-Path $Store 'source-review.json'
Copy-Item tests\fixtures\prototype\source-review.json $InputReview
# 로컬 편집기로 REPLACE_WITH_REVIEWED_FACT_ID 및 실제 원문 의미를 수정한 뒤 실행
& $Python -X utf8 -m medic case review-input --case $Case --file $InputReview --reviewer local-user --reason '원문과 의미·연결 확인' --store $Store
```

템플릿을 수정하지 않으면 unknown fact ID로 거부되는 것이 정상이다.
추출 검수의 ID는 원문 검수 프롬프트와 ledger의 HIGH_IMPACT_FACTS_CONFIRMED.context.fact_details에서 확인한다.
분류: observation / clinician_assertion / request / procedure / self_report / actual_exposure / derived_measure.
처방·요청은 실제 노출이 아니다. actual_exposure는 시행 근거, derived_measure는 derived_from_ids가 필요하다.
날짜는 authoring/issuance/acquisition/event 등을 구분하고 year/month/day/unknown 정밀도를 유지한다.
검사일만 확인되는 문서에서 모델이 검사일을 손상·수술 등의 사건 날짜로도 제시할 수 있다. 이때 대화형 원문 검수에서 `/no-date 검사 당시 고정물이 보인다고 기재됨. 시술일 미기재.`처럼 명령 뒤에 검수한 문구를 입력한다. 원래 후보 ID·위치와 모델 응답을 보존하고, 검수한 문구의 `scope.event_date`를 비운다. 검사일은 `review-input`의 `dates`에서 `acquisition`으로 별도 기록한다. 이전 의미 검수가 오래된 것으로 표시되면 다시 검수한다.
이 명령은 분류·출처·좌우를 바꾸지 않는다. 의뢰란을 판독 소견으로 잘못 분류했거나 손상일 자체가 근거 없는 후보라면 `?`로 보류한다. 같은 검수 중 다른 창에서 항목을 철회하면 필수 검수 누락을 확인하고 최신 원장으로 검수를 재개한다.
missingness는 present/explicit_negative/not_provided/not_measured/not_assessable이다.
정정에는 기존 event ID를 `--replaces`로 연결하고, 철회는 해당 명령의 `--withdraw EVENT_ID`를 사용한다.
원문 문구 변경·원문 철회로 검수 참조가 오래되면 재검수를 요구하고 이전 버전을 자동 복구하지 않는다.

## 6. Slicer 합성 왕복과 수동 계측

먼저 기술적 합성 정답 시험:

```powershell
$Prepared = (& $Python -X utf8 -m medic dicom prepare-slicer-test --store $Store) | ConvertFrom-Json
$env:MEDIC_SLICER_VALIDATION_CONFIG = $Prepared.config_path
$Slicer = 'D:\Medic\.medic\Slicer-5.12.4\Slicer.exe'
$TestProcess = Start-Process -FilePath $Slicer -ArgumentList @('--ignore-slicerrc','--no-splash','--no-main-window','--testing','--python-script', (Join-Path (Get-Location) 'scripts\slicer_roundtrip_test.py')) -WindowStyle Hidden -PassThru -Wait
Get-Content -Raw -LiteralPath $Prepared.result_path | ConvertFrom-Json
```

합격은 새 result.json의 `status: PASSED`와 오차 ≤1e-6이다. launcher 종료 0만으로 판정하지 않는다.
거리 √145 mm, 각도 90°, 표시 부피 576 mm³, 평가 영역 6912 mm³, 비율 1/12,
좌표·원본 픽셀 순서·표시 위치·측정 ID/이름/방법 메타데이터를 확인한다.
실패하면 stdout/stderr와 새 결과를 보존하고 새 prepare로 재시험한다. 예전 PASSED 파일을 재사용하지 않는다.

실자료 수동 계측 준비:

```powershell
$Inspection = (& $Python -X utf8 -m medic dicom inspect --inventory $Inventory.path --store $Store) | ConvertFrom-Json
$Manifest = Get-Content -Raw -LiteralPath $Inspection.path | ConvertFrom-Json
$Series = $Manifest.series | Where-Object measurement_eligible | Select-Object -First 1
& $Python -X utf8 -m medic dicom launch-review --manifest $Inspection.path --series $Series.series_uid --slicer $Slicer --launch --store $Store
```

합성 text inventory에는 적합 영상이 없으므로 실제 DICOM 목록이나 prepare가 만든 manifest로 실행한다.
자동 첫 시리즈 선택은 예시일 뿐, 실제 대상·좌우·촬영 범위를 확인해 명시적으로 선택한다.
Slicer는 선택한 볼륨을 열며 기준점은 사용자가 표준 Markups Line/Angle로 지정한다.
Python Console에서 명시적으로 해당 노드만 연결·내보낸다:

```python
line = slicer.util.getNode('Line')  # 실제 만든 노드 이름으로 변경
medic_bind(line)
# 방법·좌우·epoch·기준점·조건은 실제 검수한 measurement-metadata.json 내용으로 설정
line.SetAttribute('Medic.Metadata', json.dumps(metadata))
review_path = medic_export([line])
print(review_path)
```

`metadata`는 검수한 JSON을 `json.loads`로 읽은 dict다. UNKNOWN 촬영 조건을 추측으로 채우지 않는다.
다른 시리즈에 연결된 노드나 연결하지 않은 노드는 거부한다. 장면의 모든 기준점을 일괄 내보내지 않는다.
가져오기 전에 검수자가 사례와 시리즈의 연결을 확인하고 같은 저장소의 `dicom inspect` 결과를 등록한다.
이미 다른 사례에 연결된 검사와 검사 원본 일부가 겹치면 등록을 거부한다.
이전 가져오기 이력도 연결 검사에 사용한다. 기존 사례의 새 계측을 가져오려면 먼저 시리즈를 등록한다.

```powershell
$Reviewer = Read-Host '로컬 검수자 별칭'
$LinkReason = Read-Host '사례와 촬영 시리즈를 연결한 확인 근거'
& $Python -X utf8 -m medic dicom bind-series --manifest $Inspection.path --series $Series.series_uid `
  --case $Case --reviewer $Reviewer --reason $LinkReason --store $Store
$ReviewPath = Read-Host 'Slicer가 출력한 review.json 절대 경로'
& $Python -X utf8 -m medic dicom import-review --manifest $Inspection.path --review $ReviewPath `
  --case $Case --reviewer $Reviewer --store $Store
```

연결에서 `USER_REVIEWED_SOURCE_BINDING`과 `binding_id`, 가져오기에서 같은 `source_binding_id`와 새 `review_id`를 확인한다.
원본 해시·검사 manifest·시리즈·좌표·단위·기하를 확인한다. `USER_REVIEWED`는 사용자가 선언한 검수 상태다.
수정은 `--replaces-review-id OLD_ID --amendment-reason '수정 이유'`, 철회는
`dicom withdraw-review --case CASE --review-id ID --reviewer USER --reason TEXT --store STORE`를 사용한다.
수정은 실제 수정된 기준점이나 메타데이터를 재검수한 뒤 가져온다. 이후 활성 검수에는 새 ID만 표시되어야 한다.
최신 검수를 철회하면 해당 계측이 활성 입력에서 빠져야 한다. 원본과 이전 보고서 및 검수 이력의 해시는 보존한다.

## 7. 두 시점 수동 지표 비교

### LLM 기준점 후보를 먼저 표시하기

M5에서 단면과 두 점을 찾기 어려우면, 등록·사례 연결을 마친 CT에서 후보를 요청할 수 있다.
다음 준비 명령은 로컬에서 시상면 3장과 관상면 1장, 전송 지시문과 승인 해시를 만든다.
자동 단면 선택은 상부 단면의 고밀도 픽셀 중앙값과 좌우 8 mm 간격을 이용한 후보 탐색이다.
해부학적 중앙 단면을 확정한 상태는 아니며, 모델은 단면이나 경계가 모호하면 `ABSTAIN`을 반환한다.
현재 환자 좌표축에 정렬된 비압축 CT를 지원하고 경사진 시리즈는 이유를 반환한다.

```powershell
$CandidateInput = (& $Python -X utf8 -m medic dicom prepare-landmarks --manifest $Inspection.path `
  --series $Series.series_uid --case $Case --store $Store) | ConvertFrom-Json
$CandidateInput.preview_path
$CandidateInput.input_sha256
```

미리보기 네 장에서 개인 식별 문자와 이미지 범위, 방향, 지시문을 확인한다. 새 입력 묶음의 전송을 승인받은 뒤 실행한다.
OpenAI Codex 모델은 `gpt-6.1-sol`, 한도는 묶음당 1회다. PNG·익명 번호와 고정 지시문만 첨부한다.
검사 식별자·원본 DICOM·환산 행렬은 로컬에서 원본 연결과 계산에 사용한다.

```powershell
$Candidate = (& $Python -X utf8 -m medic dicom analyze-landmarks --input $CandidateInput.path `
  --input-sha256 $CandidateInput.input_sha256 --reviewer $Reviewer --codex-calls 1 `
  --approve-transmission --store $Store) | ConvertFrom-Json
```

응답이 `CANDIDATE`이면 후보 두 점과 로컬 거리 계산을 저장한다. `ABSTAIN`이면 이유를 저장하며 점을 표시하지 않는다.
같은 성공 입력의 재개는 완료 응답을 재사용한다. 실패한 시도도 1회 한도에 포함한다.
상한 도달 뒤 같은 묶음을 다시 준비해도 호출 한도가 초기화되지 않는다. 새 입력은 다시 검수·승인한다.

#### 기존 일회성 실험 후보 복구

초기 일회성 실험의 v1 묶음은 저장된 응답에서 검수 후보를 복구할 수 있다. `$Legacy`에는 기존 실험 디렉터리, `$ApprovedHash`에는 당시 승인 기록에서 확인한 범위 해시를 넣는다. `$LocalMapping`에는 같은 등록 CT와 사례로 `prepare-landmarks`가 만든 `$CandidateInput.path`를 넣는다. 이 파일은 원본과 좌표의 연결에 사용한다.

```powershell
$Candidate = (& $Python -X utf8 -m medic dicom recover-landmarks --legacy-dir $Legacy `
  --legacy-scope-sha256 $ApprovedHash --input $LocalMapping --store $Store) | ConvertFrom-Json
$Candidate.path
```

성공 출력에서 `status`가 `UNREVIEWED_LLM_CANDIDATE`, `external_calls`가 `0`인지 확인한다. 당시 승인·응답과 현재 원본 연결, PNG, 좌표와 거리가 모두 일치해야 한다. 같은 입력으로 다시 실행하면 같은 후보 경로를 돌려준다. 기존 실험 기록과 승인 범위는 별도로 보존한다. 새 모델 호출에는 새 전송 승인이 필요하다.

#### Slicer에서 후보 검수

검수자는 6절의 `launch-review`로 같은 CT 원본을 먼저 열어, 판독문과 후보선을 보지 않은 상태에서 의도한 관절면과 앞뒤 뼈 경계를 확인한다. 그다음 아래 명령으로 후보선을 열어 대조한다.

```powershell
& $Python -X utf8 -m medic dicom launch-landmarks --candidate $Candidate.path `
  --slicer $Slicer --launch --store $Store
```

Slicer에는 잠긴 노란 선과 한국어 검수 창이 열린다. 두 점이 맞으면 승인하고, 다르면 잠금을 풀고 수정한다.
두 기준점의 정의, 단면과 위치 기준, 검수자, 확인란을 채워 내보내면 원래 모델 좌표와 최종 좌표, 승인·수정 상태가 함께 저장된다.
검수자는 자신이 확인한 범위만 기록한다. 좌우·촬영 조건 미확인은 `UNKNOWN`을 유지한다.
기준점을 판단하기 어려우면 보류한다. 보류 버튼은 검수 파일을 만들지 않는다. 일반 Markups 내보내기를 사용해도 미검수 모델 후보는 가져오기에서 거부된다.
표시된 경로를 6절의 `dicom import-review`에 전달하고, `--reviewer`에는 내보낼 때 기록한 같은 별칭을 사용한다.
같은 시리즈의 수정 가져오기는 기존 `--replaces-review-id`와 사유를 지정한다.
M6에는 가져와 검수한 계측 ID를 명시적으로 선택한다.

`dicom inspect-landmarks --candidate PATH --store STORE`는 원본·입력·완료 원장과 후보 좌표를 다시 대조하는 로컬 명령이다.
Slicer는 이 검사를 MEDIC을 실행한 Python으로 수행해 Slicer Python의 추가 모델 패키지 설치 없이 검수한다.

```powershell
& $Python -X utf8 -m medic dicom compare-measurements --case $Case --before-review BEFORE_REVIEW_ID --before-measurement BEFORE_MEASUREMENT_ID --after-review AFTER_REVIEW_ID --after-measurement AFTER_MEASUREMENT_ID --store $Store
```

두 review ID는 import 출력, measurement ID는 해당 review JSON에서 읽는다. 예시 토큰을 실제 ID로 바꾼다.
결과는 `imaging/comparisons/<hash>.json`. COMPARABLE에서만 scalar 차이를 계산하며 검사 좌표를 직접 빼지 않는다.
좌우·방법·단위·epoch·촬영 조건이 다르거나 촬영일이 동일·역순이면 `INCOMPATIBLE`이다.
촬영일 또는 비교에 필요한 조건을 확정할 수 없으면 `LIMITED_UNKNOWN`으로 차이 계산을 보류한다.
반복측정 오차가 검수되면 `--repeatability-bound 값 --repeatability-source 출처`를 함께 지정한다.
오차 이내는 안정의 증명이 아니며 clinical_change는 NOT_ESTABLISHED다. 실제 두 시점 자료가 없으면 미검증으로 기록한다.

## 8. 비용·전송 승인 후 실제 제공자 시험

### CT·X-ray 후보 소견과 판독 대조

먼저 CT·X-ray의 환자, 부위, 좌우를 로컬에서 확인한다. `$CtSeries`와 `$XraySeries`에 확인한 시리즈 UID를 지정한다. `$Manifest`에는 `dicom inspect`가 출력한 manifest 경로를 지정한다.

```powershell
$Preview = & $Python -X utf8 -m medic dicom prepare-pilot --case $Case `
  --manifest $Manifest --ct-series $CtSeries --xray-series $XraySeries --store $Store | ConvertFrom-Json
Invoke-Item -LiteralPath $Preview.preview_path
& $Python -X utf8 -m medic providers smoke --synthetic-image --backend codex `
  --codex-calls 1 --run-id synthetic-image-001 --store $Store
```

`REVIEW_REQUIRED`의 HTML에는 최대 9개 CT 대표 단면과 2개 X-ray, 표시 정보와 묶음 해시가 있다. 해당 원본은 로컬에 보관한다. 대표 단면의 커버리지에는 한계가 있다. 촬영 방향과 보정 정보가 확인되지 않으면 미확인으로 취급한다. X-ray에 보정 정보가 없으면 물리 거리를 계산할 수 없다. 합성 연결 시험의 성공은 `PASSED`이며, 픽셀 입력과 응답 경로를 검증한다.

미리보기의 그림을 클릭하여 원래 PNG 크기에서 식별정보를 검수한다. 픽셀에 정보가 있으면 `$Masks` 경로에 UTF-8 JSON으로 가릴 좌표를 적는다. 예시 `{"XRAY-1":[[0,0,120,40]]}`의 네 수는 왼쪽, 위, 오른쪽, 아래 좌표다. 실제 좌표는 이미지를 보고 지정한다.

```powershell
$Preview = & $Python -X utf8 -m medic dicom redact-pilot `
  --input $Preview.path --masks $Masks --store $Store | ConvertFrom-Json
Invoke-Item -LiteralPath $Preview.preview_path
```

최종 미리보기의 각 이미지와 표시 정보, 정확한 해시, 시도 상한을 확인한 다음 전송을 승인한다. 아래 예시에는 CT와 X-ray 각 1회가 포함된다. 실패한 시도도 상한에 포함한다. 같은 ID와 해시로 재개하면 성공한 요청을 재사용한다. 허용 시도를 모두 사용했으면 실패 원인을 확인하고 새 승인과 새 ID로 진행한다.

```powershell
$Seal = & $Python -X utf8 -m medic dicom analyze-pilot --input $Preview.path `
  --input-sha256 $Preview.input_sha256 --reviewer local-user --run-id image-pilot-001 `
  --codex-calls 2 --approve-transmission --store $Store | ConvertFrom-Json
```

두 응답이 검증되면 `SEALED`와 `result_sha256`을 반환한다. 봉인 파일에는 이미지 ID와 영역, 후보 관찰, 불확실성, 커버리지 한계가 있다. 판독문은 봉인 이후 로컬에서 대조한다. `$CompareReview`에 다음 예시의 해시·경로·UID와 원문 구절을 실제 값으로 교체해 저장한다. 후보와 판독 항목 번호는 각각 1부터 시작하며 모든 항목의 대응을 기록한다.

실행이 중단되면 호출 없이 아래 명령으로 완료한 영상 종류와 예약된 시도 수를 확인한다. `INCOMPLETE`이고 `attempts_remaining`이 남아 있으면 승인 당시의 입력·해시·검수자·상한과 같은 명령으로 재개한다.

```powershell
& $Python -X utf8 -m medic dicom status-pilot --run-id image-pilot-001 --store $Store
```

```json
{
  "result_sha256": "sha256:REPLACE_WITH_SEAL_HASH",
  "case_id": "SYNTHETIC-ANKLE",
  "modality": "CT",
  "study_uid": "1.2.3",
  "reviewer": "local-user",
  "same_exam_confirmed": true,
  "report_path": "D:/local/synthetic-reference.pdf",
  "report_sha256": "sha256:REPLACE_WITH_REPORT_HASH",
  "references": [{"page": 1, "quote": "A contour is visible."}],
  "rows": [{"candidate_index": 1, "reference_index": 1, "relationship": "AGREEMENT", "explanation": "Both describe the same location."}]
}
```

```powershell
& $Python -X utf8 -m medic dicom compare-pilot --sealed $Seal.path --review $CompareReview --store $Store
```

결과는 `COMPARED`와 대조 파일 경로다. 원본 PDF 바이트 해시와 페이지의 구절을 검증한다. 잠긴 PDF는 `--pdf-password-prompt`로 로컬 터미널에서 연다. 페이지에서 구절을 확인할 수 없는 스캔은 대조를 보류한다. `AI_MISSED`는 비교 가능한 영상 범위의 판독 항목만 입력한다. 선택한 영상 바깥의 항목은 `NOT_COMPARABLE`로 기록한다. `REPORT_SILENT`는 해당 항목에 판독문 언급이 없다는 뜻이다. 대조 결과에 임상 정확도 점수를 매기지 않는다.

후보를 원본 영상과 직접 대조해 확인했다면 `$ObservationReview`에 `result_sha256`, `case_id`, `reviewer`, `source_pixels_reviewed: true`, `observations: [{"modality":"CT","candidate_index":1,"observation":"사용자가 확인한 시각 관찰"}]`을 적는다.

```powershell
& $Python -X utf8 -m medic dicom review-pilot --sealed $Seal.path --review $ObservationReview --store $Store
```

`USER_REVIEWED`의 fact ID를 사례 입력 검수에서 `observation`으로 분류하면 가림 모드에서 사용할 수 있다. 정량 지표에는 6절의 Slicer 계측 경로를 사용한다.

정정할 때는 같은 후보 항목에 새 `observation`과 현재 검수 이벤트의 `replaces_event_id`를 넣고, 최상위에 `reason`을 기록해 `review-pilot`을 다시 실행한다. 철회는 해당 항목의 `observation`을 제거하고 `withdraw: true`와 `replaces_event_id`를 지정한다. 정정 후에는 바뀐 내용을 사례 입력에서 다시 분류한다. 철회된 관찰은 새 판단에서 빠지며, 이전 실행의 봉인과 관찰 이력은 조회할 수 있다.

### Codex 구독으로 실행

`codex login status`에서 ChatGPT 로그인을 확인한다. MEDIC의 `--backend codex`는 로그인된 로컬 Codex CLI에 각 요청을 전달하고 JSON 스키마로 결과를 검증한다. 현재 선택 모델은 `gpt-6.1-sol`이다. [Codex 인증](https://learn.chatgpt.com/docs/auth) · [Codex 비대화형 실행](https://learn.chatgpt.com/docs/non-interactive-mode)

```powershell
# 예상 호출 수만 확인
& $Python -X utf8 -m medic providers smoke --backend codex --run-id codex-check-001 --store $Store
# 합성 연결 시험 한 건 실행
& $Python -X utf8 -m medic providers smoke --backend codex --codex-calls 1 --run-id codex-check-001 --store $Store
# 실자료 판단 단계의 예상 호출 수 확인
& $Python -X utf8 -m medic deliberate $Case --backend codex --preset pilot --run-id codex-pilot-001 --store $Store
```

연결 시험의 성공 상태는 `COMPLETE`와 OpenAI 항목의 `PASSED`다. 같은 ID로 실행하면 완료 응답을 재사용한다. 개인 자료는 전송 범위를 승인한 뒤 `review`, `deliberate`, `resume` 또는 AI `compare-clinician`에서 `--backend codex --codex-calls N --approve-transmission`을 지정한다. `N`은 해당 실행에서 허용할 시도 수로 바꾼다. 검색식을 검토한 뒤 재개 시 `--approve-search`를 추가한다.

실패한 시도도 상한에 포함한다. 판단 실행의 모델, 백엔드와 시도 상한은 실행에 고정되며 재개 시 같은 값을 사용한다. 호출 수와 응답의 보고 토큰을 확인할 수 있고, 구독의 남은 한도는 ChatGPT에서 확인한다. 단계별 출력 토큰 수는 프롬프트 목표치다.

### API 키로 실행

이 절은 자동 실행하지 않는다. 설정 모델·현재 가격·키와 승인한 전송 범위를 확인한 후 사용자가 수행한다.
가격/모델은 `MEDIC_MODEL_REGISTRY` JSON으로 고정한다. 설정 가격은 실제 청구액 보장이 아니다.

키는 제공자 콘솔에서 발급하고 MEDIC를 실행할 PowerShell에서 아래처럼 입력한다. 프롬프트는 입력을 숨기며 환경변수는 현재 셸과 그 자식 프로세스에만 전달된다. 키를 채팅, 저장소, registry JSON에 적지 않는다.

```powershell
$env:OPENAI_API_KEY = ([pscredential]::new('api', (Read-Host 'OpenAI API key' -AsSecureString))).GetNetworkCredential().Password
& $Python -X utf8 -m medic doctor --store $Store
```

이 방식으로 설정한 키는 별도로 시작한 Codex 세션에 자동 전달되지 않는다. 이 경우 위 PowerShell에서 직접 시험을 실행한다. 별도 registry를 사용한다면 `api_key_env`에 지정한 이름과 일치시킨다. 시험이 끝나면 셸을 닫아 해당 세션의 키를 지운다.

실행 전 선택한 프로젝트의 모델 접근 권한과 요금제를 확인한다. [OpenAI API 가격](https://developers.openai.com/api/docs/pricing)

먼저 합성 입력만 사용하는 smoke 견적:

```powershell
& $Python -X utf8 -m medic providers smoke --run-id smoke-pilot-001 --store $Store
```

승인된 smoke 예산을 정한 뒤에만:

```powershell
$SmokeBudget = [double](Read-Host '별도로 승인한 smoke 예산 USD')
& $Python -X utf8 -m medic providers smoke --run-id smoke-pilot-001 --approve-cost --budget-usd $SmokeBudget --approval-id smoke-pilot-001 --store $Store
```

OpenAI PASSED와 모델·응답 ID·사용량을 확인한다. 연결 시험은 합성 요청 1회다. 실패는 INCOMPLETE로 기록하며 같은 ID로 재실행하면 완료 호출을 재사용한다.
결과를 공유할 때는 run ID, 제공자별 상태와 실패 유형만 사용한다. 합성 시험 승인은 실제 자료의 추출·판단과 별도로 다룬다.
키 없음·미지원 모델·스키마·잘린 응답이면 설정을 수정하고 예산/모델을 바꿀 경우 새 run ID를 만든다.

실제 문서 추출은 견적부터 확인:

```powershell
& $Python -X utf8 -m medic review $Case --interactive --store $Store
$ExtractionBudget = [double](Read-Host '별도로 승인한 추출 예산 USD')
& $Python -X utf8 -m medic review $Case --interactive --approve-cost --approve-transmission --budget-usd $ExtractionBudget --approval-id extraction-pilot-001 --store $Store
```

스캔 PDF/사진은 영상 토큰 상한도 별도 검토하여 `--image-tokens-bound`로 지정한다. 산정할 수 없으면 중단이 정상이다.
검수는 문서의 기재 내용 확인이며 의학적 사실의 확정이 아니다. 답변은 항목별 저장되어 중단 후 재사용한다.
원문·검수 다음에 개인 조건/의미/질문을 갱신하고 판단 견적을 재확인한다.

여러 진료 내역을 묶은 PDF에서는 필요한 원본 페이지만 추출할 수 있다. 개인 저장소의 `ledger.jsonl`에서 해당 사례의 `REAL_FILES_INGESTED` 이벤트를 찾아 `payload.intake.files[].artifact.artifact_id`를 확인한다. 페이지 번호는 PDF 첫 페이지를 1로 센다.

```powershell
$PdfArtifact = 'artifact-REPLACE_WITH_INGESTED_PDF_ID'
$DocumentArgs = @('review', $Case, '--interactive', '--backend', 'codex',
  '--pdf-page', $PdfArtifact, '3', '--store', $Store)
& $Python -X utf8 -m medic @DocumentArgs
```

`selected_pdf_pages`에 표시된 PDF와 페이지가 의도한 선택과 일치하는지 확인한다. 단일 배치의 견적은 호출 3회다. 여러 페이지가 필요하면 `--pdf-page PDF_ID PAGE`를 반복한다. 암호화된 PDF는 `--pdf-password-prompt`로 로컬에서 암호를 입력한다. 혼합 페이지에서는 해당 페이지의 텍스트 블록과 원본에서 다시 렌더링해 검증한 전체 페이지 이미지가 추출 입력에 포함된다. 다른 페이지나 파일은 추출 입력에서 빠진다. 원본 해시와 페이지 번호는 출처 참조에 유지된다.

선택한 입력과 시도 상한이 승인되면 같은 인수에 `--codex-calls N --approve-transmission --approval-id EXTRACTION_APPROVAL_ID`를 붙인다. 재개에는 같은 선택과 승인 ID를 사용한다. 추출 답변을 받은 후에는 제안 사실별 문구를 원문과 대조하고 불확실한 항목을 보류한다.

```powershell
& $Python -X utf8 -m medic deliberate $Case --preset pilot --run-id pilot-001 --store $Store
$DecisionBudget = [double](Read-Host '별도로 승인한 판단 예산 USD')
& $Python -X utf8 -m medic deliberate $Case --preset pilot --run-id pilot-001 --approve-cost --approve-transmission --budget-usd $DecisionBudget --approval-id decision-pilot-001 --store $Store
& $Python -X utf8 -m medic literature search-plan pilot-001 --store $Store
# 출력 검색식의 식별정보를 검토한 뒤에만 승인하여 재개
& $Python -X utf8 -m medic resume pilot-001 --approve-cost --approve-transmission --approve-search --store $Store
& $Python -X utf8 -m medic report pilot-001 --format html --store $Store
```

검색 검수로 일시 중단되는 것은 정상이다. 외부 검색은 비식별 임상 검색식만 사용하고 DICOM 원본은 보내지 않는다.
완성 보고서는 `reports/pilot-001/`에 저장한다. 기록·계측 분석, 반증·대안 검토, 문헌·환자 적용성 검토가 같은 OpenAI 모델에 각각 요청을 보낸다. 각 1차 의견은 다른 두 역할의 비평을 받고 세 역할이 종합안을 검토한다. 보고서에서 역할, 주장별 원문 근거와 보류를 확인한다.
비용과 개인 자료 전송 승인은 별개다. `--approve-cost`만으로 개인 입력을 전송하지 않는다.

## 9. 의견 가림·봉인·사후 비교

입력 분류를 완료하고 blind-review.json의 질문·개인 조건 항목·영상 review ID를 실제 검수한 값으로 설정한다.
실자료 M6 시험은 원본 픽셀에서 독립 검수한 직접 관찰과 검수 뒤 가져온 계측을 각각 하나 이상 확보한 뒤 진행한다. 관찰은 8절의 `dicom review-pilot`로 등록하고 사례 입력에서 `observation`으로 분류한다. 사용할 계측의 영상 review ID는 가림 승인 파일에 명시한다.
기존 사례 질문이 판독문이나 가림 대상 사실을 참조하면 가림 승인 JSON에 `"include_case_questions": false`를 설정하고,
별도로 검수한 중립 질문을 `--question`으로 전달한다. `questions_reviewed`를 `true`로 설정하기 전에 질문과 계측의 자유 입력 메타데이터까지 검토한다.
기존 사례 질문과 완료 보고서는 보존된다. 철회되거나 현재 검수 목록에 없는 영상 review ID는 실행 전에 거부한다.
기관 제약·의료진 권고·전언·과거 AI 결론을 본인 경험이나 관찰로 재분류하지 않는다.

`$BlindReview`에는 `tests/fixtures/prototype/blind-review.json`을 참고해 로컬에서 만든 검수 파일 경로를, `$NeutralQuestion`에는 검수한 중립 질문을 지정한다. 새 질문이나 자료에는 새 실행 ID를 사용한다.
실행에 사용할 설정으로 미리보기와 견적을 확인한다.

```powershell
$BlindArgs = @('deliberate', $Case, '--backend', 'codex', '--preset', 'pilot',
  '--mode', 'clinician-blind', '--blind-review', $BlindReview, '--question', $NeutralQuestion,
  '--run-id', 'blind-001', '--store', $Store)
& $Python -X utf8 -m medic @BlindArgs --preview-blind
```

`path`의 JSON은 가림 적용 후 사례 입력과 질문을 담는다. `input_sha256`은 같은 파일의 해시다.
`visible_fact_count`, `measurement_count`, `withheld_fact_count`, `network_calls_made: 0`을 확인한다. 보이는 사실 중 직접 관찰이 실제로 포함됐는지 JSON에서 확인한다.
실자료 실행 전 미리보기 해시, 실제 전송 필드, Codex 시도 상한을 제시해 새 승인을 받는다.
새 전송 승인 뒤에는 `$BlindArgs`에 `--expected-blind-input-sha256 승인해시 --codex-calls 승인상한 --approve-transmission --approval-id 새승인ID`를 붙여 실행한다.
전송 직전 입력이 검수 해시와 일치하는지 확인한다. 미리보기에는 외부 호출 뒤 생성되는 검색식과 문헌 결과가 포함되지 않는다.
`literature search-plan blind-001 --store $Store`에서 검색식을 비식별 검수하고 별도 승인을 받는다. 서비스명과 주제 라벨이 붙은 행은 검수한 검색식 본문만 골라 `{"queries":[...]}` 형태의 파일로 저장한다. `$SearchFile`에 그 파일 경로를 지정하고, 승인할 검색식의 정규 JSON SHA-256을 `$SearchHash`에 넣어 미리보기와 재개에 함께 사용한다.

```powershell
$SearchHash = & $Python -X utf8 -c 'import sys; from medic.extended_cli import read_json; from medic.ledger import canonical_json_bytes, sha256_digest; print(sha256_digest(canonical_json_bytes(read_json(sys.argv[1]))))' $SearchFile
& $Python -X utf8 -m medic literature search-plan blind-001 --store $Store `
  --reviewed-search-file $SearchFile --expected-search-review-sha256 $SearchHash
& $Python -X utf8 -m medic resume blind-001 --backend codex --codex-calls $ApprovedCap `
  --approve-transmission --approve-search --store $Store `
  --reviewed-search-file $SearchFile --expected-search-review-sha256 $SearchHash
```

첫 명령은 `reviewed_search.queries`와 원안·검수안 해시를 확인하는 로컬 미리보기다. 검색 승인 뒤 두 번째 명령을 실행한다. 재개는 같은 승인 상한과 원장에 고정된 검수 검색식을 사용한다. 서비스 라벨이 없는 기존 계획은 검수 후 `--approve-search`로 재개할 수 있다. 입력과 자료 기준 시점을 고정하고 세 역할의 독립된 첫 판단과 최종 검토를 마치면 `BLIND_RESULT_SEALED`로 봉인한다.
가림 mode의 문장 일치 검사는 완전한 의미적 비식별/가림 보장을 뜻하지 않으므로 입력 분류의 사람 검수가 필요하다.

```powershell
& $Python -X utf8 -m pytest -q tests/test_blind_pipeline.py tests/test_blinding.py
```

이 시험은 네트워크 연결을 차단하고 녹화 응답으로 검색 계획, 선별, 판단, 보고서, 봉인·비교를 확인한다. OpenAI 단일 경로의 합성 시험은 `python -m pytest -q tests/test_openai_workflow.py`로 실행한다.
가린 문장이 검색식·중첩 메타데이터·모델 출력에 다시 나타나면 다음 외부 호출 전에 중단해야 한다.
JSON 이스케이프 해석은 최대 16겹이며 더 깊으면 미승인 입력으로 중단한다.
23개 종단 시나리오 통과는 의미적 가림·임상 정확도의 검증이 아니다.

```powershell
& $Python -X utf8 -m medic compare-clinician blind-001 --store $Store
```

봉인 전이면 거부한다. 봉인 후에는 비교 입력 경로와 별도 AI 비교 견적만 제공한다.
비교 AI 호출은 별도 비용·전송 승인 후 `--approve-cost --approve-transmission --budget-usd 승인액 --approval-id 새비교승인ID`로 실행한다.
동일 사례의 판독문과 로컬에서 대조할 때는 `--file`로 `{"rows":[{"clinician_fact_id":"실제 ID","ai_claim_id":"실제 ID","relationship":"INSUFFICIENT_EVIDENCE","explanation":"검수한 설명"}],"unresolved":[]}`를 제공한다. 수동 비교는 외부 호출 없이 저장한다.
양측 ID는 출력된 comparison input JSON에서 확인한다. 모르는 ID·다른 run·다른 사례는 거부한다.
AGREEMENT/CONFLICT/ASSUMPTION_DIFFERENCE/TIME_DIFFERENCE/INSUFFICIENT_EVIDENCE를 구분하고 정확도 점수는 만들지 않는다.
결과는 `comparisons/results/`에 새로 저장하며 원래 보고서·봉인 결과를 바꾸지 않는다.

## 10. 장애·재개·후속 자료·증빙

### 동일 검색 후보로 초록과 선택 전문 비교

같은 검수 입력·질문·모델·검색 한도에서 첫 실행은 `--fulltext-limit 0`으로 시작한다. 검색식은 기존 절차로 검수한다. 다음 실행은 새 ID와 새 전송 승인으로 시작하고 `--fulltext-limit 1 --reuse-search-from`을 지정한다.

```powershell
& $Python -X utf8 -m medic deliberate $Case --preset pilot --backend codex `
  --fulltext-limit 0 --run-id abstracts-001 --store $Store
& $Python -X utf8 -m medic deliberate $Case --preset pilot --backend codex `
  --fulltext-limit 1 --reuse-search-from abstracts-001 --run-id selective-001 --store $Store
```

위 명령은 각각 호출 수 확인용이다. 각 실행의 정확한 입력을 검수하고 승인된 `--codex-calls N --approve-transmission`을 추가해 실행한다. 두 번째 실행의 `literature search-plan`에 저장된 검색식을 확인해 재개한다. 두 실행이 완료되면 아래 명령으로 후보 묶음의 일치 여부, 실제 분석 범위, 토큰과 경과 시간을 확인한다.

```powershell
& $Python -X utf8 -m medic compare-runs abstracts-001 selective-001 --store $Store
```

`same_search_snapshot: true`가 같은 검색 후보를 뜻한다. 선별·전문 검토·판단은 각 실행에서 수행한다. 주장별 원문 뒷받침, 숫자·단위·분모, 개인 적용성은 별도로 검수한다. 보고서가 달라진 사실만으로 개선으로 기록하지 않는다.

문서 추출의 출처 위치, 문헌 선별의 후보·쟁점 ID, 전문 검토의 원문 인용 위치가 검증을 통과해야 완료 응답이 저장된다. 실패한 Codex 시도도 승인 상한에 포함된다. 남은 시도가 있으면 같은 입력·설정으로 재개하고, 유효했던 단계의 응답이 재사용되는지 확인한다. 문서 추출은 기존 `review --interactive` 명령을 같은 승인 ID로 다시 실행하고, 종합 판단은 `resume`으로 이어간다.
검수 자료가 수정·철회된 뒤 미완료 실행을 재개하면 승인 당시 사례 입력과 달라졌는지 확인하고,
달라졌다면 새 입력을 검수해 새 실행을 만든다. 완료 실행의 재개는 저장된 결과에서 보고서를 다시 만들며 외부 호출은 0회다.

| 상황 | 다음 행동·합격 기준 |
|---|---|
| 키 없음/모델 미지원 | doctor 및 registry 확인. 자동 모델 대체 없음 |
| 제공자 장애/스키마/잘림 | run ID와 오류 종류 보존, 동일 승인으로 resume. 완료 호출 재사용 |
| 예산 부족/응답 유실 | 미결 예약 유지. 임의로 예약 삭제하지 않고 과금 확인 후 새 승인·새 실행 |
| 설정·가격·모델·입력 변경 | 기존 run 변조 거부. 새 run ID와 예산 검토 |
| 검색식 식별정보 | 승인하지 않고 원인 입력을 수정한 새 실행 |
| 원본/압축/영상 해시 불일치 | 원본 선택·목록·검수부터 갱신. mismatch 결과 가져오기 거부 |
| source review가 stale | 바뀐 사실만 재검수. 이전 기록과 보고서는 보존 |
| 지원하지 않는 영상 | 목록에는 남기고 계측하지 않음 |
| 전문 미확보/청크 한도 | 후보 대기·미분석 위치와 영향받는 주장 보류 확인 |
| 가림 검사 실패 | 가린 의견의 재분류/요약/질문/자유 메모를 로컬 검토. 일반 분석으로 자동 전환 없음 |

후속 자료는 새 intake·검수·새 run으로 분석하고 비교:

```powershell
& $Python -X utf8 -m medic compare-runs pilot-001 pilot-002 --store $Store
& $Python -X utf8 -m pytest -q tests/test_workflow_resume.py tests/test_question_runtime.py tests/test_blinding.py tests/test_inventory_ingest.py tests/test_measurement_comparison.py
```

실행 비교는 문서 사실·근거·계측·의견의 차이다. 촬영 조건이 다르면 차이를 악화·호전으로 해석하지 않는다.
같은 두 실행의 변경 목록은 추가 항목을 새 실행 순서로, 제거 항목을 이전 실행 순서로 표시한다. 변경 목록의 재현성과 날짜 제외·철회는 `python -m pytest -q tests/test_run_comparison.py tests/test_partial_review.py`로 확인한다.
시험 기록에는 시각·코드 버전·명령·입출력 ID·증빙 경로·예상/실제·합격/실패/미검증·다음 행동을 기록한다.
합성 수학 정답·기술적 Slicer 왕복·사람 기준점·실제 OpenAI 실행·임상 정확도를 별도 행으로 기록한다.
개인 자료와 실행 산출물은 공개 저장소에 추가하지 않는다.
