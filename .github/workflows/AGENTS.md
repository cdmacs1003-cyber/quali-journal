# Council 검사와 배포 차단

- `main` 대상 PR에서는 공개 목록 `tools/council_quality/checks.json`의 모든 항목을 실행한다. 등록된 검사 ID와 입력, 기대값을 이전 판본과 대조한다. 기존 항목을 삭제하거나 건너뛰어 통과시키지 않는다.
- `ci-test-admin.yml`에서 F13 피드백 판정과 Council 연동을 시험한다. `selftest.py`로 재현, 등록, 수정, 재발을 확인한다.
- `council-proof.yml`은 임시 PR 환경에서 정상판과 결함판을 분리한다. 운영 권한을 사용하지 않는다. 정상판만 배포 진입과 후속 작업을 통과해야 한다.

| 시험 입력 | 실제 종료값 | 필수 판정 | 배포 진입 |
|---|---|---|---|
| 정상판 | 0 | 모든 검사 실행 및 기대값 일치 | 허용 |
| F13 정책 오류 재발 | 3 | FAIL 및 `F13-policy-replay` 실패 | 차단 |
| 검사 실행 누락 | 2 | HOLD 및 `COVERAGE_LOST` | 차단 |
| 검사 등록 삭제 | 2 | HOLD 및 `INCOMPLETE_CHECKS` | 차단 |

고의로 넣은 오류가 예상과 다른 원인으로 실패하거나 검사 결과가 없으면 PR 검증도 실패해야 한다.

`ci-deploy-prod.yml`은 결함을 주입하지 않고 `council-gate.yml`을 호출한다. 검사 종료값이 0이고 판정이 PASS일 때만 진입을 허용한다. 배포 작업은 공통 검사가 성공하고 `admitted`가 `true`일 때만 실행할 수 있다. PR 시험은 운영 배포를 실행하지 않는다.
