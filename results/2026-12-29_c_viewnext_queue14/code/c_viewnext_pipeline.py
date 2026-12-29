#!/usr/bin/env python3
"""C안 큐 14번 ViewNeXt 카메라 가지 판정 기록.

2026-12-29 17:38 KST Lee가 외부 코드 처리를 승인해 라이선스와 입력 자리를
확인했다. 결과는 실행 불가다:
1) ViewNeXt 코드·어댑터는 Apache-2.0이지만 본체 MiniMax-H3 Community
   License 적용 지역이 유럽연합·영국·대한민국·미국을 제외해 국내 서버
   실행이 라이선스 범위 밖이다.
2) 입력은 왜곡 없는 핀홀 사진과 K·c2w·캡션이며 어안·깊이 입력 자리가 없다.
3) 추론 피크 GPU 메모리 약 74GiB로 메인 8GB 실행이 불가능하다.
재개 조건: MiniMax 별도 라이선스 또는 한국 제외 없는 본체 교체 공개.
기준선 cam1920 대표15 SSIM 0.4898 유지.
"""
import json
import os
import time

HOME = os.path.expanduser("~/carla-work")
STATUS = os.path.join(HOME, "c-viewnext-status.json")


def main():
    st = {
        "state": "blocked_license_excluded_territory_kr",
        "item": 14,
        "name": "ViewNeXt 카메라 가지 (MiniMax-H3 본체 동결, LoRA+카메라 가지)",
        "checked_at": time.strftime("%F %T KST"),
        "lee_external_code_approval": "2026-12-29 17:38 KST",
        "blockers": [
            "MiniMax-H3 Community License 제외 지역에 대한민국 포함",
            "어안·깊이 조건 입력 자리 없음 (왜곡 없는 핀홀 사진+K+c2w+캡션)",
            "추론 피크 GPU 메모리 약 74GiB, 메인 8GB 실행 불가",
        ],
        "adapter_license": "Apache-2.0",
        "baseline_cam1920_rep15_ssim": 0.4898,
        "reopen_condition": "MiniMax 별도 라이선스 또는 한국 제외 없는 본체 교체 공개, 서브 서버 실행 전제",
    }
    tmp = STATUS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATUS)
    print(time.strftime("%F %T"), "ViewNeXt blocked_license_excluded_territory_kr", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
