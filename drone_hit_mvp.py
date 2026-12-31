import time
import math
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ===================== 프로젝트 파라미터 설정 =====================
MODEL_PATH = "yolo11n.pt"       # 추후 드론 전용 모델(예: "drone_best.pt")로 교체
TARGET_CLASSES = [64]           # 테스트용: 67(스마트폰). 드론 단일 클래스 모델 사용 시 [0]
CONF_THRESHOLD = 0.35           # 최소 탐지 신뢰도

HITBOX_RATIO = 0.40             # 드론 바운딩 박스 대비 중심 코어 히트박스 비율 (40%)
KP = 7.5                        # 비례 게인 (클수록 빠르게 추격)
KD = 0.35                       # 미분 게인 (진동 및 오버슈트 억제)
MAX_SPEED_PX = 950.0            # 가상 모터 최대 이동 속도 (pixels/sec)

LOCK_REQUIRED_SEC = 1.0         # 격추(LOCKED) 판정에 필요한 누적 HIT 시간 (초)
DWELL_DECAY_RATE = 0.5          # 히트박스 이탈 시 초당 게이지 감소량
MAX_COAST_FRAMES = 5            # 순간 인식 실패 시 이전 위치를 유지할 최대 프레임 수
# ==================================================================


def select_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main():
    device = select_device()
    print(f"[INFO] 실행 디바이스: {device} | 모델 로딩 중: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    # macOS에서는 AVFoundation 백엔드를 지정하면 웹캠 초기화가 안정적입니다.
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("[ERROR] 카메라를 열 수 없습니다. macOS 카메라 권한을 확인하세요.")
        return

    ret, init_frame = cap.read()
    if not ret:
        print("[ERROR] 카메라 프레임을 읽지 못했습니다.")
        return

    frame_h, frame_w = init_frame.shape[:2]
    reticle_x, reticle_y = frame_w / 2.0, frame_h / 2.0
    prev_err_x, prev_err_y = 0.0, 0.0

    locked_track_id = None
    last_target_box = None  # (x1, y1, x2, y2)
    coast_count = 0
    dwell_time = 0.0
    intercept_count = 0
    prev_time = time.perf_counter()

    print("[INFO] 추적 시작 — 종료하려면 화면 창에서 'q'를 누르세요.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.perf_counter()
        dt = max(now - prev_time, 1e-3)
        prev_time = now
        fps = 1.0 / dt

        # 1. YOLO + ByteTrack 객체 탐지 및 추적
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=TARGET_CLASSES,
            conf=CONF_THRESHOLD,
            device=device,
            verbose=False,
        )

        current_box = None
        boxes = results[0].boxes

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            ids = (
                boxes.id.int().cpu().numpy()
                if boxes.id is not None
                else np.arange(len(xyxy))
            )

            # 기존 추적 중인 ID가 있으면 우선 유지, 없으면 가장 신뢰도 높은 표적 선택
            chosen_idx = None
            if locked_track_id is not None:
                matches = np.where(ids == locked_track_id)[0]
                if len(matches) > 0:
                    chosen_idx = matches[0]

            if chosen_idx is None:
                chosen_idx = int(np.argmax(confs))
                locked_track_id = int(ids[chosen_idx])

            current_box = xyxy[chosen_idx]
            last_target_box = current_box
            coast_count = 0
        elif last_target_box is not None and coast_count < MAX_COAST_FRAMES:
            # 순간 미검출 시 직전 위치 관성 유지 (COASTING)
            coast_count += 1
            current_box = last_target_box
        else:
            last_target_box = None
            locked_track_id = None

        # 2. 상태 결정 및 가상 조준점 PD 제어
        state = "SEARCH"
        is_hit = False

        if current_box is not None:
            x1, y1, x2, y2 = current_box
            w, h = x2 - x1, y2 - y1
            tx, ty = x1 + w / 2.0, y1 + h / 2.0

            err_x = tx - reticle_x
            err_y = ty - reticle_y
            d_err_x = (err_x - prev_err_x) / dt
            d_err_y = (err_y - prev_err_y) / dt

            vx = KP * err_x + KD * d_err_x
            vy = KP * err_y + KD * d_err_y

            # 최대 회전 속도 제한(Slew-rate limit) 모사
            speed = math.hypot(vx, vy)
            if speed > MAX_SPEED_PX:
                scale = MAX_SPEED_PX / speed
                vx *= scale
                vy *= scale

            reticle_x = float(np.clip(reticle_x + vx * dt, 0, frame_w))
            reticle_y = float(np.clip(reticle_y + vy * dt, 0, frame_h))
            prev_err_x, prev_err_y = err_x, err_y

            # 코어 히트박스 계산 및 HIT 판정
            core_half_w = (w * HITBOX_RATIO) / 2.0
            core_half_h = (h * HITBOX_RATIO) / 2.0

            if abs(tx - reticle_x) <= core_half_w and abs(ty - reticle_y) <= core_half_h:
                is_hit = True
                dwell_time += dt
                state = "LOCKED" if dwell_time >= LOCK_REQUIRED_SEC else "HIT"
                print(
                    f"[HIT] ID:{locked_track_id} | 오차:({err_x:.1f}, {err_y:.1f})px "
                    f"| 누적 조사:{dwell_time:.2f}s"
                )
                if dwell_time >= LOCK_REQUIRED_SEC and (dwell_time - dt) < LOCK_REQUIRED_SEC:
                    intercept_count += 1
                    print(f">>> [LOCKED] 표적 요격 판정 완료! (누적 격추: {intercept_count}) <<<")
            else:
                dwell_time = max(0.0, dwell_time - DWELL_DECAY_RATE * dt)
                state = "COASTING" if coast_count > 0 else "TRACKING"

            # 드론 전체 박스 및 코어 히트박스 시각화
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 180, 0), 2)
            cx1, cy1 = int(tx - core_half_w), int(ty - core_half_h)
            cx2, cy2 = int(tx + core_half_w), int(ty + core_half_h)
            core_color = (0, 0, 255) if is_hit else (0, 255, 255)
            cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), core_color, 2)
            cv2.putText(
                frame,
                f"ID:{locked_track_id} ({state})",
                (int(x1), max(int(y1) - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                core_color,
                2,
            )
        else:
            # 표적 상실 시 화면 중앙으로 서서히 복귀
            center_x, center_y = frame_w / 2.0, frame_h / 2.0
            reticle_x += (center_x - reticle_x) * min(3.0 * dt, 1.0)
            reticle_y += (center_y - reticle_y) * min(3.0 * dt, 1.0)
            prev_err_x, prev_err_y = 0.0, 0.0
            dwell_time = 0.0

        # 3. 가상 레이저 조준점(Reticle) 및 HUD 렌더링
        ret_color = (0, 0, 255) if is_hit else (0, 255, 0)
        rx, ry = int(reticle_x), int(reticle_y)
        cv2.circle(frame, (rx, ry), 14, ret_color, 2)
        cv2.line(frame, (rx - 24, ry), (rx + 24, ry), ret_color, 2)
        cv2.line(frame, (rx, ry - 24), (rx, ry + 24), ret_color, 2)

        if is_hit:
            banner_text = "TARGET LOCKED!" if state == "LOCKED" else "HIT!"
            cv2.putText(
                frame,
                banner_text,
                (frame_w // 2 - 110, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.3,
                (0, 0, 255),
                3,
            )

        # 좌측 상단 상태 정보 및 레이저 조사 누적 게이지 바
        cv2.putText(
            frame,
            f"FPS: {fps:.1f} | STATE: {state} | INTERCEPTS: {intercept_count}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (240, 240, 240),
            2,
        )
        bar_w = 260
        fill_ratio = min(dwell_time / LOCK_REQUIRED_SEC, 1.0)
        cv2.rectangle(frame, (20, 50), (20 + bar_w, 72), (180, 180, 180), 2)
        cv2.rectangle(
            frame,
            (20, 50),
            (20 + int(bar_w * fill_ratio), 72),
            (0, 0, 255) if fill_ratio >= 1.0 else (0, 200, 255),
            -1,
        )

        cv2.imshow("MacVision C-UAS Phase 1 MVP", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
