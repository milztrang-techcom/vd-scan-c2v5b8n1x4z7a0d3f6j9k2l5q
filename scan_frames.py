#!/usr/bin/env python3
"""OCR every frame of a video segment (30 fps) with RapidOCR, output JSON."""
import json, sys, time
import cv2
from rapidocr_onnxruntime import RapidOCR


def main():
    video, start_s, duration_s, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first = int(round(start_s * fps))
    n = int(round(duration_s * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    ocr = RapidOCR()
    rows = []
    t0 = time.time()
    for k in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        crop = frame[int(h * 0.70):h, :]      # chỉ quét dải sub dưới, bỏ watermark/UI trên
        res, _ = ocr(crop)
        if res:
            text = " ".join(str(x[1]).strip() for x in res if str(x[1]).strip())
            if text:
                rows.append([first + k, text])
        if (k + 1) % 300 == 0:
            print(f"progress {k+1}/{n} elapsed={time.time()-t0:.1f}s rows={len(rows)}", flush=True)
    cap.release()
    json.dump(rows, open(out, "w"), ensure_ascii=False)
    print(f"DONE frames={n} rows={len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
