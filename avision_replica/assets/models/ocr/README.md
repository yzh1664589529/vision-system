# Optional Latin OCR Model

- File: `latin_PP-OCRv5_rec_mobile.onnx`
- Source project: RapidAI/RapidOCR, model catalog `python/rapidocr/default_models.yaml`.
- Catalog model: `latin_PP-OCRv5_rec_mobile`, ONNX, release `v3.10.0`.
- Downloaded 2026-11-25 from the catalog's published URL:
  `https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile.onnx`
- Verified SHA-256 against the catalog:
  `b20bd37c168a570f583afbc8cd7925603890efbcdc000a59e22c269d160b5f5a`
- Size: 7,904,513 bytes.
- Source-project license files are included as `LICENSE-RapidOCR.txt` and `LICENSE-PaddleOCR.txt`.

The existing RapidOCR ONNX runtime reads this model's embedded character list.
Only the recognition model changes; detection and angle classification retain
the installed models. Existing recipes default to the original Chinese/English
recognizer. No runtime download or expected-text correction is performed.

The optional model improves supported Latin characters, but cannot guarantee
recovery of strokes or accent marks lost in a low-resolution camera frame.
