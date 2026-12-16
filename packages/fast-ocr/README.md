# Fast OCR

Process image files and PDFs on Apple Silicon. Run `fast-ocr run document.pdf --backend apple-vision --json` for local recognition with Apple Vision. The automatic mode can escalate pages to a vision model and may need a model download.

Set `FAST_OCR_OVIS3_MODEL_DIR` to a complete local OvisOCR3 snapshot, or supply an existing alternative through `FAST_OCR_OVIS3_X4V_MODEL_DIR`. Verify model files before use. See `fast-ocr run --help` for page controls, packet detection, and output options.

See the [MIT license](LICENSE) for the package source.
