# EAST int8 Quantization Benchmark + OCR Pipeline

Does int8 quantization hurt a text detector, and does it matter once the detected text is actually read? This project compares the float and int8 TFLite versions of the **EAST** text detector, first on its own (size, speed, box accuracy), then as the first stage of a small OCR pipeline with Tesseract, and finally wraps the pipeline in a small Gradio web app.

OCR has two stages: **detection** finds *where* the text is (word boxes), and **recognition** reads *what* it says. EAST is the detector, and Tesseract is the recognizer.

## Summary

- **Part 1 (detection):** int8 cut the model size by about half with no measurable accuracy loss on this test set, and gave no speedup on a Colab CPU.
- **Part 2 (OCR):** the float and int8 detectors produced almost the same text when read by the same recognizer. The pipeline beat reading the raw image on chat text but lost to it on code.
- **Web app:** upload a screenshot, pick float or int8, and get the detected boxes and the recognized text. Tiling large images fixed missed small text in informal testing.

## Part 1: float vs int8 detection

| | Float | Int8 |
| --- | --- | --- |
| File size | 48.1 MB | 25.0 MB (about 48% smaller) |
| Median time per image (Colab CPU) | 272.5 ms | 280.8 ms |
| Mean best IoU of int8 boxes vs float boxes | n/a | 0.813 |

Accuracy against hand labels: 4 screenshots (code, receipt, chat, terminal) with 194 hand-labeled word boxes. Predictions are matched one-to-one to labels by IoU.

| Preprocessing | IoU threshold | Model | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Stretched to 320x320 | 0.5 | float | 0.63 | 0.54 | 0.58 |
| Stretched to 320x320 | 0.5 | int8 | 0.66 | 0.54 | 0.59 |
| Stretched to 320x320 | 0.3 | float | 0.84 | 0.71 | 0.77 |
| Stretched to 320x320 | 0.3 | int8 | 0.86 | 0.70 | 0.77 |
| Letterboxed | 0.5 | float | 0.67 | 0.55 | 0.60 |
| Letterboxed | 0.5 | int8 | 0.68 | 0.57 | 0.62 |
| Letterboxed | 0.3 | float | 0.88 | 0.72 | 0.79 |
| Letterboxed | 0.3 | int8 | 0.87 | 0.73 | 0.80 |

**Findings**

- Float and int8 differ by 0.01 to 0.03 F1 in every setting. On a sample this small, that is noise, not an advantage for either model.
- Letterboxing (resizing without distortion and padding) helped slightly. Relaxing the IoU threshold from 0.5 to 0.3 helped much more (about +0.19 F1), which means many misses were near-miss boxes, not missed words.
- Both models struggle with small, thin text. On the receipt image, recall stays around 0.3, which is a limit of the 320x320 input.

## Part 2: detection + OCR pipeline

Pipeline: image, then EAST (float or int8), then word boxes, grouped into lines, each line cropped and read by Tesseract.

The pipeline is one function, `ocr_image`, in the notebook (section "The final pipeline (one function)") and in `pipeline.py`:

```python
text = ocr_image(interp, img)   # interp = float or int8 EAST model, img = image read with cv2
```

It runs the detector, groups the boxes into lines, crops each line, and reads it with Tesseract. The defaults are 16 px horizontal and 4 px vertical crop padding.

Two design findings:

- Reading **single-word crops** worked poorly, because the word boxes are a few pixels off and often cut letters, which produced fragments. Reading **each line as one crop** worked much better.
- Padding the line crops vertically made results much worse, because the crops then included neighboring lines. Horizontal padding only (4 to 16 pixels) changed little.

Scored by character error rate (CER, lower is better) against hand-typed transcripts:

| Image | Float detector | Int8 detector | Whole image, no detector |
| --- | --- | --- | --- |
| s05 (chat text) | 0.033 | 0.026 | 0.096 |
| s01 (code) | 0.092 | 0.080 | 0.044 |

The CER table above was measured with 4 px horizontal crop padding. The function's default is now 16 px, which scored slightly lower (s05: 0.026/0.026; s01: 0.088/0.063, float/int8), but the change is not consistent across padding values and is within noise on this sample.

**Findings**

- Float and int8 detectors give almost the same text, so quantizing the detector did not measurably hurt recognition.
- The pipeline helped on chat text (about 3x lower CER than the raw image) but did worse than the raw image on code. The whole-image run got no cleanup (no inversion or upscaling), so part of the chat gain comes from the crop preprocessing, not only the detector.
- Some characters at the start and end of code lines were lost (for example `ml` and `{}`), and Tesseract made case and quote errors (`Optional` vs `optional`).

## Web app

`app.py` is a small [Gradio](https://www.gradio.app/) app on top of `pipeline.py`. You upload a screenshot and get the detected boxes drawn on the image plus the recognized text.

Options in the app:

- **Detector:** int8 or float EAST.
- **Tile large images:** splits big screenshots into overlapping 320x320 tiles, so small text is not shrunk below what the detector can see. It is slower, because each tile is a separate model run.
- **Extra left margin:** widens each line's crop to the left, which can recover short tokens at the start of a line that the detector missed.

The app also applies a small rule-based fix that turns misread bullets at the start of a line (`e`, `|`, `.`, `-`, and similar) into `•`.

**What I observed while trying it on a few screenshots** (informal, not scored with CER):

- Wide screenshots with small text lost whole lines without tiling. With tiling on, boxes covered every word on the test screenshots and the text was nearly correct.
- Very short tokens at the start of code lines (`H, W`, `x1`, `if`) are still often missed by the detector.
- Tesseract misreads bullets, and a slashed or dotted zero can come out as `@`.
- The bullet fix is a heuristic. It can wrongly turn a real line that starts with `-` or `|` followed by a capital letter into a bullet.

## Method

1. **Models:** EAST in TFLite, float and full-integer int8 versions, 320x320 input. TODO: add model source and license.
2. **Agreement check:** both models run on the same screenshot, and each float box is matched to its best int8 box by IoU.
3. **Speed and size:** 50 timed `invoke()` calls after 5 warmup runs on a Colab CPU. File size from disk.
4. **Detection ground truth:** boxes drawn by hand in [LabelMe](https://github.com/wkentaro/labelme), one box per space-separated chunk:
   - Punctuation stays attached to its word.
   - A lone symbol (`#`, `=`, `|`, bullet) is merged into the neighboring word's box.
   - Words less than half visible at an image edge are skipped.
   - Graphics (barcode, dashed lines) are not boxed.
5. **Detection scoring:** boxes are mapped back to the original image size and matched one-to-one to labels by best IoU, then precision, recall and F1 are computed.
6. **OCR:** boxes are grouped into lines by vertical position, sorted left to right, and each line is cropped, inverted if the background is dark, enlarged 3x, and read by Tesseract (single-line mode).
7. **OCR ground truth:** transcripts typed by hand from the screenshots (`data/s01.txt`, `data/s05.txt`). Text cut off by the image edge is transcribed as visible.
8. **OCR scoring:** CER = (substitutions + deletions + insertions) / characters in the true text. All dash characters count as equal, and line breaks and extra spaces are ignored.

## Limitations

- Small test set: 4 images (194 boxes) for detection and 2 transcripts for OCR, labeled by one person.
- Timing is from a shared Colab CPU. Int8 often speeds up on hardware with integer acceleration (phone NPUs, DSPs), which was not tested here.
- Scores depend on my labeling and transcription choices.
- The Part 2 pipeline was tuned on the same two images it was scored on, so the numbers show a pattern, not a general result.
- Tiling, the left-margin option and the bullet fix in the app were checked by eye on a few screenshots, not measured, and tiling makes large images slower.
- Detection only finds text above a score threshold, and Tesseract is not built for tiny monospace code, so code screenshots remain the weakest case.

## Repository contents

- `benchmark.ipynb`: the full notebook (Part 1 benchmark, Part 2 OCR pipeline)
- `pipeline.py`: the standalone pipeline (model loading, detection, tiling, line grouping, OCR)
- `app.py`: the Gradio web app
- `requirements.txt`: Python packages for the app
- `data/`: the screenshots, their LabelMe `.json` label files, and the `.txt` transcripts

The `.tflite` model files are not included in this repository.

## Reproduce

1. Install the Tesseract program (Windows: `winget install --id tesseract-ocr.tesseract -e`). `pipeline.py` looks for it at `C:\Program Files\Tesseract-OCR\tesseract.exe`; on other systems, make sure `tesseract` is on your PATH.
2. TODO: add the download steps or link for the two `.tflite` model files. Place them next to the scripts as `east_float_320.tflite` and `east_model_int8.tflite`.
3. Create a virtual environment and install the packages:

   ```
   pip install -r requirements.txt
   ```

4. Run the app, then open the local address it prints (usually `http://127.0.0.1:7860`):

   ```
   python app.py
