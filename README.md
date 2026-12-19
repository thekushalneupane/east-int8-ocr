# EAST int8 Quantization Benchmark

Does int8 quantization hurt a text detector? This project compares the float and int8 TFLite versions of the **EAST** text detector on model size, CPU speed, and accuracy against hand-labeled screenshots.

EAST is the **detection** stage of an OCR pipeline: it finds *where* text is (word boxes), and a separate recognition model then reads *what* it says. This benchmark covers detection only. Text recognition is not evaluated.

## Summary

Int8 quantization cut the model size by about half with no measurable accuracy loss on this test set, and gave no speedup on a Colab CPU.

| | Float | Int8 |
| --- | --- | --- |
| File size | 48.1 MB | 25.0 MB (about 48% smaller) |
| Median time per image (Colab CPU) | 272.5 ms | 280.8 ms |
| Mean best IoU of int8 boxes vs float boxes | n/a | 0.813 |

## Accuracy against hand labels

4 screenshots (code, receipt, chat, terminal) with 194 hand-labeled word boxes. Predictions are matched one-to-one to labels by IoU. Precision, recall and F1 are computed over all images.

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

**Takeaways**

- Float and int8 differ by 0.01 to 0.03 F1 in every setting. On a sample this small, that is noise, not an advantage for either model.
- Letterboxing (resizing without distortion and padding) helped slightly. Relaxing the IoU threshold from 0.5 to 0.3 helped much more (about +0.19 F1), which means many misses were near-miss boxes, not missed words.
- Both models struggle with small, thin text. On the receipt image, recall stays around 0.3, which is a limit of the 320x320 input.

## Method

1. **Models:** EAST in TFLite, float and full-integer int8 versions, 320x320 input. TODO: add model source and license.
2. **Agreement check:** both models run on the same screenshot. Outputs are decoded into boxes, and each float box is matched to its best int8 box by IoU.
3. **Speed and size:** 50 timed `invoke()` calls after 5 warmup runs, on a Colab CPU. File size from disk.
4. **Ground truth:** boxes drawn by hand in [LabelMe](https://github.com/wkentaro/labelme), one box per space-separated chunk, with these rules:
   - Punctuation stays attached to its word.
   - A lone symbol (`#`, `=`, `|`, bullet) is merged into the neighboring word's box.
   - Words less than half visible at an image edge are skipped.
   - Graphics (barcode, dashed lines) are not boxed.
5. **Scoring:** decoded boxes are mapped back to the original image size and matched one-to-one to labels by best IoU. TP, FP and FN are counted, then precision, recall and F1.

## Limitations

- Small test set: 4 images, 194 boxes, labeled by one person.
- Detection only. Recognition accuracy is not measured.
- Timing is from a shared Colab CPU. Int8 often speeds up on hardware with integer acceleration (phone NPUs, DSPs), which was not tested here.
- Scores are against my labeling choices, so absolute numbers depend on them.

## Repository contents

- `benchmark.ipynb`: the full notebook (model loading, decoding, benchmark, scoring)
- `data/`: the 4 screenshots and their LabelMe `.json` label files

## Reproduce

1. Open `benchmark.ipynb` in Google Colab.
2. TODO: add the download steps or link for the two `.tflite` model files, and place them in the working directory.
3. Upload the files from `data/` and run the cells in order.

## Possible next steps

- Add 20 to 30 more labeled images to shrink the noise.
- Tile tall or dense images, so small text is bigger at the model's input size.
- Test on mobile hardware.
- Add a recognition model to evaluate end-to-end OCR.
