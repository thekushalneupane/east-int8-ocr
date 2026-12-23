import cv2
import gradio as gr
from pipeline import (load_models, predict_letterbox, predict_tiled,
                      reading_order, read_line, fix_bullets)

models = load_models()


def read_text(image, model_name, tiled, left_pad):
    if image is None:
        return None, ""
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    predict = predict_tiled if tiled else predict_letterbox
    lines = reading_order(predict(models[model_name], bgr))

    shown = image.copy()
    for line in lines:
        for x, y, w, h in line:
            cv2.rectangle(shown, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 1)

    # trick: add an invisible zero-width "box" at the left so the crop starts further left
    padded = [[[max(0, min(b[0] for b in l) - left_pad), l[0][1], 1, l[0][3]]] + l for l in lines]
    text = "\n".join(fix_bullets(read_line(bgr, l)) for l in padded)
    return shown, text


demo = gr.Interface(
    fn=read_text,
    inputs=[gr.Image(type="numpy", image_mode="RGB", label="Screenshot"),
            gr.Dropdown(["int8", "float"], value="int8", label="Detector"),
            gr.Checkbox(value=True, label="Tile large images (better for small text, slower)"),
            gr.Slider(0, 120, value=0, step=10, label="Extra left margin on each line (px)")],
    outputs=[gr.Image(label="Detected boxes"),
             gr.Textbox(label="Recognized text", lines=12)],
    title="Screenshot text reader (EAST + Tesseract)",
)

if __name__ == "__main__":
    demo.launch()