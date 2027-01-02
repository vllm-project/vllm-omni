# SenseNova-Vision

Use the [A100 recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SenseNova/SenseNovaVision.md)
for setup, image understanding, generation, editing and online serving.
The examples below use the Python API for tasks that need specific prompt
formats or return structured data.

## Offline requests

Use the following setup once in a Python file, then place the desired task
snippet inside `main`. Run from the repository root. Use the default two-stage
profile below, or change the filename to `sensenova_vision_single_stage.yaml`
for local decoding in the diffusion worker.

```python
from PIL import Image
from vllm_omni import Omni
from vllm_omni.model_executor.models.sensenova_vision import decoders
from vllm_omni.model_executor.models.sensenova_vision.prompt_utils import build_prompt
from vllm_omni.model_extras.sensenova_vision import build_sampling_params, extract_text


def main(engine):
    def run(task, prompt, images, **options):
        request = build_prompt(task, prompt, images)
        params = build_sampling_params(engine.default_sampling_params_list, task, **options)
        return list(engine.generate(prompts=[request], sampling_params_list=params))[-1]

    photo = Image.open("photo.jpg").convert("RGB")
    # Insert one or more snippets here.


if __name__ == "__main__":
    engine = Omni(
        model="RzZ/SenseNova-Vision-7B-MoT",
        deploy_config="vllm_omni/deploy/sensenova_vision.yaml",
    )
    try:
        main(engine)
    finally:
        engine.close()
```

`build_prompt` binds the images in order and adds the checkpoint's control
tokens. Pass ordinary prompt text. `build_sampling_params` copies the engine
defaults for each request. It accepts `seed`, `steps` and model options such as
`max_think_tokens` and `cfg_text_scale`.

## Dense prediction

Use `img2dense` for a single image. The instruction selects the prediction.
Each decoder returns a NumPy array.

```python
depth = run("img2dense", "Estimate relative depth with closer objects brighter.", [photo])
depth_map = decoders.decode_depth(depth.images[0])

normal = run("img2dense", "Generate an RGB normal map with X, Y, Z surface directions.", [photo])
normals = decoders.decode_normal(normal.images[0])

mask = run("img2dense", "Return a binary segmentation mask for <p>person</p>.", [photo])
labels = decoders.decode_segmentation(mask.images[0])
```

## Grounded segmentation

`mixed` generates a caption before drawing the corresponding color mask.
Keep the caption and the RGB image from the same request together. Each
`<color>` entry in the caption identifies a region.

```python
result = run("mixed", "Please briefly describe the contents of the image. Please respond "
             "with interleaved segmentation masks for the corresponding parts of the answer.", [photo])
print(extract_text(result))
result.images[0].save("regions.png")
```

## Detection and OCR

Both tasks return text. `parse_bbox` extracts bounding boxes. Keep the original
OCR response for the recognized words. OCR allows up to 20,000 generated
tokens by default, subject to the available context.

```python
result = run("dense_detection", "Detect all instances of <p>person</p> in <bbox> format.", [photo])
print(decoders.parse_bbox(extract_text(result)))
ocr = run("dense_OCR", "Recognize every word and report its <bbox> and text.", [photo])
print(extract_text(ocr))
```

## Multi-view geometry

Use at least two views of one scene. The first image defines the reference
frame. Preserve the same ordering throughout. For these snippets replace the
`photo` assignment with the following line.

```python
views = [Image.open(path).convert("RGB") for path in ("first.jpg", "second.jpg")]
```

### Camera pose

`multi-img2text` enables camera pose processing. The parser returns rotations
and translations, or `None` if the generated records cannot be parsed.

```python
pose_prompt = (
    "With the first frame as the reference frame, output the relative pose of all "
    "subsequent frames (excluding the first frame) with respect to the first frame, "
    "following the input order and adhering to the strict format below:Rotation: "
    "Represented by a quaternion in the format <quat>[x,y,z,w], enclosed in <quat> "
    "tags;Translation: Represented by a unit vector (direction) in the format "
    "<offset>[x,y,z], enclosed in <offset> tags (the vector has no absolute physical "
    "meaning, only directional information);Scale: Represented by a numerical value in "
    "the format <scale>value</scale> tags, where the value denotes the magnitude of "
    "translation (corresponding to the length of the translation unit vector);Enclose "
    "the result of each frame in <frame> tags, with no extra characters, spaces, or "
    "line breaks outside the tags."
)
result = run("multi-img2text", pose_prompt, views)
print(decoders.parse_camera_pose(extract_text(result)))
```

### 3D reconstruction

`recon3d` selects raw tensor output. Decode each view before saving or displaying
it. Each point map has shape `(height, width, 3)` in the first camera's frame.
Both pipelines use the last view's resized height and width for every point
map, matching the reference implementation. If you need pixel-wise alignment
with each input, use views that resize to the same dimensions.

```python
result = run("recon3d", "Reconstruct a scene from multiple input images and output one dense "
             "3D coordinate map per view, all aligned to the first camera's perspective.", views)
points = [decoders.decode_point_map(raw) for raw in result.images]
print([p.shape for p in points])
```

## Thinking and serving

For offline thinking, pass `think-text2text`, `think-text2img` or `think-img2img`
to both helpers. Use an empty image list for text-only inputs. Set
`max_think_tokens` to limit intermediate generation. Changing the deployment
profile alone does not select a thinking task.

For HTTP requests with vLLM-Omni installed on the client, `build_chat_request`
accepts ordered image URLs or data URIs and returns the JSON body for
`POST /v1/chat/completions`. For example, to request an edit with the JPEG
encoded as `jpeg` in the recipe, use the following code.

```python
from vllm_omni.model_extras.sensenova_vision import build_chat_request

body = build_chat_request("img2img", "Turn this into a watercolor.", [f"data:image/jpeg;base64,{jpeg}"])
```

The other chat tasks are `text2text`, `img2text`, `text2img`, `img2dense`,
`dense_detection`, `dense_OCR`, `multi-img2text` and `mixed`. Online `mixed`
returns the segmentation image. Use offline inference for the intermediate
caption, raw point maps and thinking variants.
