# Evaluation

`MARIOEval_generate.py` samples from Stable Diffusion, ControlNet and DeepFloyd using upstream Diffusers in a separate environment. The [original evaluation requirements](https://github.com/microsoft/unilm/blob/ffe664034755ad65fdc2942f78caaf4635ce5ac2/textdiffuser/eval/requirements.txt) are preserved for reproducibility. They include dependencies with known vulnerabilities and are no longer maintained for new installations.

Once the generation is complete, evaluation of FID and CLIPScore can be performed using the ```MARIOEval_evaluate.py``` file. For OCR metrics, please install [MaskTextSpotterV3](https://github.com/MhLiao/MaskTextSpotterV3) to obtain the OCR result of each image and refer to ```ocr_eval.py``` for evaluation. It should be noted that the output image of DeepFloyd contains a watermark "IF" at the right-bottom corner, which needs to be masked before performing OCR.

```python
if method is 'deepfloyd':
    image[-64:, -64:] = 0 # remove watermark, the input image is resized to 512x512
```
