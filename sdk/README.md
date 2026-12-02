# Diabetic Retinopathy SDK

Python client for the educational Diabetic Retinopathy grading project. **Not a medical device; results are not diagnoses.**

The SDK reuses the project's `src/` code for model loading, preprocessing, inference and Grad-CAM, so it must be used with a checkout of the repository (or a directory with the same `src/` modules).

```bash
# From the repository root. Install PyTorch first (https://pytorch.org) for GPU support.
pip install -e ./sdk[inference]
```

```python
from diabetic_retinopathy import DRClient

client = DRClient(model_path="models/efficientnet_b0/best_model.pth")  # device="auto"
result = client.predict("retina.png")
explanation = client.explain("retina.png")
explanation.save_overlay("overlay.png")
info = client.get_model_info()
```

See the repository README for details, limitations and error handling.
