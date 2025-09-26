Oxford Flowers 102 - Training

Requirements
- Python 3.9+
- GPU recommended (CUDA), but CPU works slowly

Install
```bash
pip install -r requirements.txt
```

Dataset layout
```
flower_data/
  train/  # 102 class folders, images inside
  valid/  # 102 class folders, images inside
  test/   # images for inference (no labels)
  cat_to_name.json  # id -> class name
```

Train
```bash
python train_flowers.py --data_dir ./flower_data --output_dir ./outputs --model_name resnet50 --epochs 25 --batch_size 32
```

Tips
- Increase `--epochs` to 50+ for higher accuracy if you have time/GPU
- Try `--model_name efficientnet_b0` for a lighter model
- Regularization: label smoothing, mixup/cutmix (tune alphas)
- Use `--no_amp` if mixed precision causes issues on your setup

API (FastAPI)
```bash
uvicorn app.main:app --reload --port 8000
```

Predict via cURL
```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@flower_data/test/image_00005.jpg"
```

