# Multi-Modal Image & Text Classification

Seven-class, multi-label object classification from photos and their captions.

- **Research:** compares an image-only EfficientNetB0, a caption-only BiGRU on Word2Vec embeddings, and their two-stage fusion for seven-class multi-label classification (bicycle, bird, bus, cat, dog, horse, motorcycle).
- **Dataset:** MS COCO 2017 subset with 3,000 official train images and 750 official validation images.
- **Results on the 750 held-out images:** fusion macro F1 0.858 and mAP 0.931; text-only 0.856; image-only 0.750. With class words removed from the captions, fusion keeps 0.728 while text-only drops to 0.524.
- **Demo:** `live/` runs the trained models in the browser with ONNX Runtime Web, with no server. The model files are in `live/model/`.
- **Source and report:** https://github.com/dnagaraju271/multimodal-image-text-classification
