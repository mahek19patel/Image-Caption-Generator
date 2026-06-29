<p align="center">
  <img src="https://img.shields.io/badge/Deep%20Learning-Image%20Captioning-blueviolet?style=for-the-badge&logo=tensorflow" alt="Project Badge"/>
  <img src="https://img.shields.io/badge/Model-VGG16%20%2B%20LSTM-orange?style=for-the-badge&logo=keras" alt="Model Badge"/>
  <img src="https://img.shields.io/badge/CNN-VGG16-ff6f61?style=for-the-badge&logo=opencv" alt="CNN Badge"/>
  <img src="https://img.shields.io/badge/Dataset-Flickr8k-green?style=for-the-badge" alt="Dataset Badge"/>
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python" alt="Python Badge"/>
</p>

# 🖼️ Image Caption Generator

> **Automatically generate natural language descriptions for images using a deep learning encoder-decoder architecture that combines the power of CNNs and LSTMs.**

This project implements an **image captioning system** that takes an image as input and produces a human-readable caption describing its content. It leverages **VGG16** as a visual feature extractor and an **LSTM-based language model** to generate captions word by word.

---

## 📑 Table of Contents

- [✨ Key Features](#-key-features)
- [🏗️ System Architecture](#️-system-architecture)
- [📊 Pipeline Overview](#-pipeline-overview)
- [🔧 Tech Stack](#-tech-stack)
- [📦 Dataset](#-dataset)
- [🧠 Model Details](#-model-details)
- [📈 Training & Evaluation](#-training--evaluation)
- [🚀 Getting Started](#-getting-started)
- [💡 Usage](#-usage)
- [📂 Project Structure](#-project-structure)
- [🔮 Future Improvements](#-future-improvements)
- [📜 License](#-license)
- [🙏 Acknowledgments](#-acknowledgments)

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🧠 **Encoder-Decoder Architecture** | VGG16 CNN encoder + LSTM decoder for image-to-text generation |
| 📸 **Transfer Learning** | Uses pretrained VGG16 weights from ImageNet for robust feature extraction |
| 📝 **Natural Language Captions** | Generates human-readable, contextually relevant image descriptions |
| 📊 **BLEU Score Evaluation** | Quantitative evaluation using BLEU-1 and BLEU-2 metrics |
| 🔄 **Batch Data Generator** | Memory-efficient training with custom data generators |
| 🎯 **Greedy Search Decoding** | Word-by-word caption generation with greedy strategy |

---

## 🏗️ System Architecture

The model follows a **merge architecture** where visual features and textual features are processed independently and then combined for prediction.

```mermaid
graph TB
    subgraph ENCODER["🔵 ENCODER (Visual Pipeline)"]
        A["🖼️ Input Image<br/>(224 × 224 × 3)"] --> B["VGG16<br/>(Pretrained on ImageNet)"]
        B --> C["FC2 Layer Output<br/>(4096-dim vector)"]
        C --> D["Dropout (0.4)"]
        D --> E["Dense (256, ReLU)<br/>Image Embedding"]
    end

    subgraph DECODER["🟢 DECODER (Language Pipeline)"]
        F["📝 Caption Sequence<br/>(Tokenized Words)"] --> G["Embedding Layer<br/>(vocab_size → 256)"]
        G --> H["Dropout (0.4)"]
        H --> I["LSTM (256 units)<br/>Sequence Encoding"]
    end

    subgraph MERGE["🟠 MERGE & PREDICT"]
        E --> J["Element-wise Add"]
        I --> J
        J --> K["Dense (256, ReLU)"]
        K --> L["Dense (vocab_size, Softmax)"]
        L --> M["🔤 Next Word Prediction"]
    end

    style ENCODER fill:#1a1a2e,stroke:#e94560,stroke-width:2px,color:#fff
    style DECODER fill:#1a1a2e,stroke:#0f3460,stroke-width:2px,color:#fff
    style MERGE fill:#1a1a2e,stroke:#e6b31e,stroke-width:2px,color:#fff
```

### Architecture Highlights

- **Image Encoder**: The VGG16 network (minus the final classification layer) extracts a **4096-dimensional** feature vector from each image. These features are then projected to a 256-dim space.
- **Text Decoder**: Partial captions are embedded into 256-dim vectors and processed through an LSTM to capture sequential dependencies.
- **Merge Layer**: Image and text representations are **element-wise added** (not concatenated), keeping the parameter count efficient.
- **Output**: A softmax layer over the entire vocabulary produces the probability distribution for the next word.

---

## 📊 Pipeline Overview

The complete pipeline from raw data to generated captions flows through these stages:

```mermaid
flowchart LR
    subgraph DATA["📁 Data Preparation"]
        A1["Download<br/>Flickr8k Dataset"] --> A2["Load & Parse<br/>captions.txt"]
        A2 --> A3["Clean & Preprocess<br/>Captions"]
        A3 --> A4["Add startseq/<br/>endseq Tokens"]
    end

    subgraph FEATURES["🔍 Feature Extraction"]
        B1["Load VGG16<br/>(ImageNet Weights)"] --> B2["Remove Last<br/>Classification Layer"]
        B2 --> B3["Extract Features<br/>for 8,091 Images"]
        B3 --> B4["Save to<br/>features.pkl"]
    end

    subgraph TRAINING["🏋️ Model Training"]
        C1["Tokenize<br/>All Captions"] --> C2["Create Data<br/>Generator"]
        C2 --> C3["Build Encoder-<br/>Decoder Model"]
        C3 --> C4["Train for<br/>20 Epochs"]
        C4 --> C5["Save Best<br/>Model Weights"]
    end

    subgraph INFERENCE["🎯 Inference"]
        D1["Load Image &<br/>Extract Features"] --> D2["Start with<br/>'startseq'"]
        D2 --> D3["Predict Next<br/>Word"]
        D3 --> D4{"Word ==<br/>'endseq'?"}
        D4 -->|No| D3
        D4 -->|Yes| D5["📄 Output<br/>Caption"]
    end

    DATA --> FEATURES --> TRAINING --> INFERENCE

    style DATA fill:#16213e,stroke:#0f3460,stroke-width:2px,color:#fff
    style FEATURES fill:#16213e,stroke:#e94560,stroke-width:2px,color:#fff
    style TRAINING fill:#16213e,stroke:#e6b31e,stroke-width:2px,color:#fff
    style INFERENCE fill:#16213e,stroke:#53d769,stroke-width:2px,color:#fff
```

---

## 🔧 Tech Stack

| Technology | Purpose |
|---|---|
| **TensorFlow / Keras** | Deep learning framework for model building & training |
| **VGG16** | Pretrained CNN for image feature extraction |
| **LSTM** | Recurrent neural network for sequence modeling |
| **NumPy** | Numerical computation and array manipulation |
| **Pillow (PIL)** | Image loading and processing |
| **Matplotlib** | Visualization of images and results |
| **tqdm** | Progress bars for long-running operations |
| **NLTK** | BLEU score computation for evaluation |
| **Pickle** | Serialization of extracted features |
| **Google Colab** | Cloud-based training environment with GPU support |

---

## 📦 Dataset

This project uses the **[Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k)** dataset, a widely-used benchmark for image captioning tasks.

| Property | Value |
|---|---|
| **Total Images** | 8,091 |
| **Captions per Image** | 5 |
| **Total Captions** | 40,455 |
| **Vocabulary Size** | 8,485 unique words |
| **Max Caption Length** | 35 words |
| **Training Set** | 90% (~7,282 images) |
| **Test Set** | 10% (~809 images) |
| **Image Size** | Resized to 224 × 224 × 3 |

### Caption Preprocessing Pipeline

```mermaid
flowchart TD
    A["Raw Caption:<br/>'A child in a pink dress is climbing<br/>up a set of stairs in an entry way .'"] 
    --> B["Lowercase"]
    B --> C["Remove special characters<br/>& single-letter words"]
    C --> D["Add sequence tokens"]
    D --> E["Processed Caption:<br/>'startseq child in pink dress is climbing<br/>up set of stairs in an entry way endseq'"]
    
    style A fill:#2d2d2d,stroke:#e94560,stroke-width:2px,color:#fff
    style E fill:#2d2d2d,stroke:#53d769,stroke-width:2px,color:#fff
```

---

## 🧠 Model Details

### Caption Generation Process (Inference)

At inference time, the model generates captions **one word at a time** using greedy search:

```mermaid
sequenceDiagram
    participant User as 🧑 User
    participant VGG as 🔵 VGG16 Encoder
    participant Model as 🟠 Caption Model
    participant Output as 📄 Output

    User->>VGG: Provide input image
    VGG->>Model: Extract 4096-dim feature vector
    
    Note over Model: Initialize with "startseq"
    
    loop Until "endseq" or max_length
        Model->>Model: Embed partial caption
        Model->>Model: LSTM processes sequence
        Model->>Model: Merge image + text features
        Model->>Model: Predict next word (argmax)
        Model->>Model: Append predicted word to caption
    end
    
    Model->>Output: Return complete caption
    Output->>User: Display: "startseq man wearing red jacket<br/>and blue jacket is displaying<br/>paintings in the snow endseq"
```

### Model Summary

```
┌─────────────────────────┬──────────────────┬──────────────┐
│ Layer                   │ Output Shape     │ Parameters   │
├─────────────────────────┼──────────────────┼──────────────┤
│ Image Input             │ (None, 4096)     │ 0            │
│ Dropout (0.4)           │ (None, 4096)     │ 0            │
│ Dense (ReLU)            │ (None, 256)      │ 1,048,832    │
├─────────────────────────┼──────────────────┼──────────────┤
│ Text Input              │ (None, 35)       │ 0            │
│ Embedding               │ (None, 35, 256)  │ 2,172,160    │
│ Dropout (0.4)           │ (None, 35, 256)  │ 0            │
│ LSTM                    │ (None, 256)      │ 525,312      │
├─────────────────────────┼──────────────────┼──────────────┤
│ Add (Merge)             │ (None, 256)      │ 0            │
│ Dense (ReLU)            │ (None, 256)      │ 65,792       │
│ Dense (Softmax)         │ (None, 8485)     │ 2,180,645    │
├─────────────────────────┼──────────────────┼──────────────┤
│ **Total Parameters**    │                  │ **5,992,741**│
└─────────────────────────┴──────────────────┴──────────────┘
```

---

## 📈 Training & Evaluation

### Training Configuration

| Hyperparameter | Value |
|---|---|
| **Optimizer** | Adam |
| **Loss Function** | Categorical Cross-Entropy |
| **Epochs** | 20 |
| **Batch Size** | 32 |
| **Embedding Dimension** | 256 |
| **LSTM Units** | 256 |
| **Dropout Rate** | 0.4 |

### BLEU Score Results

The model is evaluated using **BLEU (Bilingual Evaluation Understudy)** scores, which measure the overlap between predicted and reference captions:

| Metric | Score | Interpretation |
|---|---|---|
| **BLEU-1** | **0.5610** | Good unigram precision — individual word matches |
| **BLEU-2** | **0.3320** | Reasonable bigram precision — word pair matches |

> 💡 **Note**: BLEU-1 of ~0.56 indicates the model correctly predicts individual words about 56% of the time. BLEU-2 of ~0.33 shows that about 33% of word pairs match the reference captions.

### Sample Predictions

```
┌──────────────────────────────────────────────────────────────┐
│  📸 Image: Skier looking at paintings in snow                │
├──────────────────────────────────────────────────────────────┤
│  ✅ Actual Captions:                                         │
│    • man in hat is displaying pictures next to skier         │
│    • man skis past another man displaying paintings          │
│    • person wearing skis looking at framed pictures          │
│    • skier looks at framed pictures in the snow              │
│    • man on skis looking at artwork for sale in the snow     │
├──────────────────────────────────────────────────────────────┤
│  🤖 Predicted Caption:                                       │
│    "man wearing red jacket and blue jacket is                │
│     displaying paintings in the snow"                        │
└──────────────────────────────────────────────────────────────┘
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- TensorFlow 2.x
- Kaggle API credentials (for dataset download)
- GPU recommended (training takes ~2-4 hours on GPU, much longer on CPU)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/mahek19patel/Image-Caption-Generator.git
cd Image-Caption-Generator

# 2. Install dependencies
pip install tensorflow numpy pillow matplotlib tqdm nltk

# 3. Set up Kaggle API (for dataset download)
# Place your kaggle.json in ~/.kaggle/
pip install kaggle

# 4. Download the Flickr8k dataset
kaggle datasets download -d adityajn105/flickr8k
unzip -q flickr8k.zip
```

### Running on Google Colab (Recommended)

1. Open the notebook `Untitled0 (1).ipynb` in Google Colab
2. Enable GPU: `Runtime → Change runtime type → GPU`
3. Upload your `kaggle.json` for dataset access
4. Run all cells sequentially

---

## 💡 Usage

### Generate a Caption for an Image

```python
from PIL import Image
import matplotlib.pyplot as plt

def generate_caption(image_name):
    """Generate a caption for a given image from the dataset."""
    image_id = image_name.split('.')[0]
    img_path = os.path.join(BASE_DIR, "Images", image_name)
    image = Image.open(img_path)
    
    # Display actual captions
    captions = mapping[image_id]
    print('--------- Actual Captions ---------')
    for caption in captions:
        print(f"  → {caption}")
    
    # Generate predicted caption
    y_pred = predict_caption(model, features[image_id], tokenizer, max_length)
    print('--------- Predicted Caption ---------')
    print(f"  🤖 {y_pred}")
    
    plt.imshow(image)
    plt.axis('off')
    plt.show()

# Example usage
generate_caption("101669240_b2d3e7f17b.jpg")
```

### The `predict_caption` Function

```python
def predict_caption(model, image, tokenizer, max_length):
    """Predict caption for an image using greedy search."""
    in_text = 'startseq'
    for i in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_length)
        yhat = model.predict([image, sequence], verbose=0)
        yhat = np.argmax(yhat)
        word = idx_to_word(yhat, tokenizer)
        if word is None:
            break
        in_text += " " + word
        if word == 'endseq':
            break
    return in_text
```

---

## 📂 Project Structure

```
Image-Caption-Generator/
│
├── Untitled0 (1).ipynb     # 📓 Main Jupyter notebook with complete pipeline
├── README.md               # 📄 Project documentation (this file)
│
├── Images/                  # 🖼️ Flickr8k images (downloaded at runtime)
│   ├── 1000268201_693b08cb0e.jpg
│   ├── 1001773457_577c3a7d70.jpg
│   └── ... (8,091 images)
│
├── captions.txt             # 📝 Image captions file (downloaded at runtime)
├── features.pkl             # 💾 Extracted VGG16 features (generated at runtime)
└── best_model.keras         # 🧠 Best trained model weights (generated at runtime)
```

---

## 🔮 Future Improvements

| Improvement | Description |
|---|---|
| 🔁 **Beam Search** | Replace greedy search with beam search for higher-quality captions |
| 🧠 **Attention Mechanism** | Add visual attention to focus on relevant image regions per word |
| 📸 **Larger Datasets** | Train on Flickr30k or MS COCO for better generalization |
| 🏗️ **Modern Encoders** | Replace VGG16 with ResNet, EfficientNet, or Vision Transformers |
| 🌐 **Web Interface** | Build a Flask/Streamlit app for interactive captioning |
| 📊 **More Metrics** | Add METEOR, CIDEr, and ROUGE evaluation metrics |
| 🔤 **GloVe Embeddings** | Use pretrained word embeddings for better text representation |
| 📱 **Model Deployment** | Export to TFLite for mobile/edge deployment |

---

## 📜 License

This project is open-source and available for educational and research purposes.

---

## 🙏 Acknowledgments

- **[Flickr8k Dataset](https://www.kaggle.com/datasets/adityajn105/flickr8k)** — curated by Aditya Jain on Kaggle
- **[VGG16](https://arxiv.org/abs/1409.1556)** — Karen Simonyan & Andrew Zisserman, _"Very Deep Convolutional Networks for Large-Scale Image Recognition"_ (2014)
- **[Show and Tell](https://arxiv.org/abs/1411.4555)** — Vinyals et al., _"Show and Tell: A Neural Image Caption Generator"_ (2015)
- **TensorFlow/Keras** — for the deep learning framework
- **Google Colab** — for providing free GPU resources

---

<p align="center">
  <b>⭐ If you found this project helpful, consider giving it a star!</b>
</p>

<p align="center">
  Made with ❤️ by <a href="https://github.com/mahek19patel">mahek19patel</a>
</p>
