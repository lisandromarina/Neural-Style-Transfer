# 🖼️ Neural Style Transfer (TensorFlow)

This project implements a **Neural Style Transfer** model using TensorFlow and VGG19. The model blends the content of one image with the style of another by optimizing a generated image to minimize a combined content + style loss.

---

## 📌 Features

- ✅ Uses VGG19 pretrained on ImageNet for feature extraction
- ✅ Extracts multi-layer style features + deep content features
- ✅ Computes Gram matrices for style representation
- ✅ Performs iterative optimization with Adam optimizer
- ✅ Automatically preprocesses and deprocesses images
- ✅ Saves the final stylized output

---

## 🧠 How It Works

Neural Style Transfer works by optimizing an image to:
- Match the **content** of the content image
- Match the **textures and colors (style)** of the style image

This is done by extracting activations from specific VGG19 layers:

### Content Layer
- `block5_conv2`

### Style Layers
- `block1_conv1`
- `block2_conv1`
- `block3_conv1`
- `block4_conv1`
- `block5_conv1`

A weighted sum of the content loss and style loss guides the optimization.

---

## 📁 Project Structure

```
style_transfer/
│
├── style_transfer.py   # Main script with all model logic
├── output/             # Generated stylized images
└── README.md           # Documentation
```

---

## 🛠️ Requirements

Install dependencies:

```bash
pip install tensorflow pillow matplotlib numpy
```

---

## ▶️ Usage

### 1. Set your content and style image paths

```python
content_path = r'path/to/content.jpg'
style_path = r'path/to/style.jpg'
```

### 2. Run the style transfer

```python
output_image = run_style_transfer(
    content_path,
    style_path,
    img_size=400,
    num_iterations=4000
)
```

### 3. Display / Save the result

```python
Image.fromarray(output_image).show()

output_dir = 'output'
os.makedirs(output_dir, exist_ok=True)
Image.fromarray(output_image).save('output/stylized_image.jpg')
```

---

## ⚙️ Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `img_size` | Size of the square input image | `400` |
| `style_weight` | Importance of style features | `1e-2` |
| `content_weight` | Importance of content features | `1e4` |
| `num_iterations` | Optimization steps | `1000–4000` |

---

## 📸 Example Output

**Content Image** → **Style Image** → **Stylized Result**

<div align="center">
  <img src="output/stylized_image.jpg" alt="Stylized Result" width="300"/>
</div>


---

## 🧩 Functions Overview

### `load_and_process_image(path, size)`
Loads and preprocesses an image for VGG19.

### `gram_matrix(tensor)`
Computes the Gram matrix representing style.

### `compute_loss(...)`
Calculates total loss, content loss, and style loss.

### `compute_grads(cfg)`
Applies gradient tape to compute gradients.

### `run_style_transfer(...)`
Main function to generate the stylized image.

---

## 🚀 Tips for Better Results

- 🎯 **Higher iterations** = smoother style
- 🎨 **Larger style_weight** = more dramatic stylization
- 💻 **Larger image sizes** may require a GPU
- 🖼️ **Use highly textured style images** for better detail

---

## 📄 License

This project is for educational and personal use.
