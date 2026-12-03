 
# 🐱 Cat Images Generator

A Deep Learning project that uses a **Generative Adversarial Network (GAN)** to generate new images from random noise. The project implements a generator and discriminator using TensorFlow and Keras, which compete during training to produce increasingly realistic images.

## Project Background

This project was developed as part of the Generative AI course at National Dong Hwa University (NDHU), Taiwan, during the Student Exchange Program. It was completed with the guidance and support of the course's Lead Professor.

## Project Overview

The Cat Images Generator is an experimental deep learning project focused on image generation using GAN architecture.

The model consists of two neural networks:

- **Generator** – Creates synthetic images from random latent vectors.
- **Discriminator** – Evaluates images and distinguishes between real dataset images and generated images.

Through adversarial training, the generator learns to create images that resemble the training dataset.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Google Drive / gdown

## Model Architecture

### Generator

The generator transforms a random noise vector into a 64 × 64 RGB image.

**Architecture:**
1. Input: 128-dimensional latent vector.
2. Dense layer expanding the vector into an 8 × 8 × 128 feature map.
3. Reshape layer.
4. Three transposed convolutional layers that progressively increase image resolution.
5. Final convolutional layer producing a 64 × 64 × 3 RGB image.
6. Sigmoid activation to generate pixel values between 0 and 1.

**Total parameters:** 3,979,651

### Discriminator

The discriminator receives a 64 × 64 RGB image and predicts whether it is real or generated.

**Architecture:**
1. Input: 64 × 64 × 3 image.
2. Three convolutional layers with LeakyReLU activation.
3. Dropout layers to reduce overfitting.
4. Flatten layer.
5. Dense output layer with sigmoid activation.

**Total parameters:** 404,801

## Dataset

The project downloads and extracts its training dataset using `gdown` and a Google Drive URL.

The images are loaded using Keras:

- Image resolution: 64 × 64 pixels
- Color channels: RGB
- Batch size: 32
- Dataset size: 15,747 images
- Pixel normalization: [0, 1]

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd <project-directory>
```

Install the required dependencies:

```bash
pip install tensorflow keras numpy matplotlib gdown
```

## Usage

Run the project notebook or Python script containing the model implementation.

The workflow consists of the following steps:

1. Download and extract the dataset.
2. Load and normalize the images.
3. Initialize the generator and discriminator.
4. Create the GAN training model.
5. Configure optimizers and loss functions.
6. Train the GAN.
7. Generate and visualize synthetic images.

### Training Configuration

| Parameter | Value |
|---|---|
| Latent dimension | 128 |
| Batch size | 32 |
| Epochs | 1 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Loss function | Binary Crossentropy |
| Image resolution | 64 × 64 |

### Training Process

The GAN uses alternating training steps:

- The discriminator learns to distinguish generated images from real images.
- The generator learns to produce images that fool the discriminator.
- Random noise is used as input for generating synthetic images.
- Label noise is introduced to help stabilize discriminator training.

A custom callback (`GANMonitor`) saves generated images at the end of each epoch.

## Generating Images

After training, the generator can produce new images using randomly sampled latent vectors.

The project includes a `display_generated_images()` function that generates and displays images in a grid.

Example:

```python
display_generated_images(
    generator,
    latent_dim=128,
    num_images=16,
    grid_dim=(4, 4)
)
```

Generated images are also saved during training using the following naming convention:

```text
generated_img_<epoch>_<image_number>.png
```

## Training Results

The recorded training run completed one epoch over 15,747 images.

| Metric | Recorded value |
|---|---:|
| Discriminator loss | 0.5905 |
| Generator loss | 1.2822 |
| Training time | Approximately 3600 seconds |

The project also provides a visualization of 16 generated images arranged in a 4 × 4 grid.

## Generated Files

During execution, the project creates:

- `celeba_gan/` – Directory containing the downloaded and extracted dataset.
- `celeba_gan/data.zip` – Downloaded dataset archive.
- `generated_img_*.png` – Images generated and saved during training.

## Future Improvements

Potential improvements include:

- Training for more epochs to improve image quality.
- Experimenting with different GAN architectures, such as DCGAN or WGAN.
- Adding image preprocessing and data augmentation.
- Saving and loading trained generator weights.
- Building a simple web interface for generating images.
- Allowing users to generate multiple images with configurable parameters.
- Evaluating image quality using metrics such as FID.

## Notes

The current implementation uses a relatively short training run of one epoch. Image quality and diversity may improve with additional training and architecture tuning.

The dataset and generated image quality depend on the training data and model configuration.
