# CNN Digit Classifier

A convolutional neural network (CNN) built with PyTorch to classify handwritten digits from the MNIST dataset. The project covers the full pipeline: training, evaluation, visualisation, confusion matrix, and inference on custom images.

## Features

- **CNN Architecture** – Two convolutional layers with batch normalisation, dropout, and fully connected layers.
- **Training Pipeline** – Automatic download of MNIST, configurable epochs, batch size, and learning rate.
- **Evaluation Metrics** – Test accuracy, per‑class accuracy, and a colour‑coded confusion matrix.
- **Visualisation** – Saves `predictions.png` showing sample predictions with true vs predicted labels.
- **Custom Image Support** – Test the model on your own 28×28 grayscale digit image.
- **Model Persistence** – Saves the trained weights to `digit_classifier.pth` for later use.

## Requirements

- Python 3.8+
- PyTorch, torchvision, matplotlib, pillow, numpy

Install them with:

```bash
pip install torch torchvision matplotlib pillow numpy
```

## Installation

1. Clone the repository or download `main.py`.
2. Install the required packages (see above).
3. (Optional) Place a 28×28 grayscale image named `custom_digit.png` in the project folder to test on your own handwriting.

## Usage

Run the script:

```bash
python main.py
```

The script will:

1. Display the model architecture and parameter count.
2. Download the MNIST dataset (once) into a `./data` folder.
3. Train the model for 5 epochs (configurable in code).
4. Print training progress, epoch‑wise test accuracy, and final accuracy.
5. Generate `predictions.png` showing sample predictions.
6. Print a colour‑coded confusion matrix with per‑class accuracy.
7. Attempt to classify `custom_digit.png` if it exists.
8. Save the trained model as `digit_classifier.pth`.

### Using the saved model for inference

```python
model = DigitCNN()
model.load_state_dict(torch.load('digit_classifier.pth'))
model.eval()

# Preprocess your image (28x28 grayscale) and get predictions
# predicted_digit, confidence, probabilities = predict_digit(model, image_tensor, device)
```

## File Structure

```
.
├── main.py                 # Complete training and evaluation script
├── data/                   # Auto‑downloaded MNIST dataset (created at runtime)
├── predictions.png         # Sample predictions visualisation (created at runtime)
├── digit_classifier.pth    # Trained model weights (created at runtime)
└── README.md               # This file
```

## Customisation

- **Training hyperparameters** – Edit the call to `train_model()` in `main.py` (e.g., `epochs=10, batch_size=128`).
- **Model architecture** – Modify the `DigitCNN` class to add more layers, change dropout rate, etc.
- **Input size** – The model expects 28×28 grayscale images; for other sizes adjust the fully connected layer dimensions accordingly.

## Troubleshooting

- **`custom_digit.png` not found** – This is optional; the script will skip custom image testing if the file is missing.
- **CUDA out of memory** – Reduce `batch_size` in the training function (e.g., 32 or 16) or switch to CPU by setting `device = torch.device('cpu')`.
- **Slow training** – Training on CPU can be slow; consider reducing the number of epochs or using a GPU.
- **Import errors** – Ensure all dependencies are installed. Run `pip install -r requirements.txt` if provided.

## Contributing

Contributions, issues, and feature requests are welcome!  
Feel free to check the [issues page](#) if you'd like to contribute.

1. Fork the repository.
2. Create a new branch (`git checkout -b feature/YourFeature`).
3. Commit your changes (`git commit -am 'Add some feature'`).
4. Push to the branch (`git push origin feature/YourFeature`).
5. Open a Pull Request.

## License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- The [MNIST dataset](http://yann.lecun.com/exdb/mnist/) by Yann LeCun et al.
- PyTorch and torchvision teams for excellent frameworks.
