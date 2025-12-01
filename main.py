# pip install torch torchvision matplotlib pillow numpy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io

class DigitCNN(nn.Module):
    def __init__(self):
        super(DigitCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)  # 28x28x1 -> 28x28x32
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # 14x14x32 -> 14x14x64
        
        # Pooling layer
        self.pool = nn.MaxPool2d(2, 2)  # Reduces spatial dimensions by half
        
        # Batch normalization
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        
        # Fully connected layers
        self.fc1 = nn.Linear(64 * 7 * 7, 128)  # 7x7x64 flattened
        self.fc2 = nn.Linear(128, 10)  # 10 classes (digits 0-9)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)
        
        # Activation
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # First conv block
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)  # 28x28 -> 14x14
        
        # Second conv block
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)  # 14x14 -> 7x7
        
        # Flatten
        x = x.view(-1, 64 * 7 * 7)
        
        # Fully connected layers
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


def train_model(epochs=5, batch_size=64, learning_rate=0.001):
    """Train the CNN model on MNIST dataset"""
    print("=" * 60)
    print("Training CNN Digit Classifier on MNIST Dataset")
    print("=" * 60)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Data preprocessing
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST mean and std
    ])
    
    # Download and load MNIST dataset
    print("Downloading MNIST dataset...")
    train_dataset = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )
    
    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}\n")
    
    # Initialize model
    model = DigitCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop
    print("Starting training...")
    print("-" * 60)
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Print progress
            if (batch_idx + 1) % 200 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], "
                      f"Batch [{batch_idx+1}/{len(train_loader)}], "
                      f"Loss: {running_loss/200:.4f}, "
                      f"Accuracy: {100*correct/total:.2f}%")
                running_loss = 0.0
        
        # Evaluate on test set after each epoch
        test_accuracy = evaluate_model(model, test_loader, device)
        print(f"Epoch [{epoch+1}/{epochs}] - Test Accuracy: {test_accuracy:.2f}%")
        print("-" * 60)
    
    print("\nTraining complete!")
    return model, test_loader, device


def evaluate_model(model, test_loader, device):
    """Evaluate model on test dataset"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    return accuracy


def predict_digit(model, image_tensor, device):
    """Predict digit from image tensor"""
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.unsqueeze(0).to(device)  # Add batch dimension
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_digit = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_digit].item() * 100
    
    return predicted_digit, confidence, probabilities[0].cpu().numpy()


def visualize_predictions(model, test_loader, device, num_images=10):
    """Visualize model predictions on test images"""
    model.eval()
    
    # Get a batch of test images
    images, labels = next(iter(test_loader))
    images, labels = images[:num_images], labels[:num_images]
    
    # Make predictions
    with torch.no_grad():
        outputs = model(images.to(device))
        _, predicted = torch.max(outputs, 1)
        probabilities = torch.softmax(outputs, dim=1)
    
    # Plot images with predictions
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.ravel()
    
    for idx in range(num_images):
        img = images[idx].squeeze().cpu().numpy()
        true_label = labels[idx].item()
        pred_label = predicted[idx].item()
        confidence = probabilities[idx][pred_label].item() * 100
        
        axes[idx].imshow(img, cmap='gray')
        axes[idx].axis('off')
        
        color = 'green' if true_label == pred_label else 'red'
        axes[idx].set_title(f'True: {true_label}, Pred: {pred_label}\n'
                           f'Confidence: {confidence:.1f}%',
                           color=color, fontsize=10)
    
    plt.tight_layout()
    plt.savefig('predictions.png', dpi=150, bbox_inches='tight')
    print("\nPredictions saved to 'predictions.png'")
    plt.close()


def test_custom_image(model, device):
    """Test model on custom drawn digit (if available)"""
    print("\n" + "=" * 60)
    print("Custom Image Testing")
    print("=" * 60)
    print("To test with your own handwritten digit:")
    print("1. Create a 28x28 grayscale image of a digit")
    print("2. Save it as 'custom_digit.png'")
    print("3. Run this function again")
    
    try:
        # Try to load custom image
        img = Image.open('custom_digit.png').convert('L')
        img = img.resize((28, 28))
        
        # Preprocess
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        img_tensor = transform(img)
        
        # Predict
        predicted_digit, confidence, probs = predict_digit(model, img_tensor, device)
        
        print(f"\nPredicted digit: {predicted_digit}")
        print(f"Confidence: {confidence:.2f}%")
        print("\nProbabilities for each digit:")
        for digit, prob in enumerate(probs):
            print(f"  {digit}: {prob*100:.2f}%")
            
    except FileNotFoundError:
        print("\nNo custom image found. Skipping custom image test.")


def show_model_architecture(model):
    """Display model architecture"""
    print("\n" + "=" * 60)
    print("Model Architecture")
    print("=" * 60)
    print(model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")


def confusion_matrix_analysis(model, test_loader, device):
    """Analyze model performance with confusion matrix"""
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # Create confusion matrix
    confusion = np.zeros((10, 10), dtype=int)
    for true, pred in zip(all_labels, all_predictions):
        confusion[true][pred] += 1
    
    print("\n" + "=" * 60)
    print("Confusion Matrix")
    print("=" * 60)
    print("Rows: True labels, Columns: Predicted labels\n")
    
    # Print header
    print("    ", end="")
    for i in range(10):
        print(f"{i:5}", end="")
    print()
    print("    " + "-" * 50)
    
    # Print matrix
    for i in range(10):
        print(f"{i} | ", end="")
        for j in range(10):
            if i == j:
                print(f"\033[92m{confusion[i][j]:5}\033[0m", end="")  # Green for correct
            else:
                print(f"{confusion[i][j]:5}", end="")
        print()
    
    # Print per-class accuracy
    print("\nPer-class accuracy:")
    for i in range(10):
        accuracy = 100 * confusion[i][i] / confusion[i].sum()
        print(f"  Digit {i}: {accuracy:.2f}%")


def main():
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Show model architecture
    model = DigitCNN()
    show_model_architecture(model)
    
    # Train the model
    model, test_loader, device = train_model(epochs=5, batch_size=64)
    
    # Final evaluation
    print("\n" + "=" * 60)
    print("Final Evaluation")
    print("=" * 60)
    final_accuracy = evaluate_model(model, test_loader, device)
    print(f"Final Test Accuracy: {final_accuracy:.2f}%")
    
    # Visualize predictions
    print("\nGenerating prediction visualizations...")
    visualize_predictions(model, test_loader, device, num_images=10)
    
    # Confusion matrix
    confusion_matrix_analysis(model, test_loader, device)
    
    # Test custom image (if available)
    test_custom_image(model, device)
    
    # Save the model
    print("\n" + "=" * 60)
    print("Saving model...")
    torch.save(model.state_dict(), 'digit_classifier.pth')
    print("Model saved as 'digit_classifier.pth'")
    print("=" * 60)
    
    print("\n✓ Training and evaluation complete!")
    print("\nTo use the trained model later:")
    print("  model = DigitCNN()")
    print("  model.load_state_dict(torch.load('digit_classifier.pth'))")
    print("  model.eval()")


if __name__ == "__main__":
    main()