# NeuralNet.Core

**NeuralNet.Core** is a lightweight **neural network library in C# (.NET 8)** built from scratch.  
It demonstrates forward propagation, backpropagation, and gradient-based learning **without external ML frameworks**.

---

## 🚀 Features

- Feedforward neural network
- Dense (fully-connected) layers
- Pluggable activation functions (currently includes **Sigmoid**)
- Backpropagation training with layer-wise gradients
- Minimal, dependency-free core (pure C#)
- Example XOR training project included
- Optional Docker support for running the sample

---

## 📂 Project Structure

NeuralNet.Core.sln
```
NeuralNet.Core/ # Core neural network library
├── Activations/ # Activation functions (Sigmoid.cs)
├── Interfaces/ # Interfaces for activations, layers, network
├── Layers/ # DenseLayer.cs and layer logic
├── Neural/ # FeedForwardNetwork.cs (predict/train)

NeuralNet.ConsoleApp/ # Sample console application
├── Program.cs # XOR training example
├── Dockerfile # Optional Docker containerization
```
---

## 🧠 Network Architecture

Trains a neural network with the following structure to solve XOR:
```
Input (2)
│
▼
Dense Layer (2 → 3) with Sigmoid
│
▼
Dense Layer (3 → 1) with Sigmoid
│
▼
Output (1)
```


**Forward Pass** → Computes activations layer by layer  
**Backward Pass** → Computes gradients from output to input (backpropagation)

---

## 🧪 Example: XOR Problem

```csharp
using NeuralNet.Core.Activations;
using NeuralNet.Core.Layers;
using NeuralNet.Core.Neural;

var rng = new Random(42);
var nn = new FeedForwardNetwork();

// Architecture: 2 → 3 → 1
nn.AddLayer(new DenseLayer(2, 3, new Sigmoid(), rng));
nn.AddLayer(new DenseLayer(3, 1, new Sigmoid(), rng));

// XOR dataset
var inputs = new double[][]
{
    new double[]{0, 0},
    new double[]{0, 1},
    new double[]{1, 0},
    new double[]{1, 1}
};

var targets = new double[][]
{
    new double[]{0},
    new double[]{1},
    new double[]{1},
    new double[]{0}
};

// Training loop
for (int epoch = 0; epoch < 5000; epoch++)
{
    for (int i = 0; i < inputs.Length; i++)
        nn.Train(inputs[i], targets[i], 0.1);
}

// Prediction
foreach (var input in inputs)
{
    var output = nn.Predict(input);
    Console.WriteLine($"{input[0]} XOR {input[1]} => {output[0]:F3}");
}
```

## ✅ Sample Output
0 XOR 0 => 0.01
0 XOR 1 => 0.98
1 XOR 0 => 0.97
1 XOR 1 => 0.05

## 🔧 Interfaces Overview
Activations
```csharp
public interface IActivationFunction
{
    double Activate(double x);
    double Derivative(double x);
}

Layers
public interface ILayer
{
    double[] Forward(double[] input);
    double[] Backward(double[] grad, double learningRate);
}

Network
public interface INeuralNetwork
{
    void AddLayer(ILayer layer);
    double[] Predict(double[] input);
    void Train(double[] input, double[] target, double learningRate);
}
```
## 🧱 Implementation Summary
Sigmoid Activation
$$
Activate(x) = 1 / (1 + e^(-x))

Derivative(x) = σ(x) * (1 - σ(x))
##
DenseLayer

Stores weights, biases

Applies activation in forward pass

Computes gradients and updates weights in backward pass

FeedForwardNetwork

Holds ordered list of ILayer

.Predict() — Sequential forward pass

.Train() — Computes error and backpropagates gradients

## 🐳 Run with Docker
To run the console app inside a Docker container:

# From solution root
docker build -t neuralnet-core NeuralNet.ConsoleApp
docker run --rm neuralnet-core

## 🎯 Use Cases
Educational tool to understand backpropagation and neural nets

Lightweight ML experiments in pure C#

Extendable architecture for custom NN components

## 🧱 Extensions (Ideas)
Add more activations: ReLU, Tanh, Softmax, etc.

Add loss functions, batching, optimizers (e.g., Adam)

Save/load trained weights to file

Add CLI or web front-end

## 📜 License

This project is licensed under the [MIT License](./LICENSE).  
It is provided for educational and demonstration purposes, but you are free to use, modify, and distribute it in accordance with the terms of the license.