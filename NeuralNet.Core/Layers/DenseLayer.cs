using NeuralNet.Core.Interfaces;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NeuralNet.Core.Layers
{
    public class DenseLayer : ILayer
    {
        private readonly int _inputSize;
        private readonly int _outputSize;
        private readonly IActivationFunction _activation;
        private readonly double[,] _weights;
        private readonly double[] _biases;
        private double[] _inputCache;
        private double[] _zCache;

        public DenseLayer(int inputSize, int outputSize, IActivationFunction activation, Random rng)
        {
            _inputSize = inputSize;
            _outputSize = outputSize;
            _activation = activation;

            _weights = new double[_outputSize, _inputSize];
            _biases = new double[_outputSize];

            for (int i = 0; i < _outputSize; i++)
                for (int j = 0; j < _inputSize; j++)
                    _weights[i, j] = rng.NextDouble() - 0.5;
        }

        public double[] Forward(double[] input)
        {
            _inputCache = input;
            var output = new double[_outputSize];
            _zCache = new double[_outputSize];

            for (int i = 0; i < _outputSize; i++)
            {
                double sum = _biases[i];
                for (int j = 0; j < _inputSize; j++)
                    sum += _weights[i, j] * input[j];
                _zCache[i] = sum;
                output[i] = _activation.Activate(sum);
            }
            return output;
        }

        public double[] Backward(double[] gradOutput, double learningRate)
        {
            var gradInput = new double[_inputSize];
            var gradWeights = new double[_outputSize, _inputSize];
            var gradBiases = new double[_outputSize];

            for (int i = 0; i < _outputSize; i++)
            {
                double dz = gradOutput[i] * _activation.Derivative(_zCache[i]);
                gradBiases[i] = dz;

                for (int j = 0; j < _inputSize; j++)
                {
                    gradWeights[i, j] = dz * _inputCache[j];
                    gradInput[j] += _weights[i, j] * dz;
                }
            }

            for (int i = 0; i < _outputSize; i++)
            {
                _biases[i] -= learningRate * gradBiases[i];
                for (int j = 0; j < _inputSize; j++)
                    _weights[i, j] -= learningRate * gradWeights[i, j];
            }

            return gradInput;
        }
    }
}
