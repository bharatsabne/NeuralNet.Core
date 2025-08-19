using NeuralNet.Core.Interfaces;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NeuralNet.Core.Neural
{
    public class FeedForwardNetwork : INeuralNetwork
    {
        private readonly List<ILayer> _layers = new List<ILayer>();

        public void AddLayer(ILayer layer) => _layers.Add(layer);

        public double[] Predict(double[] input)
        {
            var output = input;
            foreach (var layer in _layers)
                output = layer.Forward(output);
            return output;
        }

        public void Train(double[] input, double[] target, double learningRate)
        {
            var output = Predict(input);

            var grad = new double[output.Length];
            for (int i = 0; i < output.Length; i++)
                grad[i] = output[i] - target[i];

            for (int i = _layers.Count - 1; i >= 0; i--)
                grad = _layers[i].Backward(grad, learningRate);
        }
    }
}
