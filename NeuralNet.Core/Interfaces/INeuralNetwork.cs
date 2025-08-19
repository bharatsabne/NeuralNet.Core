using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NeuralNet.Core.Interfaces
{
    public interface INeuralNetwork
    {
        void AddLayer(ILayer layer);
        double[] Predict(double[] input);
        void Train(double[] input, double[] target, double learningRate);
    }
}
