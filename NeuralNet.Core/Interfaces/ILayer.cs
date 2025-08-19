using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NeuralNet.Core.Interfaces
{
    public interface ILayer
    {
        double[] Forward(double[] input);
        double[] Backward(double[] gradient, double learningRate);
    }
}
