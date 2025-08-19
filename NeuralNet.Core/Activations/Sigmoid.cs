using NeuralNet.Core.Interfaces;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NeuralNet.Core.Activations
{
    public class Sigmoid : IActivationFunction
    {
        public double Activate(double x) => 1.0 / (1.0 + Math.Exp(-x));
        public double Derivative(double x)
        {
            var fx = Activate(x);
            return fx * (1 - fx);
        }
    }
}
