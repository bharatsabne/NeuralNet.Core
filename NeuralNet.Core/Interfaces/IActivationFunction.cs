using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NeuralNet.Core.Interfaces
{
    public interface IActivationFunction
    {
        double Activate(double x);
        double Derivative(double x);
    }
}
