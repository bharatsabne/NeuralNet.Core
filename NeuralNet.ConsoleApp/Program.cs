using NeuralNet.Core.Activations;
using NeuralNet.Core.Layers;
using NeuralNet.Core.Neural;

var rng = new Random(42);
var nn = new FeedForwardNetwork();
nn.AddLayer(new DenseLayer(2, 3, new Sigmoid(), rng));
nn.AddLayer(new DenseLayer(3, 1, new Sigmoid(), rng));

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

for (int epoch = 0; epoch < 5000; epoch++)
{
    for (int i = 0; i < inputs.Length; i++)
        nn.Train(inputs[i], targets[i], 0.1);
}

foreach (var input in inputs)
{
    var output = nn.Predict(input);
    Console.WriteLine($"{input[0]} XOR {input[1]} => {output[0]:F3}");
}