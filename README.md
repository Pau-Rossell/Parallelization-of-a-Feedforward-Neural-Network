# Parallelization of a Feedforward Neural Network

UAB Parallel Programming project: parallelize a C feedforward neural network that recognizes handwritten digits (0–9), and compare its performance with the sequential baseline.

The project will have four stages, each using a different parallelization tool: **OpenMP**, **OpenACC**, **CUDA**, and **OpenMPI**. Each stage includes working code and a PDF report explaining the strategy, code changes, build/run instructions, speedup, efficiency, and bottlenecks across different resource counts.

## Repository structure

```text
.
├── README.md
├── resources/
│   ├── SEQ_Description.md
│   └── Parallelization of a FFNN Project Brief.pdf
└── code/
    ├── main.c / main.h      # Training loop, testing, and overall timing
    ├── configuration/       # Configuration parser and configfile.txt
    ├── layer/               # Layer structure, allocation, and cleanup
    ├── initialize/          # Network creation and initial weights/biases
    ├── training/            # Forward pass, loss, backpropagation, updates
    ├── common/              # Dataset loading and timing helpers
    ├── randomizer/          # Random weights and training-order helpers
    ├── datasets/            # OPTDIGITS and formatted MNIST train/test files
    ├── seq.sub              # Slurm script: compile and run with perf
    ├── exec                 # Supplied Linux x86-64 binary; rebuild locally
    └── README.txt           # Original notes (some details are outdated)
```

## Configuration and datasets

Edit [`code/configuration/configfile.txt`](code/configuration/configfile.txt), preserving the existing key order: the parser reads fields sequentially. It controls layer sizes, dataset paths/counts, image dimensions, epochs, learning rate (`alpha`), batch size, seed, and debug output.

Defaults: **1024 → 500 → 210 → 135 → 10** neurons, 32×32 binary images, 10 epochs, batch size 50, `alpha=0.015`, and `seed=50`. Hidden layers use ReLU; the output uses sigmoid. Debug levels: `0` normal output, `1` activations with a pause after each epoch, `2` test predictions.

| Included dataset | Training images | Test images | Files in `code/datasets/` |
| --- | ---: | ---: | --- |
| OPTDIGITS (default) | 1,934 | 946 | `optdigits.tra`, `optdigits.cv` |
| Formatted MNIST | 55,000 | 5,000 | `mnist_format.tra`, `mnist_format.cv` |

Each image occupies 32 lines of 32 binary digits, followed by its class label. To switch datasets, update both paths and pattern counts.

## Execution and parallelization

See [How the sequential FFNN executes](resources/SEQ_Description.md) for a visual walkthrough of the call order, data flow, training, and testing.

`main.c` loads the configuration and creates the network, then trains it over shuffled mini-batches, tests it, and frees memory. Each batch resets gradient buffers, runs forward/loss/backward calculations for its images, and updates weights. Output includes epoch loss, correct test predictions, and elapsed time; timing includes training/test data loading but excludes network initialization and final cleanup.

The main computation is in `training/training.c`. Layers depend on preceding layers, and samples share activation and gradient buffers, so parallelization must account for synchronization and gradient accumulation. Compare correctness and performance with the sequential version using matching configurations.
