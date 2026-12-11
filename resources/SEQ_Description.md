# How the sequential FFNN executes

The C program trains a fully connected feedforward neural network (FFNN) to recognize digits 0–9. One run reads the configuration, creates the network in memory, trains it on the training set, and uses those same weights to classify the test set. The walkthrough follows the code in execution order.

1. [Run the program](#1-run-the-program)
2. [Read the configuration](#2-read-the-configuration)
3. [Build and initialize the network](#3-build-and-initialize-the-network)
4. [Load the training data](#4-load-the-training-data)
5. [Run the epochs and batches](#5-run-the-epochs-and-batches)
6. [Follow one training image](#6-follow-one-training-image)
7. [Apply the batch update](#7-apply-the-batch-update)
8. [Classify the test images](#8-classify-the-test-images)
9. [Stop the timer and free memory](#9-stop-the-timer-and-free-memory)
10. [Review the sequential baseline](#10-review-the-sequential-baseline)

## 1. Run the program

`main()` is the C entry point. The Slurm entry point, `seq.sub`, requests one exclusive node in `test.q`, loads GCC, builds the seven C source files with `-Ofast` and `-lm`, and launches the resulting `./exec` under `perf stat`. The supplied `code/exec` is a Linux x86-64 executable. [`main()`](../code/main.c#L144) · [`seq.sub`](../code/seq.sub#L1)

From the repository root (the top-level project folder containing `README.md`, `code/`, and `resources/`), run the commands below to build the executable in a temporary directory. Running from `code/` makes the supplied relative configuration and dataset paths resolve.

```sh
cd code
ffnn_build_dir=$(mktemp -d)
cc -O3 main.c common/common.c configuration/config.c layer/layer.c \
   randomizer/randomizer.c initialize/initialize.c training/training.c \
   -o "$ffnn_build_dir/ffnn" -lm
"$ffnn_build_dir/ffnn"
```

```mermaid
flowchart TD
    Start(["main()"]) --> Config["readConfiguration(): choose and parse the file"]
    Config --> Init["init(): allocate layers and initialize parameters"]
    Init --> Clock["gettimeofday(): start elapsed timer"]
    Clock --> Train["train_neural_net(): load training images, train, free images"]
    Train --> Test["test_nn(): load test images, classify, free images"]
    Test --> Stop["elapsedT(): stop elapsed timer"]
    Stop --> Dinit["dinit(): free network and label storage"]
    Dinit --> End(["Print Goodbye and return 0"])
```

## 2. Read the configuration

`main()` passes `configuration/configfile.txt` to `readConfiguration()` when launched without an argument. With an argument it passes `argv[1]` instead. The configuration path and the dataset paths in it are relative to the process's working directory when given as relative paths. [`main()` configuration branch](../code/main.c#L147)

`readConfiguration()` opens the file and scans fields in this order. `checkError()` prints an error and exits when a guard fails. [`readConfiguration()`](../code/configuration/config.c#L66) · [`checkError()`](../code/configuration/config.c#L36) · [Supplied configuration](../code/configuration/configfile.txt)

| Order | Fields read | Default and effect |
| --- | --- | --- |
| 1 | `num_layers`, then one `layer` line per layer | Allocates `num_neurons[]` and fills it with `[1024, 500, 210, 135, 10]`. Copies the last width to `num_out_layer`. |
| 2 | `num_training_patterns`, `num_test_patterns` | 1,934 training and 946 test examples. Allocates a length-10 `desired_outputs[i]` row for every training example and one integer `Validation[i]` per test example. |
| 3 | `img_dim_x`, `img_dim_y` | 32 × 32 pixels, flattened to 1,024 values. |
| 4 | `dataset_training_path`, `dataset_test_path` | `./datasets/optdigits.tra` and `./datasets/optdigits.cv`. |
| 5 | `num_epochs`, `seed`, `alpha`, `batch_size`, `debug` | 10 epochs, shuffle seed 50, learning rate 0.015, batch size 50, debug 0. |

After parsing, debug level 1 calls `printConfiguration()` and then `main()` prints `FINISH CONFIG`. The earlier `argc` diagnostic is evaluated before configuration is read, when the global `debug` still starts at zero. [`printConfiguration()`](../code/configuration/config.c#L46) · [End of `readConfiguration()`](../code/configuration/config.c#L121) · [Startup diagnostics](../code/main.c#L144)

## 3. Build and initialize the network

```mermaid
flowchart LR
    L0["lay[0]<br/>1,024 pixels"] -->|512,000 weights| L1["lay[1]<br/>500 ReLU"]
    L1 -->|105,000 weights| L2["lay[2]<br/>210 ReLU"]
    L2 -->|28,350 weights| L3["lay[3]<br/>135 ReLU"]
    L3 -->|1,350 weights| L4["lay[4]<br/>10 sigmoid scores"]
```

1. `init()` calls `create_architecture()`. It allocates the global `lay[]` array and calls `create_layer(current_width, next_width)` from input to output. The final call uses a next width of zero. [`init()`](../code/initialize/initialize.c#L25) · [`create_architecture()`](../code/initialize/initialize.c#L48) · [`create_layer()`](../code/layer/layer.c#L21)
2. After every layer has been allocated, `initialize_weights()` visits source layers from input onward. For each source neuron it loops over the next layer's neurons, initializes that neuron's outgoing weights, and sets the corresponding `dw` entries to zero. Each weight is sampled between `-sqrt(2 / source_width)` and `+sqrt(2 / source_width)`. It initializes each hidden neuron's bias after its outgoing weights, then initializes all output biases in a final loop. Each bias uses the bound based on the width of the preceding layer. [`initialize_weights()`](../code/initialize/initialize.c#L65)
3. Weight and bias initialization draws through `random_between_two()` using C `rand()` with the library's default seed state. The configured `seed` is the separate mutable state used by `rando()` during the training shuffle. Once `init()` succeeds, `main()` takes the starting timestamp. [Randomizers](../code/randomizer/randomizer.c#L18) · [Timer start](../code/main.c#L161)

### How to read a layer in the debugger

Let `n[i] = num_neurons[i]`. A layer's biases and activations belong to its own neurons. The weights for the arrow from layer `i` to `i+1` live in the **source** layer `lay[i]`. Each destination neuron has one contiguous row in that flattened weight array. [`layer` struct](../code/layer/layer.h#L18) · [Allocation](../code/layer/layer.c#L21) · [Weight indexing](../code/training/training.c#L69)

| Field in `lay[i]` | Allocated length | Used for |
| --- | ---: | --- |
| `num_neu` | One integer | Stores the layer's width. The computation loops use the configured `num_neurons[]` array for their bounds. |
| `actv`, `z` | `n[i]` each | Current sample's activated values and preactivation sums. Input pixels go directly to `lay[0].actv`. |
| `bias` | `n[i]` | Offset added to each neuron in the hidden and output layers. |
| `dactv`, `dz` | `n[i]` each | Current sample's backpropagated activation term and term after applying the activation derivative. |
| `dbias` | `n[i]` | Accumulated bias terms. Its reset and update range is described in step 7. |
| `out_weights`, `dw` | `n[i] × n[i+1]` each, zero at output | Connection weights and accumulated weight terms. For source neuron `k` and destination neuron `j`, both use index `j * n[i] + k`. |

For example, the first connection matrix has 500 destination rows × 1,024 source columns. The weight from pixel `k = 12` to first hidden neuron `j = 4` is `lay[0].out_weights[4108]`. The default network has **646,700 connection weights** and **855 initialized biases** across its hidden and output layers. [Initialization and indexing](../code/initialize/initialize.c#L71)

## 4. Load the training data

`train_neural_net()` prints `Training...` and calls `loadPatternSet(num_training_patterns, dataset_training_path, 1)` once. The returned `char**` becomes the global `input` array. The loader opens the file, allocates one image pointer per example, and reads the requested number of records before closing the file. [`train_neural_net()`](../code/main.c#L72) · [Shared `input`](../code/main.h#L28) · [`loadPatternSet()`](../code/common/common.c#L51)

For each record, `readImg()` reads `img_dim_x` rows with `fgets()` into a temporary buffer. Each row must contain exactly `img_dim_y` characters, all `0` or `1`, followed by LF or CRLF. The line ending and string terminator stay in the temporary buffer. The reader subtracts `'0'` from each pixel character and stores the numeric value at `row * img_dim_y + column`. The supplied 32 × 32 images therefore use 1,024 bytes each. [`readImg()`](../code/common/common.c#L27)

For training record `i`, the loader clears `desired_outputs[i]`, reads the integer label `c`, and sets `desired_outputs[i][c] = 1.0`. The one at index `c` tells the network which output neuron represents the correct digit. [Label handling](../code/common/common.c#L62)

The first OPTDIGITS training record shows how a text row and label become two arrays. Its first pixel row becomes bytes 0–31 of `input[0]`. The integer on line 33 sets the first entry of `desired_outputs[0]`. [First pixel row](../code/datasets/optdigits.tra#L1) · [Label](../code/datasets/optdigits.tra#L33)

```text
Text row 00000000000001111000000000000000 → input[0][0..31], with ones at 13–16
31 more pixel rows                       → input[0][32..1023]
Label 0                                  → desired_outputs[0] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

The checked-out datasets contain 1,934 training and 946 test records for OPTDIGITS and 55,000 training and 5,000 test records for formatted MNIST. The selected paths and counts come from the configuration file. [Datasets](../code/datasets/) · [Default paths and counts](../code/configuration/configfile.txt#L7)

## 5. Run the epochs and batches

`train_neural_net()` first creates `ranpat[]` with the identity order `[0, 1, ..., num_training_patterns - 1]`. At the start of each epoch, it resets `loss` to zero and walks `ranpat` from beginning to end. At each position `p`, `rando()` updates the seed using unsigned arithmetic, which defines wraparound. It casts the result back to `int` and returns `seed >> 16`. The loop saves that value as `x` and swaps `ranpat[p]` with `ranpat[(x * x) % num_training_patterns]`. Each subsequent epoch shuffles the order left by the previous epoch. [Epoch and shuffle loops](../code/main.c#L81) · [`rando()`](../code/randomizer/randomizer.c#L18)

```mermaid
flowchart TD
    Epoch["Begin epoch: loss = 0, shuffle ranpat[]"] --> Batch{"Another full batch?"}
    Batch -->|Yes| Reset["init_deltas()"]
    Reset --> Sample["Select sample p = ranpat[i]"]
    Sample --> Feed["feed_input(p)"]
    Feed --> Forward["forward_prop()"]
    Forward --> Loss["loss += compute_loss(p)"]
    Loss --> Back["back_prop(p)"]
    Back --> More{"More samples in this batch?"}
    More -->|Yes| Sample
    More -->|No| Update["update_weights()"]
    Update --> Batch
    Batch -->|No| Report["Print loss / images_used<br/>Pause if debug == 1"]
    Report --> Next{"Another epoch?"}
    Next -->|Yes| Epoch
    Next -->|No| Free["freeInput(): release training images"]
```

The code computes the number of full batches with integer division and sets `images_used = num_batches * batch_size`. The default run processes `1934 / 50 = 38` full batches per epoch. It visits positions 0–1,899 of the shuffled order and skips the last 34 positions. Over 10 epochs, that is 19,000 sample visits and 380 calls to `update_weights()`. At the end of each epoch, `loss / images_used` averages the losses over the 1,900 visits. These visits span successive versions of the weights as batches finish. Epoch numbering starts at zero. [Batch and epoch reporting loops](../code/main.c#L98)

## 6. Follow one training image

### 6.1 Copy the pixels and run the forward pass

`feed_input(p)` copies `input[p][j]` into `lay[0].actv[j]`, converting each pixel byte to a float. Then `forward_prop()` loops over destination layer `i` (1 up to the output), then its neuron `j`, then every source neuron `k` in layer `i-1`. It starts each `z[j]` at that neuron's bias, adds the weighted activations, and stores the result of the activation function. [`feed_input()`](../code/training/training.c#L28) · [`forward_prop()`](../code/training/training.c#L69)

```text
z[j] = lay[i].bias[j]
     + Σ_k lay[i-1].out_weights[j * n[i-1] + k] * lay[i-1].actv[k]

lay[i].actv[j] = max(0, z[j])         on a hidden layer
lay[i].actv[j] = 1 / (1 + exp(-z[j])) on the output layer
```

For the default model the layer order is **pixels → 500 ReLUs → 210 ReLUs → 135 ReLUs → 10 sigmoid scores**. Each layer consumes the preceding layer's completed activations. The ten output scores come from independent applications of sigmoid. Debug level 1 prints `actv[j]` and `z[j]` for every computed neuron in both training and testing. [Activation and debug branches](../code/training/training.c#L69)

### 6.2 Add the sample's loss

`compute_loss(p)` compares each output score `a[j]` with its target `y[j] = desired_outputs[p][j]`. It sums `0.5 * (a[j] - y[j])²` across the output neurons and returns the result for that image. The epoch loop adds these per-image totals and averages them over the images it processed. [`compute_loss()`](../code/training/training.c#L98) · [Call order and average](../code/main.c#L105)

### 6.3 Backpropagate from output toward input

`back_prop(p)` reuses the current sample's stored activations and preactivations. It computes a neuron term `dz`, adds bias and weight contributions to the batch buffers, and builds `dactv` for the next step toward the input. [`back_prop()`](../code/training/training.c#L131)

```mermaid
flowchart RL
    O["lay[4]<br/>Output dz from score and target"] -->|dactv| H3["lay[3]<br/>ReLU gate from z"]
    H3 -->|dactv| H2["lay[2]<br/>ReLU gate from z"]
    H2 -->|dactv| H1["lay[1]<br/>ReLU gate from z"]
    H1 -->|"dw only"| I["lay[0]<br/>Pixels supply activations for dw"]
```

1. **Output first.** Zero the penultimate layer's `dactv`. For each output `j`, compute `dz[j] = (a[j] - y[j]) * a[j] * (1 - a[j])` and add it to output `dbias[j]`. Then loop over output neurons `j` and penultimate neurons `k` to accumulate `dw[j * n_prev + k] += dz[j] * a_prev[k]` and `dactv_prev[k] += w[j * n_prev + k] * dz[j]`. The incoming `dw` and `w` are stored on the penultimate layer. [Output branch](../code/training/training.c#L133)
2. **Hidden layers in reverse order.** Visit layer indexes 3, 2, 1 with the default network. At each layer, zero the preceding hidden layer's `dactv` if `i > 1`. For each neuron `j`, set `dz[j] = dactv[j]` when `z[j] >= 0`, otherwise set it to zero. Add the incoming `dw` contribution for each preceding neuron, add to that preceding neuron's `dactv` if `i > 1`, and then add `dz[j]` to the current `dbias[j]`. At layer 1 the input activations contribute to `lay[0].dw` and the `dactv` calculation stops. [Hidden loop](../code/training/training.c#L154)

The derivative of the half-squared error with respect to `a[j]` is `a[j] - y[j]`. The sigmoid derivative `a[j] * (1 - a[j])` converts that to the derivative with respect to the preactivation `z[j]`. This is the `dz[j]` used in backpropagation, so the reported loss and training gradients use the same objective. [Loss formula](../code/training/training.c#L98) · [Backpropagated output term](../code/training/training.c#L136)

## 7. Apply the batch update

At the **start** of the batch, `init_deltas()` visits each connection from layer `i` to `i + 1`. It zeros `lay[i].dw` for the connection's weights and `lay[i + 1].dbias` for the destination layer's biases. Each call to `back_prop()` adds to these batch buffers while the samples reuse `actv`, `z`, `dactv`, and `dz`. Once the last sample finishes, `update_weights()` applies the gradients to `lay[i].out_weights` and `lay[i + 1].bias`. Both bias loops use `num_neurons[i + 1]` as their bound. [`init_deltas()`](../code/training/training.c#L41) · [Batch call sites](../code/main.c#L98) · [`update_weights()`](../code/training/training.c#L183)

```text
weight = weight - alpha * dw
bias   = bias   - alpha * dbias
```

Each update uses the **sum** of sample contributions. The next batch's forward passes use the updated parameters. In the default network, the loops cover all four connection matrices and all 855 hidden and output biases. [Update loops](../code/training/training.c#L183)

| Bias owner | What the current code does |
| --- | --- |
| Input `lay[0]` | Holds pixel activations. Its allocated bias storage is unused. |
| Hidden `lay[1]` through `lay[3]` | Initializes the biases, resets `dbias` each batch, accumulates per-sample contributions, then updates the 845 hidden biases. |
| Output `lay[4]` | Initializes ten biases, resets their `dbias` each batch, then applies the accumulated gradients. The weights feeding this layer are updated from `lay[3].dw`. |

[Bias allocation](../code/layer/layer.c#L21) · [Bias initialization](../code/initialize/initialize.c#L71) · [Reset range](../code/training/training.c#L41) · [Output accumulation](../code/training/training.c#L136) · [Update range](../code/training/training.c#L183)

## 8. Classify the test images

After the last epoch, `train_neural_net()` calls `freeInput()` to release every training image and the image pointer array. The trained network and label arrays stay live as `main()` calls `test_nn()`. [Training tail](../code/main.c#L116) · [`freeInput()`](../code/main.c#L30) · [`main()` handoff](../code/main.c#L165)

| Order inside `test_nn()` | Action |
| --- | --- |
| 1. Load | Print `Testing...`. Call `loadPatternSet(num_test_patterns, dataset_test_path, 0)`. The loader returns `rSet` and records integer labels in `Validation[]`. |
| 2. Copy | For each example in file order, copy `rSet[i][j]` directly into `lay[0].actv[j]`. The test loop supplies its own input copy. |
| 3. Predict | Call `forward_prop()` with the trained parameters. Then call `printRecognized(i, lay[num_layers-1])` to select the highest-scoring output index. Because the comparison is strict `>`, equal scores favor the lowest index. |
| 4. Count | `printRecognized()` increments `total` when its predicted index equals `Validation[i]`. At debug level 2 it prints the example number, prediction, known digit, and all ten scores. |
| 5. Finish | Print `Total encerts = <correct> (/<test count>)` and call `freeInput()` on `rSet`. |

[`test_nn()`](../code/main.c#L120) · [Test label storage](../code/common/common.c#L67) · [`printRecognized()`](../code/main.c#L37)

## 9. Stop the timer and free memory

1. Back in `main()`, `elapsedT(begin)` calls `gettimeofday()` and converts the difference to seconds. The timer covers both training and test phases, including loading and freeing each image set and printing inside those phases. Configuration, network initialization, and `dinit()` are outside the measured interval. A debug pause during training is inside it. [Timer boundaries](../code/main.c#L161) · [`elapsedT()`](../code/common/common.c#L96)
2. `dinit()` calls `free_layer()` on each layer and frees `lay`. It then frees every `desired_outputs` row, the outer target pointer array, `Validation`, and `num_neurons`, in that order. [`dinit()`](../code/initialize/initialize.c#L35) · [`free_layer()`](../code/layer/layer.c#L40)
3. `main()` prints `Goodbye! (<seconds> sec)` and returns 0. The run's trained parameters are used in memory through testing and released during cleanup. [End of `main()`](../code/main.c#L171)

## 10. Review the sequential baseline

### Where work depends on earlier work

| Scope | Dependency in the sequential code |
| --- | --- |
| Forward propagation | Every destination neuron reads the prior layer and reduces its inputs into one sum. Destination neurons in the same layer write distinct entries. The next layer needs those results. [`forward_prop()`](../code/training/training.c#L69) |
| Backpropagation | Each upstream activation term sums contributions from multiple downstream neurons. The next hidden layer processed in reverse order consumes that sum. [`back_prop()`](../code/training/training.c#L131) |
| Samples in one batch | Samples use the same weights, overwrite shared per-sample arrays, and add into shared `dw` and `dbias` buffers. The epoch loop adds each sample's loss to one running total. [Training loop](../code/main.c#L98) |
| Successive batches | The next batch starts after the current batch's update and reads its new parameters. [Batch boundary](../code/main.c#L98) |
| Test samples | Each prediction uses the final trained parameters and reuses the same activation arrays. Correct predictions accumulate in `total`. [Test loop](../code/main.c#L120) · [`printRecognized()`](../code/main.c#L37) |

The first connection matrix holds 512,000 of the 646,700 weights (about 79%). Every forward pass traverses all four matrices. The default run calls `forward_prop()` 19,000 times during training and another 946 times during testing. These are loop counts derived from the configuration and source. [Supplied configuration](../code/configuration/configfile.txt) · [Training loop](../code/main.c#L98) · [Test loop](../code/main.c#L131)

