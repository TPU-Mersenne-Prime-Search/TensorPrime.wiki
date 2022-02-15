This page should cover some of the math behind what we're doing and how we were able to adapt a Mersenne prime search algorithm to run on a TPU.

# Math Background
This section should briefly describe the math behind the program (PRP test, algorithmic complexity of squaring a large number & modulus, complexity speedup from FFT)

# Tensor Processing Unit

### Info
A Tensor Processing Unit (TPU) is an application specific integrated circuit (ASIC) developed by Google that was specifically designed for accelerating the deep learning training and inference processes in the cloud. More information regarding the TPU can be found [here](https://arxiv.org/abs/1704.04760). The high performance in matrix oriented computation is achieved via matrix aware hardware design and maximal throughput scheduling. For our purposes the TPU can be used to accelerate large matrix and vector computations or single digit computations for example calculating ***S*<sup>2</sup>** and **2<sup>*p*</sup> - 1** in the PRP (Probable Prime) Test.

### Limitations
TPU's are limited in their computing capability. This is primarily because of the trade of between generality and specialization. Whereas a CPU is a general purpose computational unit, the TPU is a matrix oriented, minimal latency, maximal throughput architecture. This tradeoff evidences itself in many ways: decreased precision in (floating point or integer) arithmetic, sparsely accessing memory which it is not optimized for, or the limited instructions that the TPU can utilize. Specifically, the TPU has two primary matrix instructions (as of [2017](https://arxiv.org/abs/1704.04760)) 1) multiply accumulate, 2) activation. Others are dedicated to server side housekeeping and memory operations. In total, there are 12 instructions. Specific behaviors are achieved by the XLA compiler, which creates a strategic graph to compose operations together such that they implement many of the operations practitioners have come to expect (e.g. RNN can be emulated without a loop by "unrolling" the loop into a maximum of some N loop frames)

Concretely, these limitations imply two major shortfalls. 1) carry operations cannot be achieved on TPU architecture (if they can it will be exceedingly inefficient, beneath that of a CPU) 2) precision errors necessitate longer signal lengths to account for the TPU's decreased representational capacity. Furthermore, the precision of primitive data types constitutes a trade off in speed (i.e. it exists on the pareto efficiency curve): greater precision decreases throughput and can slow down computations by 4x.

In contrast, GPUs achieve their great performance by their hierarchical design of computational units (the most "atomic" of which are termed "cores" and contain their own ALU, and map to a "thread"). Since their cores contain ALU, they maintain the generality practitioners have come to expect from a CPU, only in a SIMD, vectorized context.

### Features
We are able to utilize the computational power of TPU's by using [Tensorflow](https://www.tensorflow.org/) which is the open-source software library we use that has built-in support for TPU access so we can send the computation we want preformed and receive the result back from the TPU.

# Next Steps
This section should describe the things that weren't core deliverables for Capstone but are the next optimizations we'd make if we had more time (so others can continue our work). This section should be written last at the end of the term.