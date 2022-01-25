This page should cover some of the math behind what we're doing and how we were able to adapt a Mersenne prime search algorithm to run on a TPU.

# Math Background
This section should briefly describe the math behind the program (PRP test, algorithmic complexity of squaring a large number & modulus, complexity speedup from FFT)

# Tensor Processing Unit

### Info
A TPU is a custom application specific integrated circuit (ASIC) developed by Google that was specifically designed for accelerating the machine learning process. For our purposes the TPU can be used to accelerate large matrix and vector computations or single digit computations for example calculating ***S*<sup>2</sup>** and **2<sup>*p*</sup> - 1** in the PRP (Probable Prime) Test.

### Limitations
TPU's are limited in their computing capability such as performing high-precision arithmetic, sparsely accessing memory which it is not optimized for, or the limited instructions that the TPU can utilize.

### Features
We are able to utilize the computational power of TPU's by using [Tensorflow](https://www.tensorflow.org/) which is the open-source software library we use that has built-in support for TPU access so we can send the computation we want preformed and receive the result back from the TPU.

# Next Steps
This section should describe the things that weren't core deliverables for Capstone but are the next optimizations we'd make if we had more time (so others can continue our work). This section should be written last at the end of the term.