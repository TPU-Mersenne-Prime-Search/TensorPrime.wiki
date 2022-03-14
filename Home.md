# About this Project

This program was developed as part of a two-term senior capstone project at Portland State University. Our goal was to develop a program which uses the Tensor Processing Unit to accelerate the Probable Prime Test, an algorithm for testing the (probable) primality of large [Mersenne numbers](https://mathworld.wolfram.com/MersenneNumber.html). Developed by Google for hardware-accelerated machine learning, the [Tensor Processing Unit](https://cloud.google.com/tpu/docs/system-architecture-tpu-vm) can outperform even high-end GPUs on many prominent ML models. The Probable Prime Test typycally employs the Fast Fourier Transform for multiplication in the frequency domain as multiplication can be performed in O(nlogn) time as oppoesd to the O(n^2) time for traditional multiplication. The FFT can be run on the TPU, thus we expected to be able to efficiently parallelize the most computationally expensive step of the algorithm. However in order to achieve its speed, the design of the TPU was hand-tailored to the domain of machine learning, and as such made some trade offs which at present prevent our program from testing meaningfully large mersenne numbers.



