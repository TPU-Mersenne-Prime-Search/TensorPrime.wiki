# TPU Architecture
The workhorse behind the TPU is a 128x128 [systolic array](https://en.wikipedia.org/wiki/Systolic_array) which performs matrix multiply-accumulate operations on input data. While data is fed into and stored in the TPU in float32 format, the MXU converts into and performs calculations in [bfloat16](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format), which offers the same range of values as float32 at a reduced precision. This is advantageous for machine learning, where the reduced precision does not significantly harm the acuracy of models, and in some case even reduces overfitting. However, this becomes a problem for algorithms such as the Probable Prime Test, which relies on high precision in the Fast Fourier Transform to prevent roundoff errors in floating point math. Near-float32 precision can be achieved on the TPU by running each bfloat16 calculation thrice, however this comes at a significant performance penalty (some sources claim up to an 8x slowdown when going from bfloat16 to float32).

The low precision of bfloat16 presented significant challenges when running our program on the TPU. While we were able to successfully test known prime numbers with exponents well over a million on the GPU and CPU (we suspect the CPU/GPU could go much higher, these were just a sanity check), we were unable to generate correct results for known Mersenne primes larger than `2^4423 - 1`. This appears to be a limitation of the hardware as opposed to a software bug, as running the same code in Google Colab with the GPU runtime selected returned correct results.

# Implementation

Google does not sell TPUs directly to consumers, and instead provides access via their cloud computing services. [Google Colab](colab.research.google.com/) offers free access to these devices for anyone with a Google account, so for accessibility we chose to implement our program to work through Google Colab. The only language easily available for working with Colab TPUs is Python, thus the language was chosen for our implementation. We used the [JAX](https://github.com/google/jax) library which uses [XLA](https://www.tensorflow.org/xla) to JIT compile NumPy programs which can be run on hardware accelerators such as the TPU. While Tensorflow and PyTorch also offer TPU support, JAX's NumPy interface made it easy to write expressive code in a way many members of the team with NumPy experience were already familiar with.

Our Probable Prime Test implementation employs the [Irrational Base Discrete Weighted Transform](http://www.faginfamily.net/barry/Papers/Discrete%20Weighted%20Transforms.pdf) developed by Richard Crandall and Barry Fagin, which is currently the standard for Mersenne prime search programs. Currently the performance of the program is poor, even compared to relatively naive, CPU-based implementations of PRP. Due to issues with the precision of the TPU we spent significantly more time debugging our program than we anticipated, which left little time for optimization.

# Limitations



# Future Improvements

There is a lot of potential room for improvement here as we did not get to implement all of the optimizations we had hoped. Below are the primary optimizations that we believe would yield the highest performance and viability gains.

## Parallelization to all TPU Devices
Currently TensorPrime runs on a single TPU device, however a Colab instance offers 8 TPU devices to the user. Parallelizing our program to run on all available TPUs instead of a single device could likely result in a significant speedup if implemented correctly. This ended up 

### Custom FFT Implementation

## 64-bit Data Types
# Tensor Processing Unit


