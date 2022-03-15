# TPU Architecture
The workhorse behind the TPU is a 128x128 [systolic array](https://en.wikipedia.org/wiki/Systolic_array) which performs matrix multiply-accumulate operations on input data. While data is fed into and stored in the TPU in float32 format, the MXU converts into and performs calculations in [bfloat16](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format), which offers the same range of values as float32 at a reduced precision. This is advantageous for machine learning, where the reduced precision does not significantly harm the acuracy of models, and in some case even reduces overfitting. However, this becomes a problem for algorithms such as the Probable Prime Test, which relies on high precision in the Fast Fourier Transform to prevent roundoff errors in floating point math. Near-float32 precision can be achieved on the TPU by running each bfloat16 calculation thrice, however this comes at a significant performance penalty (some sources claim up to an 8x slowdown when going from bfloat16 to float32). On Google Colab, the largest data types supported on the TPU are 32-bit IEEE 754 floating point values. Each TPU core has a vector processing unit which stores and performs operations on data in float32.

# Implementation

Google does not sell TPUs directly to consumers, and instead provides access via their cloud computing services. [Google Colab](https://colab.research.google.com/) offers free access to these devices for anyone with a Google account, so for accessibility we chose to implement our program to work through Google Colab. The only language which the team was familiar with which also is available for working with Colab TPUs is Python, thus the language was chosen for our implementation. We used the [JAX](https://github.com/google/jax) library which uses [XLA](https://www.tensorflow.org/xla) to JIT compile NumPy programs which can be run on hardware accelerators such as the TPU. While Tensorflow and PyTorch also offer TPU support, JAX was chosen primarily for its NumPy interface, made it easy to write expressive code in a way many members of the team with NumPy experience were already familiar with. While we chose JAX based on its language features, [existing benchmarks on ML workloads](https://cloud.google.com/blog/products/ai-machine-learning/google-breaks-ai-performance-records-in-mlperf-with-worlds-fastest-training-supercomputer) suggest the speed of Tensorflow and JAX are comparable.

Our Probable Prime Test implementation employs the [Irrational Base Discrete Weighted Transform](http://www.faginfamily.net/barry/Papers/Discrete%20Weighted%20Transforms.pdf) developed by Richard Crandall and Barry Fagin, which is currently the standard for Mersenne prime search programs. Currently the performance of the program is poor, even compared to relatively naive, CPU-based implementations of PRP. Due to issues with the precision of the TPU we spent significantly more time debugging our program than we anticipated, which left little time for optimization.

## Correctness
We have tested every known Mersenne prime from `2^5-1` through `2^4423 - 1` inclusive on the TPU, and have verified for each exponent there is at least one sufficiently large FFT length for which our program returns the correct result. We have also verified that several Mersenne numbers which are know to be composite are tested as composite by our program, but have not compared their resulting residues to those returned by existing GIMPS programs. Any incorrect results appear to come from precision issues on the TPU and disappear when using the GPU or CPU, thus we are reasonably confident our code is correct.

## Performance
On the TPU the highest exponent we have been able to test runs on average 15 ms/iteration of the PRP loop. Performance compared to other state-of-the-art programs such as cudaLucas and gpuOwl have is poor as they benefit from significant performance optimizations we were not able to implement due to time constraints, as well as limitations imposed by the LAX library.

![performance_tpuvsgpu](https://user-images.githubusercontent.com/9190155/158121152-9959de0c-6767-48e1-98fa-8a1bb7b5f052.png)

While the TPU appears to have greater overhead during the setup and compilation phase of the program, it quickly overtakes the GPU in speed for the primes we have been able to successfully test.

# Limitations

The low precision of bfloat16 presented significant challenges when running our program on the TPU. While we were able to successfully test known prime numbers with exponents well over a million on the GPU and CPU (we suspect the CPU/GPU could go much higher, these were just a sanity check), we were unable to generate correct results for known Mersenne primes larger than `2^4423 - 1`. This appears to be a limitation of the hardware as opposed to a software bug, as running the same code in Google Colab with the GPU runtime selected returned correct results.

# Future Improvements

There is a lot of potential room for improvement here as we did not get to implement all of the optimizations we had hoped. Below are the primary optimizations that we believe would yield the highest performance and viability gains.

## 64-bit Data Types
Until 64-bit data type support is added to the TPU driver API, the highest possible precision achievable on the TPU is float32, which is only possible at a significant performance reduction. Current state-of-the-art GIMPS programs rely on this precision to check wavefront exponents, which is not possible on float32. For this reason TensorPrime is currently incapable of checking wavefront exponents.

64-bit support could be either added at the driver API level or in userspace. There is no known driver API support planned at this time but the verbiage of the error message one gets when creation of 64-bit arrays on the TPU is attempted (see [this](https://github.com/google/jax/issues/9862) GitHub issue).

## Parallelization to all TPU Devices

Currently TensorPrime runs on a single TPU device, however a Colab instance offers 8 TPU devices to the user. Parallelizing our program to run on all available TPUs instead of a single device could likely result in a significant speedup if implemented correctly. The main blocker here comes from the need to share data over PCIe between all available TPUs. As with any parallelized computation the benefits of splitting computation across all devices is realized only if the speedup of performing the operation in parallel trumps the overhead of setting up the parallel computation. For the TPU, this overhead comes primarily from transferring data to and from each TPU, which takes a considerable amount of time. Data is transferred to/from TPUs via PCIe, which is significantly slower even than DRAM, so it appears that in order to see a performance benefit from applying this kind of device-level parallelization to our program we will need to write code in such a way that all of the parallelized operations happen at once to minimize the need to transfer/sync data between TPUs. JAX seems to offer limited support for this, as there are only a few [supported functions](https://jax.readthedocs.io/en/latest/jax-101/06-parallelism.html#communication-between-devices) to enable communication between devices directly.

## Custom FFT Implementation

Currently most state-of-the-art GIMPS programs roll their own FFT function to take advantage of performance optimizations tailored to their architecture and use case. After some research it appears this would likely yield benefits for TensorPrime due to the increased "under the hood" control of the algorithm. Writing a custom, TPU-oriented FFT function would likely allow us increased precision (to avoid the apparent bfloat16 limitation of the current implementation) as well as the potential for device-level parallelization.

## Carry Loop Optimization
Currently the carry step of the IBDWT is largely dependent on the CPU. The carry step is performed in roughly two phases:
1. A traversal through the loop collects any necessary overflow from each digit in the signal and stores it in a high carry bit
2. The overflow is then redistributed through the signal starting with the lowest order bits, which gives us the "free mod" step of IBDWT
This means that the value after the carry at each element in the signal depends on the result of the previous value. This is partially resolved by the "partial carry" function, but it still depends on the "rolling" of the overflow from each digit over to the next.
It may be possible to further parallelize the carry step