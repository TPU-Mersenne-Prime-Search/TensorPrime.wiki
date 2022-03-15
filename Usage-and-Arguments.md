# Supported hardware
Currently the only way to run this program is through Google Collab, any computer capable of opening a web browser, and 50Mb of free space on a google drive will be able to run this code.

Google offers a service known as Colaboratory (Colab), which allows anyone with an internet connection free access to high-performance GPU and CPU-powered Jupyter Notebooks. This service can be used to run Distributed Computing projects such as the Great Internet Mersenne Prime Search (GIMPS) for free. GIMPS can be run on an Nvidia GPU using the CUDALucas program or a CPU using the Prime95 program.

This repository contains a Jupyter Notebooks (BootstrapTensorPrime.ipynb) which serves as the entry point for the program. Below are the instructions for using this notebook.

# Usage
* open a new [Google Colab](https://colab.research.google.com/) page, select file -> open notebook
* Open the GitHub tab and sign in
* select 'TPU-Mersenne-Prime-Search/TensorPrime' -> 'BootstrapTensorPrime.ipynb' 
* Once in the colab page, be sure to Select Runtime -> Change runtime type, and select TPU.
* Information on how to mount a persistent storage device, and how to run the program follows below.

# Arguments
 - -p, --prime Sets the exponent for the mersenne prime, as the form 2^p - 1
 - --siglen The signal length to use for the IBDWT
 - -r --resume Resumes from the given save, ie "-r 0" resumes from the most recent save.

# Settings
General
 - Directory

Running settings
 - Timestamps
 - PrintIter
 - SaveIter
 - SaveCount
 - SaveCleanup
 - GECEnabled
 - GECIter

Network settings
 - UsePrimenet