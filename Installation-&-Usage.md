# Supported hardware
Currently the only way to run this program is through Google Collab, any computer capable of opening a web browser, and 50Mb of free space on a google drive will be able to run this code.

Google offers a service known as Colaboratory (Colab), which allows anyone with an internet connection free access to high-performance GPU and CPU-powered Jupyter Notebooks. This service can be used to run Distributed Computing projects such as the Great Internet Mersenne Prime Search (GIMPS) for free. GIMPS can be run on an Nvidia GPU using the CUDALucas program or a CPU using the Prime95 program.

This repository contains two Jupyter Notebooks, a “CPU” only notebook (GoogleColabCPU.ipynb) and a “GPU and CPU” notebook (GoogleColabGPU.ipynb). The “CPU” only notebook runs Prime95, while the “GPU and CPU” notebook runs both CUDALucas and Prime95 since they can run in parallel to “crunch” more prime numbers. Each notebook makes use of Google Drive storage, which is provided to all Google accounts.


# Installation
* open a new [Google Colab](https://colab.research.google.com/) page, select file -> open notebook
* Open the GitHub tab and sign in
* select 'TPU-Mersenne-Prime-Search/TensorPrime' -> 'GoogleColabTPU.ipynb' 
* Once in the colab page, be sure to Select Runtime -> Change runtime type, and select TPU.
* Information on how to mount a persistent storage device, and how to run the program follows below.


# Usage
* Choose a Persistent Storage Option Recommend Method: Copy the source of our respective “GPU and CPU” notebook and/or “CPU” notebook, pasting them into 
  one or more new notebooks in Colab. Then, uniquely name and save the notebook(s) (Ctrl + s). Next, on the upper right, click “Connect”. Then, on the 
  far left, click “📁”, the “Mount Drive” folder button and select “CONNECT TO GOOGLE DRIVE”. Your Drive storage should automatically remount each time 
  you run the notebook(s). You may need to repeat this last part after a month. See the official video for a walkthrough.


Alternative Method:

* If Running the GPU notebook, you must enable the GPU runtime. On the upper left, click “Runtime” → “Change runtime type”, under “Hardware accelerator” 
  select “GPU” and click “SAVE”.

* Leave the default options to run anonymously. Alternatively, fill in your GIMPS/PrimeNet account user ID and set any other desired options. Each 
  instance of a notebook type needs to have a unique computer_number value. Note that the PRP worktypes can use several GiB of your Drive storage. The 
  prp_proof_power defaults to 8 for Prime95. Every lower value will halve Drive storage requirements for PRP tests, but double the certification cost. 
  Set the highest prp_proof_power value that you have available Drive storage for (see the Prime95 README for the space needed for several proof powers 
  and exponents).

Then:

* Click “▶️” to run the notebook.

* When the Notebook Disconnects – for example due to its 12-hour usage limit, idle timeouts, Google requiring your GPU type, etc. – repeat step 4 again 
  to continue where you left off. Use our Colab Autorun and Connect Firefox and Chrome add-on/extension to automate this step.


# Arguments
 - -p, --prime Sets the seed for the mersenne prime, as the form 2^p - 1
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

 # Configuration

### ID:

prime_ID -- Enter your prime ID

computer_name -- Enter your computer name

### TPU:

TPU_type_of_work -- Select what kind of CPU work you want

TPU_prp_proof_power -- Choose what power you want proof of

TPU_proof_certification_work -- check the box if you want to create certification of work

### CPU:

CPU_type_of_work -- Select what kind of CPU work you want

CPU_prp_proof_power -- Choose what power you want proof of

CPU_proof_certification_work -- check the box if you want to create certification of work

### General:

computer_number -- enter your computer number

output_type -- Select if you want to output information for TPU, CPU, or both

local_time -- Select your time zone

debug -- Select if you want to enter debug mode, and if you want to debug for TPU or CPU