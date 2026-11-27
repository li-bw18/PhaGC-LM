# PhaGC-LM (Phage gene context language model) #
 
## Description ##

A BERT-style model which learns phage gene context information.

## Functions ##

### For personal analysis ###
(1) Input phage genomes/contigs, generate files for model input (preprocess.py)

### For protein functional annotation ###
(2) Input phage genomes/contigs, generate gene context aware embeddings for all proteins(genes), gene ORF information is predicted by Prodigal (embeddings.py)

### For genome analysis ###
(3) Input phage genomes/contigs, generate MLM pesudo likelihood + average pooling genome embedding for this sequence (likelihood.py) 

## Steps to predict ##

### Step 1: prepare the environment ###

(1) Download the PhaGC-LM model from github

`git clone https://github.com/li-bw18/PhaGC-LM.git`

(2) Go to the directory of PhaGC-LM

`cd PhaGC-LM` (for example)

(3) Create a new conda environment 

`conda create -n phagclm`

(4) Enter the conda environment 

`conda activate phagclm`

(5) Install the following software

a. pytorch: 

If you want to use the CPU version, please run `pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.

If you want to use the GPU version, please go to https://pytorch.org/get-started and get the pip install command according to your device and demand.

b. fair-esm: `pip install fair-esm`

c. biopython/prodigal/mmseqs: `conda install -c bioconda biopython prodigal mmseqs2=13.45111`

### Step 2: download the model and database (only support 6layers stage2 model, see the manuscript for more information) ###

(1) Download the model (The working path is still 'PhaGC-LM')

`wget -c https://zenodo.org/records/12797951/files/database.tar.gz`

`wget -c https://zenodo.org/records/12797951/files/model.pt.gz` 

(2) Unpack the file

`tar xzvf database.tar.gz`

`gunzip model.pt.gz`

### Step 3: prediction ###

(1) Preparations

Your phage genomes/contigs in a fasta file (path: ???.fasta).

(2a) Data preparation run

```
usage: preprocess.py [-h] [-o OUTPUT] [-g GPU_ID] [-b BATCH_SIZE] [-t THREADS] input

PhaGC-LM data preprocess

positional arguments:
  input                 Path to the phage genome fasta file (regrading one entry as one genome)

options:
  -h, --help            show this help message and exit
  -o OUTPUT, --output OUTPUT
                        Path to output directory (default:"./result")
  -g GPU_ID, --gpu_id GPU_ID
                        Give the ID of the GPU you want to use, only support single GPU, default:use CPU
  -b BATCH_SIZE, --batch_size BATCH_SIZE
                        Batch size for ESM-2 embedding generation
  -t THREADS, --threads THREADS
                        Threads for mmseqs2
```

Output files and directories in the result directory (Default is ./result):

   **data/**: The data for model input (including ESM2 embedding, gene direction tokens, protein family tokens)

   **mmseqs/**: MMseqs2 results (not important)

   **prodigal/**: Prodigal results (not important)

   **split_seq/**: Sequence split results (not important)

   **name.txt**: Accession IDs (not important)

(2b) Gene context aware embedding run

```
usage: embeddings.py [-h] [-o OUTPUT] [-g GPU_ID] [-b BATCH_SIZE] [-t THREADS] input

PhaGC-LM gene context aware embedding generation

positional arguments:
  input                 Path to the phage genome fasta file (regrading one entry as one genome)

options:
  -h, --help            show this help message and exit
  -o OUTPUT, --output OUTPUT
                        Path to output directory (default:"./result")
  -g GPU_ID, --gpu_id GPU_ID
                        Give the ID of the GPU you want to use, only support single GPU,
                        default:use CPU
  -b BATCH_SIZE, --batch_size BATCH_SIZE
                        Batch size for ESM-2 embedding generation
  -t THREADS, --threads THREADS
                        Threads for mmseqs2
```

Output files and directories in the result directory (Default is ./result):

   **data/**: The data for model input (including ESM2 embedding, gene direction tokens, protein family tokens)

   **embeddings/**: The gene context aware embeddings (indice start from 0, accession ids see "name.txt", the same order)

   **mmseqs/**: MMseqs2 results (not important)

   **prodigal/**: Prodigal results (not important)

   **split_seq/**: Sequence split results (not important)

   **name.txt**: Accession IDs (store accession IDs of the sequences sequentially, matching the IDs starting from 0 to the indices in the data)


(2c) Likelihood and genome embedding run

```
usage: likelihood.py [-h] [-o OUTPUT] [-g GPU_ID] [-b BATCH_SIZE] [-t THREADS] input

PhaGC-LM genome likelihood and embedding generation

positional arguments:
  input                 Path to the phage genome fasta file (regrading one entry as one genome)

options:
  -h, --help            show this help message and exit
  -o OUTPUT, --output OUTPUT
                        Path to output directory (default:"./result")
  -g GPU_ID, --gpu_id GPU_ID
                        Give the ID of the GPU you want to use, only support single GPU,
                        default:use CPU
  -b BATCH_SIZE, --batch_size BATCH_SIZE
                        Batch size for ESM-2 embedding generation
  -t THREADS, --threads THREADS
                        Threads for mmseqs2
```

Output files and directories in the result directory (Default is ./result):

   **data/**: The data for model input (including ESM2 embedding, gene direction tokens, protein family tokens)

   **mmseqs/**: MMseqs2 results (not important)

   **prodigal/**: Prodigal results (not important)

   **split_seq/**: Sequence split results (not important)

   **name.txt**: Accession IDs (store accession IDs of the sequences sequentially, matching the IDs starting from 0 to the indices in the data)

   **embedding.pt**: Tensor genome embedding (averaged pooling), one line for one sequence (accession ids see "name.txt", the same order)

   **likelihood.txt**: MLM pesudo likelihood, one line for one sequence (accession ids see "name.txt", the same order)

(3) Here are the recommended "batch size" for different single GPU. However, please note that since all tests were conducted on a 48GB NVIDIA A40, it may not be that accurate. It is recommended to test it again by yourself.

| BATCH SIZE | GPU memory  | GPU type        |
|------------|-------------|-----------------|
| 96         | <24GB       | 3090/4090 24GB  |
| 128        | <32GB       | V100 32GB       |
| 160        | <40GB       | A100 40GB       |
| 192        | <48GB       | A40 48GB        |
