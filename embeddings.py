import os
import argparse
from utils import *

def parameter_input():
    parser = argparse.ArgumentParser(description='PhaGC-LM gene context aware embedding generation')
    parser.add_argument('input', help='Path to the phage genome fasta file (regrading one entry as one genome)')
    parser.add_argument('-o', '--output', help='Path to output directory (default:"./result")', default=f'{os.getcwd()}/result')
    parser.add_argument('-g', '--gpu_id', help='Give the ID of the GPU you want to use, only support single GPU, default:use CPU', default=None)
    parser.add_argument('-b', '--batch_size', type=int, help='Batch size for ESM-2 embedding generation', default=2)
    parser.add_argument('-t', '--threads', type=int, help='Threads for mmseqs2', default=8)
    args = parser.parse_args()
    return args 

args = parameter_input()
gpu = args.gpu_id
threads = args.threads
batch_size = args.batch_size
output = args.output
if output[-1] == '/':
    output = output[:-1]

if os.path.exists(output) is False:
    subprocess.call([f"mkdir {output}"], shell=True)

number = split_seq(args.input, output)

prodigal_run(number, output)

process_raw_prodigal(number, output)

run_mmseqs(number, output, threads)

run_token_generation(number, output)

get_pt_files(number, output, batch_size, gpu)

predict_embeddings(number, output, gpu)
