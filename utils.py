from Bio import SeqIO
import torch
import esm
import subprocess
import models
import os
import sys
import re


def split_seq(file, output):
    if os.path.exists(f"{output}/split_seq"):
        subprocess.call([f"rm -r {output}/split_seq"], shell=True)
    subprocess.call([f"mkdir {output}/split_seq"], shell=True)
    i = 0
    fo_a = open(f"{output}/name.txt", "w")
    for seq in SeqIO.parse(file, "fasta"):
        fo = open(f"{output}/split_seq/{i}.fna", 'w')
        fo.write(f">{i}\n{str(seq.seq)}\n")
        fo_a.write(f"{seq.id}\n")
        fo.close()
        i += 1
    fo_a.close()
    return i

def prodigal_run(number, output):
    if os.path.exists(f"{output}/prodigal"):
        subprocess.call([f"rm -r {output}/prodigal"], shell=True)
    subprocess.call([f"mkdir {output}/prodigal"], shell=True)
    for i in range(number):
        ret = subprocess.call([f"prodigal -q -f gff -p meta -i {output}/split_seq/{i}.fna -o {output}/prodigal/{i}.gff -a {output}/prodigal/{i}.faa -d {output}/prodigal/{i}.fna"], shell=True)
        if ret != 0:
            sys.exit("Error: prodigal error")

def process_raw_prodigal(number, output):
    for i in range(number):
        faa_file = f"{output}/prodigal/{i}.faa"
        gff_file = f"{output}/prodigal/{i}.gff"
        aa_file = f"{output}/prodigal/{i}.aa"
        mt_file = f"{output}/prodigal/{i}.mt"
        strand_by_id = {}
        with open(gff_file, "r") as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) != 9 or fields[2] != "CDS":
                    continue
                attributes = {}
                for item in fields[8].split(";"):
                    if "=" in item:
                        key, value = item.split("=", 1)
                        attributes[key] = value
                strand_by_id[attributes["ID"]] = fields[6]
        proteins = []
        strands = []
        for record in SeqIO.parse(faa_file, "fasta"):
            partial = re.search(r"partial=(\d+)", record.description)
            if partial is None or partial.group(1) != "00":
                continue
            protein_id = re.search(r"\bID=([^;\s]+)", record.description).group(1)
            if protein_id not in strand_by_id:
                raise ValueError(f"Protein {protein_id} is missing from {gff_file}")
            strand = strand_by_id[protein_id]
            if strand not in ("+", "-"):
                raise ValueError(f"Invalid strand '{strand}' for protein {protein_id}")
            proteins.append(str(record.seq).rstrip("*"))
            strands.append(strand)
        with open(aa_file, "w") as aa, open(mt_file, "w") as mt:
            for j, (protein, strand) in enumerate(zip(proteins, strands), start=1):
                aa.write(f">{i}_{j}\n{protein}\n")
                mt.write(f"{0 if strand == '+' else 1}\n")

def run_mmseqs(number, output, threads):
    if os.path.exists(f"{output}/mmseqs"):
        subprocess.call([f"rm -r {output}/mmseqs"], shell=True)
    subprocess.call([f"mkdir {output}/mmseqs"], shell=True)
    subprocess.call([f"mkdir {output}/mmseqs/db"], shell=True)        
    for i in range(number):
        ret = subprocess.call([f"mmseqs createdb {output}/prodigal/{i}.aa {output}/mmseqs/db/query"], shell=True)
        if ret != 0:
            sys.exit("Error: mmseqs error")
        ret = subprocess.call([f"mmseqs search --threads {threads} {output}/mmseqs/db/query {sys.path[0]}/database/db {output}/mmseqs/db/result {output}/mmseqs/db/tmp --max-seqs 1 -e 1e5 -c 0 -s 10"], shell=True)
        if ret != 0:
            sys.exit("Error: mmseqs error")
        ret = subprocess.call([f'mmseqs convertalis {output}/mmseqs/db/query {sys.path[0]}/database/db {output}/mmseqs/db/result {output}/mmseqs/{i}_result.txt --format-output "query,target"'], shell=True)
        if ret != 0:
            sys.exit("Error: mmseqs error")
        subprocess.call([f"rm -r {output}/mmseqs/db/*"], shell=True)  

def run_token_generation(number, output):
    for i in range(number):
        aa_file = f"{output}/prodigal/{i}.aa"
        result_file = f"{output}/mmseqs/{i}_result.txt"
        token_file = f"{output}/mmseqs/{i}.txt"
        token_by_protein = {}
        with open(result_file, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                query, target = line.rstrip("\n").split("\t")[:2]
                token_by_protein[query] = int(target.split(".", 1)[0])
        with open(token_file, "w") as fo:
            for record in SeqIO.parse(aa_file, "fasta"):
                fo.write(f"{token_by_protein.get(record.id, 2)}\n")

def get_pt_files(number, output, batch_size, gpu):
    if os.path.exists(f"{output}/data"):
        subprocess.call([f"rm -r {output}/data"], shell=True) 
    subprocess.call([f"mkdir {output}/data"], shell=True)
    subprocess.call([f"mkdir {output}/data/dir"], shell=True)
    subprocess.call([f"mkdir {output}/data/token"], shell=True)
    subprocess.call([f"mkdir {output}/data/esm2"], shell=True)
    for i in range(number):
        with open(f"{output}/mmseqs/{i}.txt", "r") as f:
            token_tensor = torch.tensor([int(line) for line in f], dtype=torch.long)
        torch.save(token_tensor, f"{output}/data/token/{i}.pt")
        with open(f"{output}/prodigal/{i}.mt", "r") as f:
            dir_tensor = torch.tensor([int(line) for line in f], dtype=torch.long)
        torch.save(dir_tensor, f"{output}/data/dir/{i}.pt")
    device = torch.device(f"cuda:{gpu}" if gpu is not None else "cpu")
    esm2, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    esm2 = esm2.to(device)
    esm2.eval()
    batch_converter = alphabet.get_batch_converter()
    with torch.no_grad():
        for i in range(number):
            proteins = []
            for record in SeqIO.parse(f"{output}/prodigal/{i}.aa", "fasta"):
                sequence = str(record.seq).replace("J", "X")
                proteins.append((record.id, sequence))
            batch_embeddings = []
            for start in range(0, len(proteins), batch_size):
                batch = proteins[start: start + batch_size]
                _, _, batch_tokens = batch_converter(batch)
                batch_tokens = batch_tokens[:, :1024].to(device)
                representations = esm2(batch_tokens, repr_layers=[33], return_contacts=False)["representations"][33]
                mask = batch_tokens > 2
                token_counts = mask.sum(dim=1, keepdim=True)
                embeddings = (representations * mask.unsqueeze(-1)).sum(dim=1) / torch.sqrt(token_counts)
                batch_embeddings.append(embeddings.cpu())
            if batch_embeddings:
                embeddings = torch.cat(batch_embeddings, dim=0)
            else:
                embeddings = torch.empty((0, 1280))
            torch.save(embeddings, f"{output}/data/esm2/{i}.pt")

def predict_embeddings(number, output, gpu):
    if os.path.exists(f"{output}/embeddings"):
        subprocess.call([f"rm -r {output}/embeddings"], shell=True) 
    subprocess.call([f"mkdir {output}/embeddings"], shell=True)
    device = torch.device(f"cuda:{gpu}" if gpu is not None else "cpu")
    model = models.phage_glm_head(13370, 1280, 20, 6)
    model = model.to(device)
    model.load_state_dict(torch.load(f"{sys.path[0]}/model.pt", map_location=device), strict=False)
    with torch.no_grad():
        model.eval()
        for i in range(number):
            embeddings = torch.load(f'{output}/data/esm2/{i}.pt').unsqueeze(0).to(device, non_blocking=True)
            tokens = torch.load(f'{output}/data/token/{i}.pt').unsqueeze(0).to(device, non_blocking=True)
            dirs = torch.load(f'{output}/data/dir/{i}.pt').unsqueeze(0).to(device, non_blocking=True)
            predicts = model.get_embedding(embeddings, tokens, dirs).cpu().squeeze(0)
            torch.save(predicts, f"{output}/embeddings/{i}.pt")

def likelihood(number, output, gpu):
    device = torch.device(f"cuda:{gpu}" if gpu is not None else "cpu")
    model = models.phage_glm_head(13370, 1280, 20, 6)
    model = model.to(device)
    model.load_state_dict(torch.load(f"{sys.path[0]}/model.pt", map_location=device), strict=False)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    with torch.no_grad():
        model.eval()
        all_re = []
        fo1 = open(f'{output}/likelihood.txt', 'w')
        for i in range(number):
            embeddings = torch.load(f'{output}/data/esm2/{i}.pt').unsqueeze(0).to(device, non_blocking=True)
            dirs = torch.load(f'{output}/data/dir/{i}.pt').unsqueeze(0).to(device, non_blocking=True)
            tokens = torch.load(f'{output}/data/token/{i}.pt').unsqueeze(0).to(device, non_blocking=True)
            predicts = model.get_embedding(embeddings, tokens, dirs).cpu().squeeze(0).mean(0)
            all_re.append(predicts)
            all_loss = 0
            length = tokens.shape[1]
            for j in range(length):
                tokens1 = tokens.clone()
                tokens1[0, j] = 1
                embeddings1 = embeddings.clone()
                embeddings1[0, j] = 0
                predicts = model(embeddings1, tokens1, dirs)
                loss = criterion(predicts[:, j], tokens[:, j])
                all_loss += loss.item()
            fo1.write(f"{all_loss/length}\n")
        fo1.close()
        torch.save(torch.stack(all_re, dim=0), f"{output}/embedding.pt")

