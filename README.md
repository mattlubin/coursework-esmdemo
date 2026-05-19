# ESM-2 Protein Explorer

## What is this

An interactive Streamlit app for exploring what Meta's ESM-2 protein language model has learned about 27 proteins spanning the tree of life.

For each protein, every amino acid position was masked one at a time and ESM-2 was asked to predict what belongs there. The results reveal which positions are evolutionarily locked in and which ones have room to vary.

## How this was made

I picked 27 "famous" proteins across the tree of life and downloaded each one's amino acid sequence from [UniProt](https://www.uniprot.org) (the standard protein sequence database) along with some identifying info (like the name of the protein and the species it belongs to).

I then fed each sequence to [ESM-2](https://huggingface.co/facebook/esm2_t33_650M_UR50D), a 650-million-parameter protein language model from Meta AI, hosted on HuggingFace. ESM-2 was trained on over 250 million protein sequences from every branch of life, so it has learned the patterns and "grammar" of how proteins are built. For the analysis, I used a technique called a **masked marginal scan**: go through every position in the protein one at a time, hide that amino acid, and ask the model to predict what should be there. The model returns a probability distribution over all 20 possible amino acids. It also computes how confident it was (wild-type probability) and how uncertain it was (entropy). The code to do this is mostly available as-is on HuggingFace, and I used Google Colab to read my UniProt sequencing files and save .json objects with all of this data from ESM-2 associated with each protein. (Through Google Colab, I was able to do this on the T4 GPU for free and it just took a few minutes for all 27 proteins).

The Streamlit app then loads these precomputed results from the .json objects and lets you explore them interactively by rendering pretty charts. It can be run locally; it does not exist on any web server. 

## What the App Shows

### The Protein Catalog

A table of all 27 proteins with their source organism, domain of life (Universal, Bacteria, Archaea, Eukarya), sequence length, and UniProt accession.

### Line Plots (multi-protein)

Select any number of proteins in the sidebar to overlay on two charts:

- **Entropy by position** — how uncertain the AI was at each position. Low entropy = the AI is confident only one amino acid works (highly conserved). High entropy = many amino acids could fit (flexible).
- **Wild-type probability by position** — the probability ESM-2 assigned to the amino acid that actually exists in the reference organism. Dips indicate positions where the natural residue surprised the model.

The x-axis can be toggled between **absolute position** (amino acid number) and **relative position** (percentage of sequence length), which is useful for comparing proteins of different lengths side by side.

When multiple proteins are selected, a summary table shows each protein's average AI confidence, average flexibility, most locked-in position, and most surprising position.

### Heatmap (single protein)

A 20-row heatmap showing ESM-2's full probability distribution over all 20 amino acids at every position. Bright cells = the model thinks that amino acid is a strong fit. A position slider lets you zoom into regions of interest.

### Notable Positions (single protein)

Tables highlighting the 10 most critical positions (lowest entropy) and 10 most surprising positions (lowest wild-type probability) for the selected protein.

## Project Structure

```
ds4bioAI-capstone/
  streamlit_app.py              # the app code
  requirements.txt              # must be installed to run
  .streamlit/config.toml        # to run locally
  sequences/                    # FASTA files from UniProt
  data/                         # precomputed JSON results
```

## Requirements

- Python 3.10+
- For the viewer: `streamlit`, `pandas`, `numpy`, `plotly`
- For running the scan locally: `torch`, `transformers`, `tqdm`