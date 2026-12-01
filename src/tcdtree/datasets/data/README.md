# Bundled data

`pbcseq.csv.gz` — sequential data of the Mayo Clinic trial in primary biliary cirrhosis
(312 patients, 1945 visits; Murtaugh et al. 1994, *Hepatology* 20:126–134), as distributed
with the R package `survival` (Therneau and Grambsch 2000) and copied unchanged from the
Rdatasets collection (https://github.com/vincentarelbundock/Rdatasets, `csv/survival/pbcseq.csv`).
`tcdtree.datasets.load_pbcseq_table` checks the table against the SHA-256 fingerprint of the
table analysed in the paper. The data remain under the terms of their source.

The OULAD archive is not bundled; `tcdtree.datasets.load_oulad` downloads it once from the
UCI Machine Learning Repository (data set 349, CC BY 4.0) and verifies its SHA-256.
