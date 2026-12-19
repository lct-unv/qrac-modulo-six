# A modulo-six law for single-qubit random access codes

Numerical data and verification code for the comparison of measurement geometries in single-qubit quantum random access codes (QRACs).

## Figure data

- [comparison.csv](data/comparison.csv) contains one row for each input length from 12 through 125. Plot `gap` against `n` for the scaled success advantage and `Bround` against `n` for the balanced three-axis walk.
- [bands.csv](data/bands.csv) gives the limiting intervals and displayed bands by residue modulo six.
- [Column definitions](data/README.txt) explain the counts, interval endpoints and reference outputs.

The scaled advantage is positive for 95 input lengths and negative for the 19 lengths congruent to 3 modulo 6. A negative value concerns the tested four-direction family only. It does not establish global optimality of a three-axis code.

## Reproduce the two main numerical checks

From the repository root, with Bash, CUDA 12.4 and one NVIDIA H20, run

```bash
bash code/replay.sh
```

The script builds pp5_bounds and pp5_compare with nvcc for sm_90 and compares their outputs byte for byte with the logs in [data](data/). The comparison reads [third_verify.log](data/third_verify.log) as input. Different toolchains may change the printed digits.

To run an individual supporting calculation from the repository root, set job to one of general_lattice, third_scan, third_verify, odd_int, odd_safe or odd_review.

```bash
job=general_lattice
nvcc -std=c++17 -O3 -arch=sm_90 --fmad=false "code/$job.cu" -o "$job"
"./$job" > "$job.new"
diff -u "data/$job.log" "$job.new"
```

## Draw the figures

Run `pdflatex code/figures.tex` from the repository root with TikZ and plotmarks installed. The two plots use the coordinates embedded in [figures.tex](code/figures.tex).
