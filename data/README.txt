PP-005 source data. Match panels by content because figure order varies.
comparison.csv is pp5_compare.log without the final summary.
n is the input length and residue is n modulo 6. a,b,c give optimal
three-axis counts. z is the prescribed vertical count and m1,m2,m3
are planar counts. Bround is the balanced-walk ordinate. Bbest uses
optimal three-axis counts. dP is the success probability difference
(four-direction family minus optimal three-axis code). gap is n^(5/2)
times dP, the scaled advantage ordinate. Suffixes _lo and _hi give
interval endpoints. Use the endpoints to test signs.
bands.csv gives the limiting intervals from general_lattice.log and
the outward-rounded plot bands. The index odd is min(residue,6-residue).
The .log files are reference outputs named after the CUDA sources.
