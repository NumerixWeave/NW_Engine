# Larger inputs for three NumerixWeave demos

`mkinputs.py` builds a larger input and a matching config for three NumerixWeave demos, beside the shipped ones: FEM 25 widened to N x N cells at the same h; FFT 06 plain weave at n^3 voxels with the same physical cell; FEM 04b by k x k x k subdivision of the shipped hexahedral mesh with boundary sets carried over (the subdivision keeps the shipped mesh's facets on the notch).

```
NW_PUBLIC=<NumerixWeave public tree> python mkinputs.py {fem25 [--lateral N] | fft06 [--n N] | fem04b [--k K]}
```

Needs NumPy and meshio. It writes into the NumerixWeave tree it is given and does not overwrite existing files.
