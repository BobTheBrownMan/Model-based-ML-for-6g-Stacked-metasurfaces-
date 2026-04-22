# Deep Unfolding for Stacked Intelligent Metasurface Optimisation

Python/PyTorch implementation of a deep-unfolded projected gradient descent solver for phase optimisation in Stacked Intelligent Metasurfaces (SIM), developed for King's College London 6CCE3EGS Individual Project.

## Running

```bash
pip install -r requirements.txt
python sim_unfolding.py
```

Produces three figures (`comparison.png`, `layer_sweep.pdf`, `discrete_phase.pdf`) alongside printed metrics for iteration-matched comparison, wall-clock timing, layer-count sweep, and discrete phase quantisation.

## Key result

The deep-unfolded solver (K=10 iterations, 10 learnable scalar step sizes) achieves the same precoding loss as fully-converged Adam optimisation (K=200 iterations), yielding a 21.9× real-world speedup. This makes real-time SIM phase optimisation feasible within 6G's millisecond-scale channel coherence budget for the first time.

## Author

Syed Hamza Shah, K23091111
Department of Engineering, King's College London