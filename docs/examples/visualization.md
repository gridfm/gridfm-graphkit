# Visualization & residuals example

The notebook [`examples/notebooks/visualization.ipynb`](https://github.com/gridfm/gridfm-graphkit/blob/main/examples/notebooks/visualization.ipynb) shows the two topology-based plots of `gridfm_graphkit.utils.visualization` on the IEEE 14-bus grid (`case14_ieee`):

- `visualize_quantity_heatmap`: ground truth, masked input and reconstruction of one quantity, drawn on the bus topology.
- `visualize_error`: nodal active-power residuals (power-balance error) in MW.

No model is trained or loaded: the model output is simulated as the ground truth plus Gaussian noise, so the notebook runs on CPU in a few seconds. It reads the raw data from `tests/data/case14_ieee/raw`, so run it from a clone of the repository, with `gridfm-graphkit` installed as described in the [installation guide](../install/installation.md) and Jupyter added (`pip install -e . jupyterlab`).
