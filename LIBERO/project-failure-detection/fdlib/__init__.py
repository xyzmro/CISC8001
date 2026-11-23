"""fdlib — runtime failure-detection demo library for LIBERO.

Layout
------
``config``        dataclass configuration objects (env / policy / signals / shifts)
``paths``         robust resolution of LIBERO datasets, bddl and init-state files
``data``          demonstration hdf5 loading + normalised nearest-neighbour bank
``envs``          LIBERO environment construction and observation helpers
``policies``      pluggable policy interface + an offline kNN-BC stand-in
``perturbations`` the four distribution-shift families
``features``      frozen visual encoder + density scorers
``rollouts``      rollout collection (raw per-step descriptors)
``scoring``       bank fitting, the five failure signals, split conformal
``metrics``       AUROC/AUPRC, FPR at fixed TPR, lead time, bootstrap CIs
``viz``           figures and videos ("I need visualisation")
"""

__version__ = "0.1.0"
