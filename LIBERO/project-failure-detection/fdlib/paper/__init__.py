"""Paper-scale experiment apparatus (protocol, learned policies, tables, figures).

This package turns the five tables of the paper into code:

``protocol``   experiment protocol (suites, tasks, seeds, budgets, severities)
``learned``    reduced-scale Diffusion-Policy / Flow-Matching / SmolVLA adapter
``train``      BC training of the generative policies on LIBERO demonstrations
``collect``    rollout collection (competence probe, severity tuning, shifted cells)
``analysis``   signal fitting, split-conformal calibration, ensemble, ablations
``aggregate``  pooling over seeds/suites into table-ready numbers
``tables``     LaTeX rendering of the five tables
``figures``    the visualisation of every table
"""

from fdlib.paper.protocol import Protocol, get_preset  # noqa: F401
