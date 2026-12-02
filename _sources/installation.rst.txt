Installation
============

.. code-block:: bash

   pip install tcdtree                  # numpy, pandas, scipy, scikit-learn, matplotlib
   pip install "tcdtree[dashboard]"     # + streamlit for the interactive dashboard
   pip install "tcdtree[all]"           # + pyarrow

The development version installs from GitHub:

.. code-block:: bash

   pip install git+https://github.com/ComplexSystemsIntelligence/tcdtree

Python 3.10 or newer is required. The PBC data are bundled; the OULAD archive (47 MB) is
downloaded once into the data folder, ``~/.cache/tcdtree`` by default or the folder named by
the environment variable ``TCDTREE_DATA``, and verified by its SHA-256.

The time-penalised tree used as a comparator in the paper needs ``scikit-learn`` 1.6 and the
fork shipped with ``scikit-longitudinal`` 0.1.10, which runs on Python 3.10 only; use a separate
environment for it (see :doc:`applications`).

Check the installation:

.. code-block:: bash

   tcdtree info
   tcdtree demo
