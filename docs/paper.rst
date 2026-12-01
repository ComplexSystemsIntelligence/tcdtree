Reproducing the paper
=====================

The main comparison tables of the paper are recomputed with the package alone and printed next
to the published values:

.. code-block:: bash

   tcdtree reproduce synthetic pbc       # about one minute on four cores
   tcdtree reproduce oulad               # downloads the OULAD archive once

The ``paper/`` folder of the repository holds the complete analysis scripts. They run unchanged on
the package (through a two-line ``tcdt.py`` shim) and recompute the numbers, tables and figures on
the public data; ``paper_numbers_r3.py`` compares each of them with the manuscript. The
student-dropout case uses pseudonymised institutional records that cannot be shared; its scripts
are included and run when the tables are supplied.

Validation
----------

* The split selection reproduces ``partykit::ctree`` (R, version 1.2-29) on the 40 cross-check
  data sets: same split variables, node and child sizes in all 73 splits (test suite).
* The package reproduces, decision for decision, the module with which the published results were
  computed, on the synthetic processes, PBC and OULAD (test suite and ``paper/``).
* With the complete scripts of ``paper/``, 424 numbers of the manuscript were recomputed on Linux
  x86_64 and matched; 17 differed in the third decimal, all of them results of the logistic and
  random-forest cascades or of the logistic hazard model (the rest concern the private student data
  and the capacity-matched runs). scikit-learn's random forests and logistic regressions can move
  single objects across the threshold between hardware platforms, because tree building and BLAS
  are sensitive to floating-point rounding; the paper was computed on macOS (arm64). Every
  conditional-inference result, and thus every TCDT number, is platform independent.

Environment of the paper: Python 3.12, numpy 2.0.2, pandas 2.2.2, scipy 1.14.1,
scikit-learn 1.6.1; the time-penalised tree in a separate Python 3.10 environment with
scikit-longitudinal 0.1.10.
