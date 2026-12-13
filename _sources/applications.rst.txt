Illustrative applications
=========================

The staged tree and the evaluation protocol are not tied to one domain: any process in which
objects are followed over a fixed sequence of decision times, leave the risk set and may
experience an event can be analysed in the same way. The accompanying article illustrates the
method on four processes, each chosen to isolate one aspect of early warning on shrinking risk
sets. All of them, except the student records, run from the package alone.

Synthetic processes
-------------------

Simulated objects pass through four periods. In the *key-task process* the complete history
carries entries that only arise because an object has already left, so trees fitted in
retrospect look accurate while raising few timely alarms. In the *path processes* the task
that drives later departures depends on the period-1 cell (H) or is the same on every path (P),
which shows when history-conditioned subtrees pay off.

.. code-block:: python

   import tcdtree as tc
   data = tc.datasets.make_key_task_process(n=1000, seed=0)
   paths = tc.datasets.make_path_process(n=1000, scenario="H", seed=0)

Examples: :doc:`auto_examples/02_protocol/plot_01_retrospective_trap`,
:doc:`auto_examples/02_protocol/plot_02_matched_workload`,
:doc:`auto_examples/03_paths/plot_01_history_dependence`.

Online learning (OULAD)
-----------------------

The Open University Learning Analytics Dataset follows 32,593 registrations in seven
distance-learning modules; the policies decide 30, 60, 120 and 180 days after the start
about the registrations still enrolled, and the event is withdrawal or failure. Earlier
presentations are used for training and the 2014J presentation as hold-out. The archive is
downloaded once from the UCI Machine Learning Repository and verified by its SHA-256.

.. code-block:: python

   data = tc.datasets.load_oulad()

Example: :doc:`auto_examples/05_applications/oulad_early_warning`.

Clinical follow-up (PBC)
------------------------

The sequential primary biliary cirrhosis data of the Mayo Clinic trial (312 patients, 1945
visits) illustrate the hazard mode: log-rank splits, Kaplan–Meier cells and censoring by
transplantation or loss to follow-up. The table is bundled with the package and checked
against the version analysed in the article.

.. code-block:: python

   data = tc.datasets.load_pbcseq()

Example: :doc:`auto_examples/04_hazard/plot_01_pbc_hazard`.

Student dropout
---------------

The motivating case concerns a bachelor programme with a fixed curriculum, where each split
asks whether a course has been completed by a decision time. The pseudonymised institutional
records cannot be shared; the analysis scripts are included and run when tables of the same
structure are supplied. :doc:`auto_examples/01_basics/plot_02_event_log` shows how such tables
are built from an event log of course completions.

Recomputing the results of the article
--------------------------------------

The main comparison tables are recomputed with the package alone and printed next to the
published values:

.. code-block:: bash

   tcdtree reproduce synthetic pbc       # about one minute on four cores
   tcdtree reproduce oulad               # downloads the OULAD archive once

The ``paper/`` folder of the repository holds the complete analysis scripts. They run unchanged
on the package (through a two-line ``tcdt.py`` shim) and recompute the numbers, tables and
figures on the public data; ``paper_numbers_r3.py`` compares each of them with the manuscript.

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
  are sensitive to floating-point rounding; the article was computed on macOS (arm64). Every
  conditional-inference result, and thus every TCDT number, is platform independent.

Environment of the article: Python 3.12, numpy 2.0.2, pandas 2.2.2, scipy 1.14.1,
scikit-learn 1.6.1; the time-penalised tree in a separate Python 3.10 environment with
scikit-longitudinal 0.1.10.
