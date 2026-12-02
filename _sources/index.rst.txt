tcdtree: temporally consistent decision trees
=============================================

.. image:: _static/banner.png
   :alt: tcdtree
   :class: fc-banner

Early-warning systems decide about students, customers or patients while information still
arrives and the group that can be helped shrinks. **tcdtree** implements the *temporally
consistent decision tree* (TCDT): a single staged tree whose stages follow the decision times.
Each stage uses only what is known at its time, its subtrees are learned from the objects still
undecided and at risk, and its cells raise the alarm, defer the decision or clear the object.
Every object follows one rule that can be read in the order of time. In *hazard mode* the same
tree, with log-rank splits and Kaplan–Meier cells, is a discrete-time survival model for
censored follow-up that reduces to the Kaplan–Meier estimator without splits.

The method is a choice for its structure — when the decision path matters to the user — rather
than for accuracy. The package therefore comes with the evaluation protocol that makes the price
of this structure measurable: alarms count only while the object is at risk, lead times are
measured on the calendar, policies are compared at matched alarm workloads and trained only on
labels known at deployment.

.. code-block:: bash

   pip install tcdtree            # add [dashboard] for the interactive dashboard

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Concepts
      :link: concepts
      :link-type: doc

      Decision times, risk sets and state tables; the staged induction; warning and
      hazard mode; non-anticipation and the two clocks of deployment.

   .. grid-item-card:: Example gallery
      :link: auto_examples/index
      :link-type: doc

      From a first tree and an event log to the retrospective trap, matched workloads,
      history-dependent processes, censored hazards and OULAD.

   .. grid-item-card:: Evaluation protocol
      :link: protocol
      :link-type: doc

      Timely and ahead sensitivity, calendar lead, workload, reference policies,
      clustered bootstrap and paired differences.

   .. grid-item-card:: Dashboard
      :link: dashboard
      :link-type: doc

      Fit, read and compare trees interactively on the paper's data or on your own
      event log.

   .. grid-item-card:: Illustrative applications
      :link: applications
      :link-type: doc

      Synthetic processes, online learning, clinical follow-up and student dropout,
      and how the results of the article are recomputed.

   .. grid-item-card:: API reference
      :link: api/index
      :link-type: doc

      The staged tree, conditional-inference growth, staged data, policies, measures,
      hazard mode, data sets and figures.

.. toctree::
   :maxdepth: 1
   :hidden:

   installation
   concepts
   protocol
   auto_examples/index
   dashboard
   applications
   api/index
   citing
   changelog
