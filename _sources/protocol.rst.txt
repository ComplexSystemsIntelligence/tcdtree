Evaluation protocol
===================

Accuracy computed at the end of the observation window rewards an alarm irrespective of whether
the object was still present when the alarm could have been raised. tcdtree evaluates every
policy on the same objects with measures that respect the timing of information.

Measures
--------

* **Timely sensitivity** — share of events flagged no later than the last decision time at which
  the object was still at risk; **ahead sensitivity** — flagged at an earlier decision time
  (:func:`~tcdtree.timeliness_metrics`).
* **Lead** — calendar time from the decision at which the alarm was raised to the event, and the
  share of events flagged at least :math:`d` time units ahead (:func:`~tcdtree.lead_time_metrics`).
* **Alarm workload** — share of objects flagged (:func:`~tcdtree.alarm_rate`).
* **Event fate** — flagged while at risk, only after leaving, or never (:func:`~tcdtree.event_fate`,
  :func:`tcdtree.viz.plot_fate`).
* **Size** — splits, rules of the policy written as one tree, tests applied per object
  (:func:`~tcdtree.structure_tcdt`, :func:`~tcdtree.structure_cascade`).
* **Hazard predictions** — interval Brier score with inverse probability of censoring weights,
  skill relative to the life table, concordance, calibration (:func:`~tcdtree.score_hazards`).

Reference policies
------------------

:func:`~tcdtree.run_policies` fits and evaluates the TCDT together with the landmark and filtered
tree cascades, landmark survival trees, logistic and forest cascades, the first-stage tree, and an
unconstrained tree fitted on the retrospective table, applied at the end of the window and online
(an object descends while the variable of the next split has been observed for it).

Splits, resampling and matched workloads
----------------------------------------

Use a temporal hold-out where the data have a calendar and repeated cross-validation otherwise
(:func:`~tcdtree.repeated_cv`). Train only on objects whose labels were resolved when the model
would have been fitted. On a hold-out, intervals come from bootstrap resamples of the test objects,
clustered where objects belong to groups (:func:`~tcdtree.bootstrap_weights`); differences between
policies are paired (:func:`~tcdtree.paired_differences`) and are not tests of equivalence. A fixed
threshold gives each policy a different workload; :func:`~tcdtree.choose_tau_for_capacity` picks
the threshold for a target workload by cross-validation on the training objects only.
