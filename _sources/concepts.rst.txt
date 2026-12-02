Concepts
========

This page explains the objects of the package in the order in which they are used: decision
times and risk sets, state tables, the staged tree and its induction, the two modes, and the
property that alarms cannot use the future.

Decision times, risk sets and state tables
------------------------------------------

Objects are followed over decision times :math:`t_1 < t_2 < \dots < t_K`. Object :math:`i` is
under observation up to its last decision time :math:`L_i`; afterwards it has left, either
because the event of interest has happened or for another reason. The *risk set* at :math:`t_k`
collects the objects that can still be acted upon,

.. math::

   \mathcal{R}_k = \{\, i : L_i \ge k \,\}, \qquad \mathcal{R}_1 \supseteq \mathcal{R}_2 \supseteq \dots \supseteq \mathcal{R}_K .

For every :math:`i \in \mathcal{R}_k` a state vector :math:`\mathbf{x}_i(t_k)` summarises what is
known at :math:`t_k`; it is obtained from an event log by keeping, for each variable, the last
record available by :math:`t_k`. In tcdtree the state tables are a list of DataFrames, ``X[k-1]``
holding one row per object of :math:`\mathcal{R}_k`, or a :class:`~tcdtree.StagedData`, which can
be built from an event log with :meth:`~tcdtree.StagedData.from_event_log`.

A conventional analysis needs one row per object and has to fill the cells of objects that have
left (:meth:`~tcdtree.StagedData.retrospective_table`); whatever convention is used, the filled
values are a consequence of the departure. The staged construction never needs them.

The staged tree
---------------

A temporally consistent decision tree is a single binary tree organised in :math:`K` stages. The
splits of stage :math:`k` test components of :math:`\mathbf{x}(t_k)` only. Every cell :math:`c` of
stage :math:`k` carries its training objects :math:`\mathcal{M}_c`, its risk
:math:`\hat\pi_c = |\mathcal{M}_c|^{-1} \sum_{i \in \mathcal{M}_c} y_i` and an action:

* **flag** if :math:`\hat\pi_c \ge \tau` — the alarm is raised at :math:`t_k` and the decision is final;
* **defer** if :math:`\hat\pi_c < \tau` and :math:`k < K` — the decision waits for :math:`t_{k+1}`;
* **clear** if :math:`\hat\pi_c < \tau` and :math:`k = K`.

Below every defer cell a subtree of stage :math:`k+1` is grown on
:math:`\mathcal{M}_c \cap \mathcal{R}_{k+1}`, the objects that were neither flagged nor lost in the
meantime. Because each deferred cell receives its own subtree, the rule applied at :math:`t_2`
may depend on the path an object took at :math:`t_1`.

Within a stage the tree is grown by conditional inference: each variable is tested for association
with the target with :math:`T_j = (|\mathcal{M}|-1) r_j^2`, asymptotically :math:`\chi^2_1`; the
p-values are adjusted for the number of variables tested, the node is split only if the smallest
adjusted p-value is below :math:`\alpha`, and the selected variable is cut where the same
statistic is largest. The implementation selects the same splits as ``partykit::ctree``.

.. code-block:: python

   model = tc.TCDT(alpha=0.05, minsplit=20, minbucket=7, maxdepth=2, tau=0.5).fit(data)
   model.to_text(); model.rules(); model.plot(); model.to_tikz()

Relation to cascades
--------------------

A cascade applies one model per decision time and flags an object the first time its risk reaches
:math:`\tau`. A cascade of trees is the special case of a staged tree in which all deferred cells of
a stage share one subtree. The *filtered cascade* fits that shared subtree on the objects that the
earlier trees left unflagged — it isolates the one structural choice of the TCDT, pooled versus
separate subtrees. Separate subtrees pay off when the later rule depends on the earlier path; the
comparison on your data shows whether it does.

Hazard mode
-----------

``TCDT(mode="hazard")`` describes how risk evolves. No cell is final: the subtree of stage
:math:`k+1` is grown below every cell, splits use log-rank scores of the times inside the period,
and every cell carries the Kaplan–Meier hazard of its period,

.. math::

   \hat h_c = 1 - \prod_v \Bigl(1 - \frac{d_c(v)}{n_c(v)}\Bigr), \qquad
   \hat S_i(t_{k+1}) = \prod_{j=1}^{k} \bigl(1 - \hat h_{c_j(i)}\bigr).

Without splits the product equals the Kaplan–Meier estimate of the whole cohort at the decision
times, also with censoring inside the periods. Exits for other reasons are treated as censoring,
so the cell values estimate cause-specific hazards.

Non-anticipation and the two clocks
-----------------------------------

Whether an object has been flagged by :math:`t_k` depends only on what was known about it by then
and on whether it was still present: the alarm time is a stopping time. A tree fitted to the
retrospective table and applied at the end of the window does not have this property. A
prospective claim also needs the clock of the model: the tree applied at :math:`t_k` must have
been fitted on labels known by then, which matters when the horizon is long.
