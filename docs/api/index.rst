API reference
=============

The public API of ``tcdtree`` by module. State tables are lists of pandas DataFrames, ``X[k-1]`` holding one row per object at risk at the decision time ``t_k`` (index = object id), or a :class:`~tcdtree.StagedData`. The most common names are also available at the top level (``tcdtree.TCDT``, ``tcdtree.run_policies``, ...).

.. toctree::
   :maxdepth: 1

   tree
   ctree
   data
   policies
   metrics
   evaluation
   hazard
   structure
   datasets
   viz
   tikz
   tpt
   reproduce
